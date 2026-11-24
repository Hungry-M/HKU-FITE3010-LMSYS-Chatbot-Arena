"""Compare the frozen 165k E1 model with four Word2Vec matching features."""

from __future__ import annotations

import re
import shutil
from zlib import crc32

import numpy as np
import pandas as pd

from arena.data import PROMPT_COLUMNS, labels_from_one_hot
from arena.metrics import multiclass_accuracy, per_sample_log_loss
from arena.text_features import decode_text
from scripts.arena_char_workers import extract_independent
from scripts.compare_e1_char_svd import COMPONENTS, fit_vocabulary, project_fields
from scripts.compare_e1_char_svd_swap import augment_answer_orders, predict_swap_average
from scripts.compare_e1_char_svd_training_data import paired_delta
from scripts.train_lgbm_baseline import build_lgbm_classifier

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
CJK = re.compile(r"([\u3400-\u9fff])")
EMBEDDING_COLUMNS = (
    "a_word2vec_prompt_cosine",
    "b_word2vec_prompt_cosine",
    "diff_word2vec_prompt_cosine",
    "absdiff_word2vec_cosine_distance",
)
CORPUS_BATTLES = 20_000
CORPUS_FIELD_TOKENS = 768
WORD2VEC_SETTINGS = dict(vector_size=48, window=5, min_count=4, max_final_vocab=40_000,
                         sg=0, epochs=3, workers=1)


def tokens(value):
    return WORD.findall(CJK.sub(r" \1 ", decode_text(value).casefold()))


def token_hash(word):
    return crc32(word.encode("utf-8"))


def fit_embeddings(texts, train_rows, scratch, seed):
    from gensim.models import Word2Vec
    from gensim.models.word2vec import LineSentence

    sample = np.sort(np.random.default_rng(seed).choice(
        train_rows, size=min(CORPUS_BATTLES, len(train_rows)), replace=False,
    ))
    corpus_path = scratch / "word2vec-training.txt"
    with corpus_path.open("x", encoding="utf-8", newline="\n") as corpus:
        for row in texts.iloc[sample].itertuples(index=False, name=None):
            for value in row:
                words = tokens(value)[:CORPUS_FIELD_TOKENS]
                if words:
                    corpus.write(" ".join(words) + "\n")
    model = Word2Vec(sentences=LineSentence(str(corpus_path)), seed=seed, hashfxn=token_hash, **WORD2VEC_SETTINGS)
    return model.wv, {"training_battles": len(sample), "vocabulary_size": len(model.wv),
                      "training_tokens": model.corpus_total_words}


def embedding_similarity(texts, vectors):
    index = vectors.key_to_index
    vector_values = vectors.vectors
    zero = np.zeros(vectors.vector_size, dtype=np.float32)

    def unit_mean(value):
        indices = [term for word in tokens(value) if (term := index.get(word)) is not None]
        if not indices:
            return zero, False
        averaged = vector_values[indices].mean(axis=0)
        norm = np.linalg.norm(averaged)
        return (averaged / norm, True) if norm > 0 else (zero, False)

    results = np.empty((len(texts), len(EMBEDDING_COLUMNS)), dtype=np.float32)
    known = np.empty((len(texts), 3), dtype=bool)
    for i, row in enumerate(texts.itertuples(index=False, name=None)):
        (prompt, kp), (a, ka), (b, kb) = (unit_mean(value) for value in row)
        prompt_a, prompt_b = np.clip((np.dot(prompt, a), np.dot(prompt, b)), -1.0, 1.0)
        results[i] = prompt_a, prompt_b, prompt_a - prompt_b, 1.0 - np.clip(np.dot(a, b), -1.0, 1.0)
        known[i] = kp, ka, kb
    return pd.DataFrame(results, columns=EMBEDDING_COLUMNS), known


def evaluate_word2vec_split(frame, fit, validation, groups, _expected_e1, scratch, *, seed, workers,
                             bootstrap_seed=None, model_threads, reference, measure):
    official, rows = fit["55k"], fit["expanded"]
    stages = {}
    texts = frame.loc[:, list(PROMPT_COLUMNS)]
    with measure(stages, "word2vec_fold_training"):
        vectors, embedding_details = fit_embeddings(texts, rows, scratch, seed)
    with measure(stages, "word2vec_matching"):
        similarities, known = embedding_similarity(texts, vectors)
    del texts, vectors

    with measure(stages, "character_vocabulary"):
        vocabulary = fit_vocabulary(frame, official)
    with measure(stages, "character_counts"):
        features, counts, extraction = extract_independent(frame, vocabulary, scratch, workers, batch_rows=256)
    nnz = sum(int(np.sum(field.indptr[rows + 1] - field.indptr[rows], dtype=np.int64)) for field in counts)
    required = 8 * nnz + 384 * 1024**2
    if shutil.disk_usage(scratch).free < required:
        raise OSError(f"Insufficient temporary disk space for projection: {required} bytes required")
    with measure(stages, "svd_projection"):
        train_char, validation_char = project_fields(counts, rows, validation, scratch)
    del counts

    labels = labels_from_one_hot(frame)
    validation_y = labels[validation]
    weights = np.where(np.isin(rows, official), 1.0, 0.5)
    weights /= weights.mean()
    lengths = (features["a_chars"] + features["b_chars"]).to_numpy()
    threshold = int(np.quantile(lengths[official], 0.90, method="higher"))
    subsets = {"a_win": validation_y == 0, "b_win": validation_y == 1, "tie": validation_y == 2,
               "long_answer": lengths[validation] >= threshold}
    variants, losses = {}, {}
    for name, numeric in (("expanded", features), ("word2vec", pd.concat([features, similarities], axis=1))):
        columns = [*numeric.columns, *(f"char_svd_{i}" for i in range(3 * COMPONENTS))]
        with measure(stages, f"{name}_lightgbm"):
            design, fit_y, fit_weights = augment_answer_orders(
                numeric.iloc[rows], np.hsplit(train_char, 3), labels[rows], weights, columns,
            )
            model = build_lgbm_classifier(trees=500, seed=seed).set_params(n_jobs=model_threads)
            model.fit(design, fit_y, sample_weight=fit_weights)
        if not np.array_equal(model.classes_, [0, 1, 2]) or model.booster_.params["num_threads"] != model_threads:
            raise ValueError("LightGBM did not use the requested thread count and class order")
        probabilities = predict_swap_average(model, numeric.iloc[validation], np.hsplit(validation_char, 3), columns)
        if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(axis=1), 1.0):
            raise ValueError("Invalid class probabilities")
        loss = per_sample_log_loss(validation_y, probabilities)
        if name == "expanded" and abs(loss.mean() - reference) > 1e-6:
            raise ValueError("The matched control did not reproduce the audited Log Loss")
        losses[name] = loss
        variants[name] = {"log_loss": float(loss.mean()), "accuracy": multiclass_accuracy(validation_y, probabilities),
                          "original_fit_rows": len(rows), "fit_rows": len(fit_y), "feature_count": len(columns),
                          "subsets": {key: {"rows": int(mask.sum()),
                                           "log_loss": float(loss[mask].mean()) if mask.any() else None}
                                      for key, mask in subsets.items()}}
        del design, fit_y, fit_weights, model
    differences = {"word2vec_minus_165k": losses["word2vec"] - losses["expanded"]}
    deltas = {key: paired_delta(values, groups, seed if bootstrap_seed is None else bootstrap_seed,
                                keep_draws=bootstrap_seed is not None) for key, values in differences.items()}
    report = {"status": "complete", "validation_rows": len(validation), "variants": variants, "deltas": deltas,
              "vocabulary_size": len(vocabulary), "reference_log_loss": reference, "stages": stages,
              "count_extraction": extraction, "long_answer_threshold": threshold,
              "word2vec": {**WORD2VEC_SETTINGS, **embedding_details, "corpus_field_tokens": CORPUS_FIELD_TOKENS,
                           "feature_names": list(EMBEDDING_COLUMNS),
                           "validation_coverage": dict(zip(PROMPT_COLUMNS, known[validation].sum(axis=0).tolist(),
                                                           strict=True))}}
    return report, differences
