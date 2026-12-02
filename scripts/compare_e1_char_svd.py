"""Compare frozen E1 with and without fold-fitted character TF-IDF/SVD features."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from contextlib import nullcontext
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
COMPONENTS = 32
VOCAB_ROWS = 4096
BATCH_ROWS = 1024
SEED = 42
CUTOFF = datetime(2025, 7, 11)


def count_batch(fields, vocabulary):
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer

    from arena.text_features import decode_text
    from lan_runner.run_tfidf_char_ablation import CHAR_OPTIONS

    counter = CountVectorizer(
        analyzer=CHAR_OPTIONS["analyzer"], ngram_range=CHAR_OPTIONS["ngram_range"],
        vocabulary=vocabulary, dtype=np.float32,
    )
    return tuple(counter.transform(map(decode_text, field)) for field in fields)


def fit_vocabulary(frame, early_indices):
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer

    from arena.data import PROMPT_COLUMNS
    from arena.field_tfidf import WORD_OPTIONS
    from arena.text_features import decode_text
    from lan_runner.run_tfidf_char_ablation import CHAR_OPTIONS

    rng = np.random.default_rng(SEED)
    rows = frame.iloc[np.sort(rng.choice(early_indices, size=VOCAB_ROWS, replace=False))]
    source = chain.from_iterable(map(decode_text, rows[col]) for col in PROMPT_COLUMNS)
    vocabulary = CountVectorizer(
        **{k: WORD_OPTIONS[k] for k in ("min_df", "max_df")}, **CHAR_OPTIONS, dtype=np.int32,
    ).fit(source).vocabulary_
    return {term: int(index) for term, index in vocabulary.items()}


def count_fields(frame, vocabulary, workers, scratch: Path):
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial
    from multiprocessing import get_context
    import numpy as np
    from scipy.sparse import csr_matrix

    from arena.data import PROMPT_COLUMNS

    batches = (
        tuple(frame[col].iloc[start:start + BATCH_ROWS].tolist() for col in PROMPT_COLUMNS)
        for start in range(0, len(frame), BATCH_ROWS)
    )
    count = partial(count_batch, vocabulary=vocabulary)
    paths = [(scratch / f"{field}.values", scratch / f"{field}.indices") for field in PROMPT_COLUMNS]
    offsets = [[0] for _ in paths]
    executor = nullcontext() if workers == 1 else ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"))
    with executor as pool:
        count_batches = map if pool is None else pool.map
        for start in range(0, len(frame), workers * BATCH_ROWS):
            for batch in count_batches(count, islice(batches, workers)):
                for (values, indices), pointer, matrix in zip(paths, offsets, batch, strict=True):
                    with values.open("ab") as data_file, indices.open("ab") as index_file:
                        matrix.data.tofile(data_file)
                        matrix.indices.tofile(index_file)
                    pointer.extend(matrix.indptr[1:].astype(np.int64) + pointer[-1])
            if start == 0 or (start // (workers * BATCH_ROWS) + 1) % 8 == 0:
                print(f"Character counts: {min(start + workers * BATCH_ROWS, len(frame)):,}/{len(frame):,}", flush=True)
    return tuple(csr_matrix(
        (np.memmap(values, mode="r", dtype=np.float32), np.memmap(indices, mode="r", dtype=np.int32),
         np.asarray(pointer, dtype=np.int32)), shape=(len(frame), len(vocabulary)), copy=False,
    ) for (values, indices), pointer in zip(paths, offsets, strict=True))


def fit_projection(counts, fit_rows, scratch: Path):
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    # A shared IDF and basis keep the three fields comparable, with separate outputs.
    training_rows = len(fit_rows) * len(counts)
    nnz = sum(int(np.sum(field.indptr[fit_rows + 1] - field.indptr[fit_rows])) for field in counts)
    values = np.memmap(scratch / "training.values", dtype=np.float32, mode="w+", shape=(nnz,))
    indices = np.memmap(scratch / "training.indices", dtype=np.int32, mode="w+", shape=(nnz,))
    indptr = np.zeros(training_rows + 1, dtype=np.int32)
    df = np.zeros(counts[0].shape[1], dtype=np.int64)
    offset = row = 0
    for field in counts:
        for start in range(0, len(fit_rows), BATCH_ROWS):
            batch = field[fit_rows[start:start + BATCH_ROWS]]
            end = offset + batch.nnz
            values[offset:end], indices[offset:end] = batch.data, batch.indices
            indptr[row + 1:row + 1 + batch.shape[0]] = batch.indptr[1:] + offset
            df += np.bincount(batch.indices, minlength=field.shape[1])
            offset, row = end, row + batch.shape[0]
    idf = (df + 1).astype(np.float32)
    np.divide(np.full_like(idf, training_rows + 1), idf, out=idf)
    np.log(idf, out=idf)
    idf += 1
    width = len(idf)
    for start in range(0, training_rows, BATCH_ROWS):
        end = min(start + BATCH_ROWS, training_rows)
        left, right = indptr[start], indptr[end]
        data, terms = values[left:right], indices[left:right]
        np.log(data, out=data)
        data += 1
        data *= idf[terms]
        block = csr_matrix((data, terms, indptr[start:end + 1] - left), shape=(end - start, width), copy=False)
        normalize(block, norm="l2", copy=False)
    training = csr_matrix((values, indices, indptr), shape=(training_rows, width), copy=False)
    svd = TruncatedSVD(n_components=COMPONENTS, random_state=SEED)
    fit_values = np.hstack(np.split(svd.fit_transform(training), len(counts)))
    del training, block, batch, data, terms, values, indices
    (scratch / "training.values").unlink()
    (scratch / "training.indices").unlink()
    return fit_values, idf, svd.components_


def project_fields(counts, fit_rows, validation_rows, scratch: Path):
    import numpy as np
    from sklearn.preprocessing import normalize

    fit_values, idf, components = fit_projection(counts, fit_rows, scratch)
    validation_blocks = []
    for field in counts:
        projections = []
        for start in range(0, len(validation_rows), BATCH_ROWS):
            block = field[validation_rows[start:start + BATCH_ROWS]]
            np.log(block.data, out=block.data)
            block.data += 1
            block.data *= idf[block.indices]
            projections.append(normalize(block, norm="l2", copy=False) @ components.T)
        validation_blocks.append(np.vstack(projections))
    validation_values = np.hstack(validation_blocks)
    return fit_values, validation_values


def evaluate(train_csv, extension_path, records, scratch, *, workers, math_threads, independent=False):
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS=str(math_threads), OPENBLAS_NUM_THREADS=str(math_threads))
    import numpy as np
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot, prompt_groups
    from arena.development import make_development_split
    from arena.metrics import per_sample_log_loss
    from arena.parallel_text_features import extract_pair_features
    from lan_runner.run_tfidf_char_ablation import CHAR_OPTIONS
    from scripts.prepare_arena_releases import KAGGLE_TRAIN_SHA256, sha256
    from scripts.run_ml_development import fit_and_score
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    started = perf_counter()
    extension_sha = records["extension_sha256"]
    if sha256(train_csv) != KAGGLE_TRAIN_SHA256 or sha256(extension_path) != extension_sha:
        raise ValueError("inputs do not match the audited snapshots")
    protocol = json.loads((ROOT / "configs" / "ml_v1.json").read_bytes())
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    original = pd.read_csv(train_csv, usecols=columns)
    split = make_development_split(original, **{name: protocol[name] for name in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    development = original.loc[~split.holdout]
    del original
    extension = pd.read_csv(extension_path, usecols=columns)
    extension_groups = prompt_groups(extension["prompt"])
    if len(extension) != records["extension_rows"] or set(extension_groups) & set(split.groups):
        raise ValueError("unexpected extension row count or shared Kaggle prompt group")
    assignments = np.load(records["partition"], allow_pickle=False)
    if assignments.dtype != np.int8 or assignments.shape != (len(extension),) or not np.isin(assignments, [0, 1, 2]).all():
        raise ValueError("invalid time split assignment")
    early, late = assignments == 1, assignments == 2
    if (int(early.sum()), int(late.sum()), int((~early & ~late).sum())) != (87_621, 19_431, 529) or (
        set(extension_groups[early]) & set(extension_groups[late])
    ):
        raise ValueError("historical time split did not reproduce")
    combined = pd.concat([development, extension], ignore_index=True)
    labels = labels_from_one_hot(combined)
    dev_idx = np.arange(len(development))
    ext_idx = np.arange(len(development), len(combined))
    del development, extension

    # Every sampled row is training data in all four evaluations. No validation
    # text contributes to the vocabulary, per-partition IDF, or SVD.
    vocabulary = fit_vocabulary(combined, ext_idx[early])
    print(f"Fitted {len(vocabulary):,} character terms on {VOCAB_ROWS:,} shared training rows", flush=True)
    extraction_started = perf_counter()
    if independent:
        from scripts.arena_char_workers import extract_independent

        e1, counts, extraction = extract_independent(combined, vocabulary, scratch, workers, batch_rows=256)
    else:
        e1 = pd.concat([extract_pair_features(combined.iloc[start:start + BATCH_ROWS])
                        for start in range(0, len(combined), BATCH_ROWS)], ignore_index=True) if workers == 1 else (
                            extract_pair_features(combined, workers=workers)
                        )
        counts = count_fields(combined, vocabulary, workers, scratch)
        extraction = {"workers": workers}
    extraction["elapsed_seconds"] = perf_counter() - extraction_started
    print(f"Built sparse counts with {sum(field.nnz for field in counts):,} nonzero entries", flush=True)
    del combined

    def compare(name, fit, validation, historical):
        print(f"{name}: fitting E1 on {len(fit):,} rows", flush=True)
        fit_e1, val_e1 = e1.iloc[fit].to_numpy(), e1.iloc[validation].to_numpy()
        fit_y, val_y = labels[fit], labels[validation]

        def losses(train_x, val_x):
            model = build_lgbm_classifier(trees=500, seed=protocol["seed"])
            feature_names = [*e1.columns, *[f"char_svd_{index}" for index in range(train_x.shape[1] - e1.shape[1])]]
            metrics, probabilities = fit_and_score(
                model, pd.DataFrame(train_x, columns=feature_names), fit_y,
                pd.DataFrame(val_x, columns=feature_names), val_y, return_probabilities=True,
            )
            return metrics["log_loss"], per_sample_log_loss(val_y, probabilities)

        prior, before = losses(fit_e1, val_e1)
        if abs(prior - historical) > 1e-6:
            raise ValueError(f"{name}: E1 reference did not reproduce ({prior:.9f} vs {historical:.9f})")
        print(f"{name}: fitting training-only TF-IDF and {COMPONENTS}-component SVD", flush=True)
        char_fit, char_val = project_fields(counts, fit, validation, scratch)
        print(f"{name}: fitting E1 with character features", flush=True)
        augmented, after = losses(np.hstack([fit_e1, char_fit]), np.hstack([val_e1, char_val]))
        result = {"split": name, "fit_rows": len(fit), "validation_rows": len(validation),
                  "e1_log_loss": prior, "e1_char_svd_log_loss": augmented, "delta": float((after - before).mean())}
        print(json.dumps(result), flush=True)
        return result

    folds = []
    for reference in sorted(records["folds"], key=lambda item: item["fold"]):
        fold = reference["fold"]
        validation = split.folds == fold
        if (int((~validation).sum()), int(validation.sum())) != (reference["kaggle_fit_rows"], reference["validation_rows"]):
            raise ValueError(f"F{fold}: historical fold sizes did not reproduce")
        folds.append(compare(f"F{fold}", np.concatenate([dev_idx[~validation], ext_idx]),
                             dev_idx[validation], reference["augmented"]["log_loss"]))
    time_result = compare("140k-time", np.concatenate([dev_idx, ext_idx[early]]), ext_idx[late],
                          records["time_e1"])
    report = {"extension_sha256": extension_sha, "char_options": CHAR_OPTIONS,
              "vocabulary_training_rows": VOCAB_ROWS, "vocabulary_size": len(vocabulary),
              "svd_components_per_field": COMPONENTS, "seed": SEED, "folds": folds,
              "time_validation": time_result, "feature_extraction": extraction,
              "elapsed_seconds": perf_counter() - started}
    if len(folds) == protocol["development_folds"]:
        weights = [result["validation_rows"] for result in folds]
        weighted = {key: float(np.average([result[key] for result in folds], weights=weights))
                    for key in ("e1_log_loss", "e1_char_svd_log_loss", "delta")}
        report["row_weighted"] = {"validation_rows": sum(weights), **weighted}
    del counts
    return report


def prepare_evaluation(arena_dir: Path, prepared: Path, partition_path: Path) -> dict:
    import numpy as np
    import pandas as pd

    from arena.data import prompt_groups
    from scripts.compare_arena140k_time import load_vote_metadata, time_partition
    from scripts.prepare_arena_releases import MIRROR_REVISION, sha256

    audit = json.loads((prepared / "audit.json").read_bytes())
    extension_sha = audit["prepared_140k"]["sha256"]
    extension_path = prepared / "train-extension.csv"
    if audit["mirror_revision"] != MIRROR_REVISION or sha256(extension_path) != extension_sha:
        raise ValueError("extension does not match the audited snapshot")
    references = json.loads((prepared / "e1-three-fold-augmentation.json").read_bytes())
    time_reference = json.loads((prepared / "e1-time-augmentation.json").read_bytes())
    if not all(ref["extension_sha256"] == extension_sha for ref in (references, time_reference)):
        raise ValueError("historical comparisons use a different extension")
    extension = pd.read_csv(extension_path, usecols=("id", "prompt"))
    groups = prompt_groups(extension["prompt"])
    early, late, _, _ = time_partition(extension, groups, load_vote_metadata(arena_dir), CUTOFF)
    assignments = np.zeros(len(extension), dtype=np.int8)
    assignments[early], assignments[late] = 1, 2
    with partition_path.open("xb") as stream:
        np.save(stream, assignments, allow_pickle=False)
    return {"extension_sha256": extension_sha, "extension_rows": len(extension), "folds": references["folds"],
            "time_e1": time_reference["augmented"]["log_loss"], "partition": str(partition_path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--arena-dir", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.workers < 1:
        parser.error("use a new output file and positive worker count")
    with TemporaryDirectory(prefix="fite3010-char-svd-") as temporary:
        scratch = Path(temporary)
        records = prepare_evaluation(args.arena_dir, args.prepared, scratch / "time-assignments.npy")
        report = evaluate(args.train_csv, args.prepared / "train-extension.csv", records, scratch,
                          workers=args.workers, math_threads=4)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
