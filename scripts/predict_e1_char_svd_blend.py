"""Train both full-data E1 parents and produce their blended submission."""

from __future__ import annotations

import argparse
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def predict_test(model, test_csv, names, vocabulary, idf, components, *, verify_swap):
    import numpy as np
    import pandas as pd
    from sklearn.preprocessing import normalize

    from arena.data import PROMPT_COLUMNS
    from arena.parallel_text_features import extract_pair_features
    from scripts.compare_e1_char_svd import count_batch
    from scripts.compare_e1_char_svd_swap import predict_swap_average

    ids, predictions, swapped = [], [], []
    prompt, a, b = PROMPT_COLUMNS
    with pd.read_csv(test_csv, usecols=("id", *PROMPT_COLUMNS), chunksize=256) as batches:
        for block in batches:
            if not len(block):
                continue
            ids.append(block["id"].to_numpy())
            numeric = extract_pair_features(block)
            if list(numeric.columns) != names[:80]:
                raise ValueError("The test features differ from the training schema")
            projected = []
            for counts in count_batch(tuple(block[col] for col in PROMPT_COLUMNS), vocabulary):
                np.log(counts.data, out=counts.data)
                counts.data += 1
                counts.data *= idf[counts.indices]
                projected.append(normalize(counts, norm="l2", copy=False) @ components.T)
            predictions.append(predict_swap_average(model, numeric, projected, names))
            if verify_swap:
                reversed_numeric = extract_pair_features(block[[prompt, b, a]].rename(columns={a: b, b: a}))
                reverse_projection = [projected[0], projected[2], projected[1]]
                swapped.append(predict_swap_average(model, reversed_numeric, reverse_projection, names)[:, [1, 0, 2]])
    if not ids:
        raise ValueError("Expected nonempty test input")
    return np.concatenate(ids), np.vstack(predictions), np.vstack(swapped) if verify_swap else None


def predict_sparse_test(model, test_csv, vocabulary, idf, *, verify_swap, word_counter=None):
    import numpy as np
    import pandas as pd
    from scipy.sparse import hstack

    from arena.data import PROMPT_COLUMNS
    from arena.text_features import decode_text
    from scripts.compare_e1_char_svd import count_batch
    from scripts.compare_e1_sparse_character import (
        BATCH_ROWS, SWAP_CLASSES, orientations_from_counts, predict_sparse_average,
    )

    ids, predictions, reversed_predictions = [], [], []
    with pd.read_csv(test_csv, usecols=("id", *PROMPT_COLUMNS), chunksize=BATCH_ROWS) as batches:
        for block in batches:
            if not len(block):
                continue
            ids.append(block["id"].to_numpy())
            counts = count_batch(tuple(block[col] for col in PROMPT_COLUMNS), vocabulary)
            if word_counter is not None:
                counts = tuple(hstack((field, word_counter.transform(map(decode_text, block[col]))), format="csr")
                               for field, col in zip(counts, PROMPT_COLUMNS, strict=True))
            original, swapped = orientations_from_counts(counts, idf)
            predictions.append(predict_sparse_average(model, original, swapped))
            if verify_swap:
                reversed_predictions.append(predict_sparse_average(model, swapped, original)[:, SWAP_CLASSES])
    if not ids:
        raise ValueError("Expected nonempty test input")
    return np.concatenate(ids), np.vstack(predictions), np.vstack(reversed_predictions) if verify_swap else None


def train_and_predict(data_dir, extension, increment, output, scratch, freeze, *, verify_swap):
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    import numpy as np
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot
    from arena.submission import PROBABILITY_COLUMNS, validate_submission
    from lan_runner.run_e1_compute2 import read_increment, measure
    from scripts.arena_char_workers import extract_independent, working_set
    from scripts.compare_e1_char_svd import COMPONENTS, fit_projection, fit_vocabulary
    from scripts.compare_e1_char_svd_swap import augment_answer_orders
    from scripts import low_memory_e1_projection
    from scripts.prepare_arena_releases import sha256
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    snapshots = freeze["training_snapshots"]
    if (freeze["training_method"] != "half_weight_per_answer_order"
            or freeze["inference"] != "equal_average_of_both_answer_orders"
            or freeze["probability_weights"] != [0.5, 0.5]):
        raise ValueError("The frozen blend is incompatible with the E1 prediction protocol")
    paths = (data_dir / "train.csv", extension, increment)
    source_rows = [spec["rows"] for spec in snapshots]
    fingerprints = [sha256(path) for path in paths]
    if fingerprints != [spec["sha256"] for spec in snapshots]:
        raise ValueError("The training input snapshots differ from the freeze")
    if shutil.disk_usage(scratch).free < freeze["scratch_minimum_gib"] * 1024**3:
        raise OSError("Insufficient scratch space for the two training projections")
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    official = pd.read_csv(paths[0], usecols=columns)
    external = pd.read_csv(extension, usecols=columns)
    extra, _ = read_increment(increment, columns, source_rows[2])
    if [len(official), len(external), len(extra)] != source_rows:
        raise ValueError("The training row counts differ from the freeze")
    official_count = len(official)
    vocabulary = fit_vocabulary(official, np.arange(official_count))
    frame = pd.concat([official, external, extra], ignore_index=True)
    del official, external, extra
    labels = labels_from_one_hot(frame)
    logical_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    workers = min(freeze["feature_workers"], int(os.environ.get("FITE_WORKERS", logical_cpus)))
    threads = min(freeze["model_threads"], int(os.environ.get("FITE_THREADS", logical_cpus)))
    stages, parents, swapped_parents, fits = {}, [], [], []
    ids = None
    staged = freeze.get("projection") == "staged_sparse"
    blocked_parent = freeze.get("blocked_projection_parent")
    sparse_freeze = freeze.get("sparse_character")
    word_freeze = freeze.get("sparse_words")
    streamed_freeze = freeze.get("sparse_softmax_streamed")
    decisive_weight = freeze.get("decisive_sparse_weight")
    if sparse_freeze and not staged:
        raise ValueError("The sparse model requires disk-backed character count batches")
    if word_freeze and not sparse_freeze:
        raise ValueError("Word features extend the sparse branch")
    if streamed_freeze is not None and not word_freeze:
        raise ValueError("The streamed softmax uses the frozen character and word features")
    if blocked_parent is not None and (blocked_parent != "260k" or not staged or streamed_freeze is None):
        raise ValueError("The blocked projection uses the streamed candidate's 260k parent")
    if decisive_weight is not None and (blocked_parent != "260k" or not 0 <= decisive_weight <= 1):
        raise ValueError("The frozen decisive weight requires the streamed and blocked-SVD candidate")
    word_counter = None
    sparse, swapped_sparse = None, None
    with TemporaryDirectory(prefix="e1-submit-counts-", dir=scratch) as folder:
        scratch = Path(folder)
        with measure(stages, "character_counts"):
            numeric, counts, extraction = extract_independent(
                frame, vocabulary, scratch, workers, batch_rows=256, persistent=bool(sparse_freeze),
            )
        if word_freeze:
            from arena.field_tfidf import WORD_OPTIONS
            from scripts.compare_e1_char_svd import VOCAB_ROWS
            from scripts.compare_e1_sparse_words import CharacterAndWordCounts, fit_word_counter, store_word_counts

            expected = {"official_vocabulary_rows": VOCAB_ROWS, "ngram_range": list(WORD_OPTIONS["ngram_range"]),
                        "max_features": WORD_OPTIONS["max_features"], "min_df": WORD_OPTIONS["min_df"],
                        "max_df": WORD_OPTIONS["max_df"]}
            if word_freeze != expected:
                raise ValueError("Word feature settings differ from the freeze")
            with measure(stages, "word_counts"):
                word_counter = fit_word_counter(frame, np.arange(official_count), seed=sparse_freeze["seed"])
                word_fields = store_word_counts(frame, np.arange(sum(source_rows[:2])), scratch, counter=word_counter)
        del frame
        if staged:
            counts = low_memory_e1_projection.store_count_fields(counts, scratch)
        names = [*numeric.columns, *(f"char_svd_{i}" for i in range(3 * COMPONENTS))]
        if (len(vocabulary), len(names)) != (freeze["vocabulary_size"], freeze["feature_count"]):
            raise ValueError("The character schema differs from the freeze")
        for parent in freeze["parents"]:
            blocked = parent["name"] == blocked_parent
            relative = parent["relative_source_weights"]
            weights = np.repeat(relative, source_rows[:len(relative)]).astype(np.float64, copy=False)
            weights /= weights.mean()
            rows = np.arange(len(weights))
            required = 8 * sum(int(field.indptr[len(rows)]) for field in counts) + 384 * 1024**2
            if shutil.disk_usage(scratch).free < required:
                raise OSError(f"Insufficient projection scratch space: {required} bytes required")
            with measure(stages, f"{parent['name']}_svd"):
                if staged:
                    projected, idf, components = low_memory_e1_projection.fit_projection(
                        counts, rows, scratch, blocked=blocked,
                        stage=lambda step: measure(stages, f"{parent['name']}_svd_{step}",
                                                   track_rss=blocked and step == "factorize_blocked"),
                    )
                else:
                    projected, idf, components = fit_projection(counts, rows, scratch)
            with measure(stages, f"{parent['name']}_lightgbm"):
                design, fit_labels, fit_weights = augment_answer_orders(
                    numeric.iloc[:len(rows)], np.hsplit(projected, 3), labels[:len(rows)], weights, names,
                )
                del projected
                model = build_lgbm_classifier(trees=500, seed=42).set_params(n_jobs=threads)
                if any(model.get_params().get(key) != value for key, value in freeze["model"].items()):
                    raise ValueError("The E1 model parameters differ from the freeze")
                model.fit(design, fit_labels, sample_weight=fit_weights)
                del design, fit_labels
                if not np.array_equal(model.classes_, [0, 1, 2]) or model.booster_.params["num_threads"] != threads:
                    raise ValueError("LightGBM class order or thread count differs from the requested model")
            with measure(stages, f"{parent['name']}_predict"):
                current_ids, probabilities, swapped = predict_test(
                    model, data_dir / "test.csv", names, vocabulary, idf, components, verify_swap=verify_swap,
                )
            if ids is not None and not np.array_equal(ids, current_ids):
                raise ValueError("Test IDs changed between scoring the two parents")
            ids = current_ids
            parents.append(probabilities)
            swapped_parents.append(swapped)
            fits.append({"name": parent["name"], "training_rows": len(rows), "fit_orientations": len(fit_weights),
                         "normalized_weight_sum": float(fit_weights.sum()), "relative_source_weights": relative})
            del model, fit_weights
        if sparse_freeze:
            from scripts.compare_e1_sparse_character import (
                ALPHA, BATCH_ROWS, EPOCHS, SPARSE_BLEND_WEIGHT, STREAMED_SOFTMAX_SETTINGS,
                train_sparse_character, train_streamed_softmax,
            )

            settings = {"alpha": ALPHA, "batch_rows": BATCH_ROWS, "epochs": EPOCHS,
                        "weight": SPARSE_BLEND_WEIGHT, "seed": 42}
            if sparse_freeze != settings:
                raise ValueError("The sparse classifier settings differ from the freeze")
            fit = {"55k": np.arange(official_count), "expanded": np.arange(sum(source_rows[:2]))}
            with measure(stages, "sparse_character_fit"):
                if word_counter is not None:
                    counts = tuple(CharacterAndWordCounts(char, word) for char, word in zip(counts, word_fields, strict=True))
                if streamed_freeze is None:
                    model, idf = train_sparse_character(counts, fit, labels, seed=sparse_freeze["seed"])
                else:
                    if streamed_freeze != STREAMED_SOFTMAX_SETTINGS:
                        raise ValueError("The streamed optimizer settings differ from the freeze")
                    idf = low_memory_e1_projection.field_document_frequency(counts, fit["expanded"])
                    model, streamed_training = train_streamed_softmax(
                        counts, fit, labels, idf, scratch,
                        stage=lambda step: measure(stages, step, track_rss=True),
                    )
            with measure(stages, "sparse_character_predict"):
                current_ids, sparse, swapped_sparse = predict_sparse_test(
                    model, data_dir / "test.csv", vocabulary, idf, verify_swap=verify_swap, word_counter=word_counter,
                )
            if not np.array_equal(ids, current_ids):
                raise ValueError("Test IDs changed while scoring the sparse classifier")
        del counts
    probabilities = 0.5 * (parents[0] + parents[1])
    if sparse is not None:
        from scripts.compare_e1_sparse_character import mix_decisive_sparse, mix_sparse

        blend_sparse = mix_sparse
        if decisive_weight is not None:
            fixed_tie = mix_sparse(probabilities, sparse)[:, 2]
            blend_sparse = partial(mix_decisive_sparse, weight=decisive_weight)
        probabilities = blend_sparse(probabilities, sparse)
        if decisive_weight is not None and not np.array_equal(probabilities[:, 2], fixed_tie):
            raise ValueError("The decisive blend changed a fixed tie probability")
    submission = pd.DataFrame(probabilities, columns=PROBABILITY_COLUMNS)
    submission.insert(0, "id", ids)
    validate_submission(submission, ids)
    if verify_swap:
        swapped = 0.5 * (swapped_parents[0] + swapped_parents[1])
        if swapped_sparse is not None:
            swapped = blend_sparse(swapped, swapped_sparse)
        swap_error = float(np.abs(probabilities - swapped).max())
        if not np.isfinite(swap_error) or swap_error > 1e-12:
            raise ValueError("Blended predictions did not pass A/B exchange consistency")
    else:
        swap_error = None
    submission.to_csv(output, index=False)
    if sys.platform == "win32":
        peak = working_set()[1]
    elif sys.platform == "linux":
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    else:
        peak = None
    return {"status": "complete", "training_sha256": fingerprints, "submission_rows": len(submission),
            "train_source_rows": source_rows, "parents": fits, "feature_count": len(names),
            "vocabulary_size": len(vocabulary), "max_row_sum_error": float(np.abs(probabilities.sum(axis=1) - 1).max()),
            "max_answer_order_error": swap_error, "feature_workers": workers, "model_threads": threads,
            "projection": freeze.get("projection", "original"),
            "main_peak_rss_bytes": peak, "sparse_character": sparse_freeze,
            "extraction": extraction, "stages": stages,
            **({"decisive_sparse_weight": decisive_weight, "max_fixed_tie_probability_delta": 0.0}
               if decisive_weight is not None else {}),
            **({"blocked_projection_parent": blocked_parent} if blocked_parent is not None else {}),
            **({"sparse_words": word_freeze, "word_vocabulary_size": len(word_counter.vocabulary_)} if word_freeze else {}),
            **({"sparse_softmax_streamed": streamed_training} if streamed_freeze is not None else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "extension", "increment", "output", "scratch", "freeze", "report"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--verify-swap", action="store_true")
    args = parser.parse_args()
    freeze = json.loads(args.freeze.read_bytes())
    report = train_and_predict(args.data_dir, args.extension, args.increment, args.output, args.scratch, freeze,
                               verify_swap=args.verify_swap)
    args.report.write_text(json.dumps(report, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
