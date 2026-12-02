"""Measure the effect of word SVD on the 165k tree in the scored ensemble."""

from functools import partial
from hashlib import sha256 as digest
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_e1_compute2 import FROZEN_WORD_BLEND_SPLIT_SHA256, RUNTIME, measure

PROBABILITY_SUFFIXES = ("A", "B", "tie")
THREADS = 24


def projections_by_field(character, word):
    import numpy as np

    return [np.hstack((char_field, word_field))
            for char_field, word_field in zip(np.hsplit(character, 3), np.hsplit(word, 3), strict=True)]


def fit_tree(features, validation_features, projected, validation_projected, columns, labels, weights,
             *, seed, threads, trees=500):
    import numpy as np
    import pandas as pd

    from scripts.compare_e1_char_svd_swap import augment_answer_orders, predict_swap_average, swap_pair_features
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    design, targets, training_weights = augment_answer_orders(features, projected, labels, weights, columns)
    model = build_lgbm_classifier(trees=trees, seed=seed).set_params(n_jobs=threads)
    model.fit(design, targets, sample_weight=training_weights)
    del design, targets, training_weights
    if model.booster_.params["num_threads"] != threads or not np.array_equal(model.classes_, [0, 1, 2]):
        raise ValueError("LightGBM did not use the required thread count and class order")
    probabilities = predict_swap_average(model, validation_features, validation_projected, columns)
    swapped_features = pd.DataFrame(swap_pair_features(validation_features), columns=validation_features.columns)
    prompt, a, b = validation_projected
    reverse = predict_swap_average(model, swapped_features, (prompt, b, a), columns)[:, [1, 0, 2]]
    swap_error = float(np.max(np.abs(probabilities - reverse)))
    if swap_error > 1e-12:
        raise ValueError("Answer-order averaging differs under A/B exchange")
    return probabilities, swap_error


def compare_ensembles(labels, old, candidate, tree_average, sparse, weight, expected):
    import numpy as np

    from arena.metrics import per_sample_log_loss
    from scripts.compare_e1_sparse_character import mix_decisive_sparse, mix_sparse

    other_tree = 2 * tree_average - old
    candidate_tree_average = (candidate + other_tree) * 0.5
    baseline = mix_decisive_sparse(tree_average, sparse, weight=weight)
    word_svd = mix_decisive_sparse(candidate_tree_average, sparse, weight=weight)
    variants = {"parent_165k": old, "parent_260k": other_tree, "tree_average": tree_average,
                "sparse": sparse, "fixed_45_45_10": mix_sparse(tree_average, sparse), "baseline": baseline,
                "parent_165k_word_svd": candidate, "word_svd": word_svd}
    for name, probabilities in variants.items():
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-12, rtol=0)):
            raise ValueError(f"Invalid probabilities for {name}")
    losses = {name: per_sample_log_loss(labels, values) for name, values in variants.items()}
    for name, score in expected.items():
        if abs(float(losses[name].mean()) - score) > 1e-8:
            raise ValueError(f"{name} failed to reproduce its archived control")
    return variants, losses


def evaluate_split(frame, fit, validation, groups, _expected_e1, scratch, *, seed, workers, metadata, cached,
                   classifier, output, bootstrap_seed=None):
    import numpy as np
    import pandas as pd

    from arena.data import ID_COLUMN, PROMPT_COLUMNS, labels_from_one_hot
    from arena.metrics import multiclass_accuracy
    from scripts.arena_char_workers import extract_independent
    from scripts.compare_e1_char_svd import COMPONENTS, fit_vocabulary
    from scripts.compare_e1_char_svd_training_data import paired_delta
    from scripts.compare_e1_sparse_words import fit_word_counter, store_word_counts
    from scripts.low_memory_e1_projection import project_fields, store_count_fields
    from lan_ml_api import sha256

    official, expanded = fit["55k"], fit["expanded"]
    ids = frame[ID_COLUMN].iloc[validation]
    if (len(expanded) != metadata["training_rows"] or len(ids) != metadata["validation_rows"]
            or not ids.is_unique or set(ids) != set(cached.index)):
        raise ValueError("The 165k training or validation rows differ from the archived control")
    cached = cached.loc[ids]
    stages = {}
    stage = partial(measure, stages, track_rss=True)
    with stage("character_counts"):
        vocabulary = fit_vocabulary(frame, official)
        features, char_counts, _ = extract_independent(frame, vocabulary, scratch, workers,
                                                     batch_rows=256, persistent=True)
        char_counts = store_count_fields(char_counts, scratch)
    with stage("word_counts"):
        counter = fit_word_counter(frame, official, seed=seed)
        word_counts = store_word_counts(frame, np.union1d(expanded, validation), scratch, counter=counter)
    with stage("group_lengths"):
        from arena.data import prompt_groups

        train_groups = set(prompt_groups(frame["prompt"].iloc[expanded]))
        if train_groups & set(groups):
            raise ValueError("Training overlaps the validation Prompt groups")
        lengths = np.array([
            classifier.length_group(*(decode_turns(value) for value in record))
            for record in frame.iloc[validation].loc[:, list(PROMPT_COLUMNS)].itertuples(index=False, name=None)
        ])
    labels = labels_from_one_hot(frame)
    frame.drop(columns=list(PROMPT_COLUMNS), inplace=True)

    train_char, val_char = project_fields(char_counts, expanded, validation, scratch,
                                         stage=lambda name: stage("character_" + name))
    train_word, val_word = project_fields(word_counts, expanded, validation, scratch, blocked=True,
                                         stage=lambda name: stage("word_" + name))
    train_features, val_features = features.iloc[expanded], features.iloc[validation]
    weights = np.where(np.isin(expanded, official), 1.0, 0.5)
    weights /= weights.mean()
    char_names = [f"char_svd_{index}" for index in range(3 * COMPONENTS)]
    control_columns = [*features.columns, *char_names]
    combined_columns = list(features.columns)
    for field in range(3):
        indices = range(field * COMPONENTS, (field + 1) * COMPONENTS)
        combined_columns.extend(char_names[index] for index in indices)
        combined_columns.extend(f"word_svd_{index}" for index in indices)
    with stage("control_tree"):
        old, old_swap = fit_tree(train_features, val_features, np.hsplit(train_char, 3), np.hsplit(val_char, 3),
                                 control_columns, labels[expanded], weights, seed=seed, threads=THREADS)
    with stage("word_svd_tree"):
        candidate, candidate_swap = fit_tree(
            train_features, val_features, projections_by_field(train_char, train_word),
            projections_by_field(val_char, val_word), combined_columns, labels[expanded], weights,
            seed=seed, threads=THREADS,
        )
    tree = cached[[f"tree_p_{suffix}" for suffix in PROBABILITY_SUFFIXES]].to_numpy()
    sparse = cached[[f"streamed_p_{suffix}" for suffix in PROBABILITY_SUFFIXES]].to_numpy()
    y = labels[validation]
    probabilities, losses = compare_ensembles(
        y, old, candidate, tree, sparse, metadata["decisive_sparse_weight"], metadata["expected_log_loss"],
    )
    masks = {"tie": y == 2, "a_win": y == 0, "b_win": y == 1,
             **{name: lengths == name for name in classifier.LENGTH_GROUPS}}
    variants = {name: {"log_loss": float(loss.mean()), "accuracy": multiclass_accuracy(y, probabilities[name]),
                       "subsets": {key: {"rows": int(mask.sum()), "log_loss": float(loss[mask].mean()) if mask.any() else None}
                                   for key, mask in masks.items()}}
                for name, loss in losses.items()}
    delta = losses["word_svd"] - losses["baseline"]
    scores = pd.DataFrame({"sample_id": ids.to_numpy()})
    for name in ("parent_165k", "parent_165k_word_svd", "baseline", "word_svd"):
        scores[[f"{name}_p_{suffix}" for suffix in PROBABILITY_SUFFIXES]] = probabilities[name]
    filename = output / f"{metadata['scope']}-word-svd-probabilities.csv"
    scores.to_csv(filename, index=False, float_format="%.17g", lineterminator="\n")
    return {"status": "complete", "validation_rows": len(ids), "training_rows": len(expanded),
            "validation_prompt_groups": len(set(groups)), "prompt_group_overlap": 0, "variants": variants,
            "paired_delta": paired_delta(delta, groups, seed if bootstrap_seed is None else bootstrap_seed),
            "subset_deltas": {key: float(delta[mask].mean()) if mask.any() else None for key, mask in masks.items()},
            "swap_error": {"control": old_swap, "word_svd": candidate_swap},
            "probabilities": {"file": filename.name, "sha256": sha256(filename)}, "stages": stages}, {"word_svd": delta}


def decode_turns(value):
    if not isinstance(value, str):
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return [value]
    if isinstance(parsed, list):
        return [str(turn) for turn in parsed if turn is not None]
    return [] if parsed is None else [str(parsed)]


def main():
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    import pandas as pd

    from lan_ml_api import DATA_SHA256, sha256
    from scripts.compare_e1_char_svd_training_data import evaluate

    started = perf_counter()
    train = Path(os.environ["FITE_TRAIN"])
    extension = Path(os.environ["FITE_TRAIN_EXTENSION"])
    output = Path(os.environ["FITE_ARTIFACTS"])
    workers = int(os.environ["FITE_WORKERS"])
    if workers != 8 or int(os.environ["FITE_THREADS"]) < THREADS:
        raise ValueError("The word SVD comparison requires 8 feature workers and 24 tree threads")
    metadata = json.loads((RUNTIME / "word-svd-reference.json").read_bytes())
    records = json.loads((RUNTIME / "char_svd_references.json").read_bytes())
    records["partition"] = RUNTIME / "time-assignments.npy"
    split = (RUNTIME / "configs/ml_v1.json").read_bytes().replace(b"\r\n", b"\n")
    if (records["split"] != metadata["scope"] or sha256(train) != DATA_SHA256
            or sha256(extension) != records["extension_sha256"]
            or digest(split).hexdigest() != FROZEN_WORD_BLEND_SPLIT_SHA256):
        raise ValueError("Training sources or the frozen split do not match")
    csv = RUNTIME / "word-svd-branches.csv"
    grouping_path = RUNTIME / "word_svd_groups.py"
    if sha256(csv) != metadata["branch_sha256"] or sha256(grouping_path) != metadata["grouping_sha256"]:
        raise ValueError("Cached branches or the length policy changed")
    cached = pd.read_csv(csv, dtype={"sample_id": "string"}, float_precision="round_trip").set_index("sample_id")
    if not cached.index.is_unique or cached.index.hasnans or not cached["scope"].eq(metadata["scope"]).all():
        raise ValueError("Wrong scope or duplicated cached validation IDs")
    spec = spec_from_file_location("word_svd_groups", grouping_path)
    classifier = module_from_spec(spec)
    spec.loader.exec_module(classifier)
    scorer = partial(evaluate_split, metadata=metadata, cached=cached, classifier=classifier, output=output)
    parent = max((extension.parent, Path(os.environ["FITE_WORK"])), key=lambda path: shutil.disk_usage(path).free)
    if shutil.disk_usage(parent).free < 10 * 1024**3:
        raise OSError("The word SVD comparison needs 10 GiB of scratch space")
    with TemporaryDirectory(prefix="e1-word-svd-", dir=parent) as folder:
        report = evaluate(train, extension, records, Path(folder), workers=workers,
                          keep_sample_ids=True, split_evaluator=scorer)
    report.update(job_id=os.environ["FITE_JOB_ID"], reference=metadata, elapsed_seconds=perf_counter() - started)
    Path(os.environ["FITE_OUTPUT"]).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
