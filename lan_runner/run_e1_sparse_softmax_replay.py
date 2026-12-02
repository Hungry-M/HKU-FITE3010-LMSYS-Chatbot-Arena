"""Compare a streamed sparse head against an audited development-fold ensemble."""

from __future__ import annotations

import json
import os
import shutil
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_e1_compute2 import FROZEN_WORD_BLEND_SPLIT_SHA256, RUNTIME, measure, sha256_bytes


def read_historical_fixed_blend(ids, fold, reference):
    import pandas as pd

    from lan_ml_api import sha256

    legacy_path = RUNTIME / f"historical-streamed-{fold.lower()}.csv"
    if sha256(legacy_path) != reference["historical_streamed_csv_sha256"]:
        raise ValueError("The archived fixed blend fingerprint differs")
    legacy = pd.read_csv(legacy_path, dtype={"sample_id": "string"}, float_precision="round_trip")
    columns = ["p_A", "p_B", "p_tie"]
    if (list(legacy) != ["sample_id", "fold", *columns] or not legacy["fold"].eq(fold).all()
            or not legacy["sample_id"].is_unique or set(legacy["sample_id"]) != set(ids)):
        raise ValueError(f"The archived fixed blend does not match the {fold} scope")
    return legacy.set_index("sample_id").loc[ids, columns].to_numpy()


def export_fixed_tie(output, ids, labels, control, ovr, streamed, blended, training, source, candidate_sha):
    import numpy as np
    import pandas as pd

    from arena.metrics import per_sample_log_loss
    from lan_ml_api import sha256
    from scripts.compare_e1_sparse_character import SPARSE_BLEND_WEIGHT, mix_decisive_sparse, mix_sparse

    reference = json.loads((RUNTIME / "official-fixed-tie-reference.json").read_bytes())
    config = RUNTIME / "official-fixed-tie-freeze.json"
    blocked_config = RUNTIME / "blocked-svd-freeze.json"
    freeze = json.loads(config.read_bytes())
    blocked = json.loads(blocked_config.read_bytes())
    fold = source["fold"]
    expected_rows = {"F1": 15_345, "F2": 15_138}
    if (fold != reference.get("fold", "F2") or len(ids) != expected_rows.get(fold) or source["validation_rows"] != len(ids)
            or source["train_validation_prompt_group_overlap"] or source["train_final_holdout_prompt_group_overlap"]
            or source["blend_weights"] != [0.45, 0.45, 0.1]
            or source["probability_sha256"] != reference["ovr_control_csv_sha256"]
            or sha256(config) != reference["official_config_sha256"]
            or sha256(blocked_config) != freeze["base_blocked_svd_freeze_sha256"]
            or candidate_sha != blocked["base_streamed_freeze_sha256"]
            or training.get("historical_iterations", training.get("iterations")) != reference["historical_iterations"]):
        raise ValueError(f"The {fold} replay metadata does not match the scored fixed-tie freeze")

    # The signed OvR export was formed by mix_sparse(tree, ovr) on these rows.
    tree = (control - SPARSE_BLEND_WEIGHT * ovr) / (1 - SPARSE_BLEND_WEIGHT)
    historic = read_historical_fixed_blend(ids, fold, reference)
    columns = ["p_A", "p_B", "p_tie"]
    direct = mix_sparse(tree, streamed)
    replay_difference = float(np.max(np.abs(blended - historic)))
    direct_difference = float(np.max(np.abs(direct - historic)))
    ovr_difference = float(np.max(np.abs(mix_sparse(tree, ovr) - control)))
    tree_loss = float(per_sample_log_loss(labels, tree).mean())
    if (replay_difference > 1e-12 or direct_difference > 1e-12 or ovr_difference > 1e-14
            or abs(tree_loss - reference["tree_equal_log_loss"]) > 1e-10):
        raise ValueError(f"Restored tree and streamed predictions do not reproduce {fold} controls")

    weight = freeze["decisive_sparse_weight"]
    probabilities = mix_decisive_sparse(tree, streamed, weight=weight)
    permutation = [1, 0, 2]
    swapped = mix_decisive_sparse(tree[:, permutation], streamed[:, permutation], weight=weight)[:, permutation]
    swap_error = float(np.max(np.abs(probabilities - swapped)))
    row_sum_error = float(np.max(np.abs(probabilities.sum(axis=1) - 1)))
    tie_difference = float(np.max(np.abs(probabilities[:, 2] - historic[:, 2])))
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any()
            or row_sum_error > 1e-12 or swap_error > 1e-12
            or not np.array_equal(probabilities[:, 2], direct[:, 2])):
        raise ValueError("Fixed-tie replay violated the probability or answer-order invariants")

    table = pd.DataFrame(probabilities, columns=columns)
    table.insert(0, "fold", fold)
    table.insert(0, "sample_id", ids)
    prediction_path = output / f"{fold.lower()}-58964621-probabilities.csv"
    table.to_csv(prediction_path, index=False, float_format="%.17g", lineterminator="\n")
    branches = table[["sample_id", "fold"]].copy()
    branches[[f"tree_{key}" for key in columns]] = tree
    branches[[f"streamed_{key}" for key in columns]] = streamed
    branch_path = output / f"{fold.lower()}-58964621-branches.csv"
    branches.to_csv(branch_path, index=False, float_format="%.17g", lineterminator="\n")
    inherited = (
        "split_sha256", "training_data_sha256", "training_rows", "training_prompt_groups",
        "outside_increment_fit_rows", "train_validation_prompt_group_overlap",
        "train_final_holdout_prompt_group_overlap", "validation_prompt_groups", "answer_order",
    )
    metadata = {
        **{key: source[key] for key in inherited},
        "kaggle_submission": 58964621, "kaggle_notebook_version": 1,
        "compute_request_id": os.environ["FITE_JOB_ID"], "fold": fold,
        "freeze_id": freeze["freeze_id"], "config_sha256": sha256(config),
        "blocked_config_sha256": sha256(blocked_config), "streamed_config_sha256": candidate_sha,
        "decisive_sparse_weight": weight, "tie_blend_weights": [0.45, 0.45, 0.1],
        "expected_validation_rows": len(ids), "validation_rows": len(ids), "coverage": 1.0,
        "missing_predictions": 0, "failed_predictions": 0,
        "tree_replay": "Invert the signed OvR ensemble using its refit sparse component; no tree refit",
        "streamed_replay": ("Restore from the signed streamed and OvR blends"
                            if reference.get("recover_from_archived_streamed_blend")
                            else "Refit the frozen streamed sparse model"),
        "ovr_control_request_id": source["compute_request_id"],
        "ovr_control_csv_sha256": source["probability_sha256"],
        "historical_streamed_request_id": reference["historical_streamed_request_id"],
        "historical_streamed_csv_sha256": reference["historical_streamed_csv_sha256"],
        "tree_equal_log_loss": tree_loss,
        "archived_replay_max_delta": replay_difference,
        "restored_fixed_blend_max_delta": direct_difference,
        "restored_ovr_max_delta": ovr_difference,
        "tie_max_delta_against_archived_streamed_blend": tie_difference,
        "max_row_sum_error": row_sum_error, "max_swap_error": swap_error,
        "log_loss": float(per_sample_log_loss(labels, probabilities).mean()),
        "probability_file": prediction_path.name, "probability_sha256": sha256(prediction_path),
        "branch_file": branch_path.name, "branch_sha256": sha256(branch_path),
    }
    (output / f"{fold.lower()}-58964621-metadata.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return metadata


def main():
    import numpy as np
    import pandas as pd

    from arena.data import ID_COLUMN, LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot, prompt_groups
    from arena.development import make_development_split
    from arena.metrics import per_sample_log_loss
    from lan_ml_api import DATA_SHA256, sha256
    from scripts.arena_char_workers import extract_independent
    from scripts.compare_e1_char_svd import fit_vocabulary
    from scripts.compare_e1_char_svd_training_data import paired_delta
    from scripts.compare_e1_sparse_character import (
        BATCH_ROWS, SPARSE_BLEND_WEIGHT, STREAMED_SOFTMAX_SETTINGS, orientations, predict_sparse_average,
        train_sparse_character, train_streamed_softmax,
    )
    from scripts.compare_e1_sparse_words import CharacterAndWordCounts, fit_word_counter, store_word_counts
    from scripts.low_memory_e1_projection import store_count_fields

    started = perf_counter()
    train = Path(os.environ["FITE_TRAIN"])
    extension = Path(os.environ["FITE_TRAIN_EXTENSION"])
    output = Path(os.environ["FITE_ARTIFACTS"])
    workers = int(os.environ["FITE_WORKERS"])
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    records = json.loads((RUNTIME / "char_svd_references.json").read_bytes())
    replay = json.loads((RUNTIME / "sparse-softmax-replay.json").read_bytes())
    official_reference = RUNTIME / "official-fixed-tie-reference.json"
    reference = json.loads(official_reference.read_bytes()) if official_reference.is_file() else {}
    recover_streamed = reference.get("recover_from_archived_streamed_blend", False)
    metadata = replay["probability_metadata"]
    scope = records["split"]
    freeze_path = RUNTIME / "streamed-softmax-freeze.json"
    candidate_sha = None
    if freeze_path.is_file():
        freeze = json.loads(freeze_path.read_bytes())
        if freeze["sparse_softmax_streamed"] != STREAMED_SOFTMAX_SETTINGS or freeze["feature_workers"] != workers:
            raise ValueError("Replay solver or workers differ from the frozen candidate")
        candidate_sha = sha256(freeze_path)
    protocol_bytes = (RUNTIME / "configs/ml_v1.json").read_bytes()
    protocol = json.loads(protocol_bytes)
    if (scope not in ("f1", "f2") or metadata["fold"] != scope.upper() or (scope == "f2" and candidate_sha is None)
            or metadata["kaggle_submission"] != 58830231
            or metadata["split_sha256"] != FROZEN_WORD_BLEND_SPLIT_SHA256
            or sha256_bytes(protocol_bytes.replace(b"\r\n", b"\n")).hexdigest() != FROZEN_WORD_BLEND_SPLIT_SHA256):
        raise ValueError("The sparse replay requires the frozen protocol and same-fold control")
    fold = int(scope[1:])
    source_hashes = metadata["training_data_sha256"]
    if (sha256(train) != source_hashes["kaggle_55k"] or source_hashes["kaggle_55k"] != DATA_SHA256
            or sha256(extension) != source_hashes["arena140k"]
            or source_hashes["arena140k"] != records["extension_sha256"]):
        raise ValueError("The sparse replay training inputs differ from the frozen control")
    probability_file = RUNTIME / f"frozen-word-blend-{scope}.csv"
    if sha256(probability_file) != metadata["probability_sha256"]:
        raise ValueError("The frozen probability fingerprint differs")
    frozen = pd.read_csv(probability_file, dtype={"sample_id": "string"}, float_precision="round_trip")
    probability_columns = ["p_A", "p_B", "p_tie"]
    if (list(frozen) != ["sample_id", "fold", *probability_columns] or not frozen["fold"].eq(scope.upper()).all()
            or frozen["sample_id"].isna().any() or frozen["sample_id"].duplicated().any()):
        raise ValueError("The frozen probability schema or row keys differ")

    columns = [*PROMPT_COLUMNS, *LABEL_COLUMNS]
    official = pd.read_csv(train, usecols=[ID_COLUMN, *columns], dtype={ID_COLUMN: "string"})
    split = make_development_split(official, **{key: protocol[key] for key in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    development = official.loc[~split.holdout]
    del official
    extra = pd.read_csv(extension, usecols=columns)
    extra_groups = set(prompt_groups(extra["prompt"]))
    if len(extra) != records["extension_rows"] or extra_groups & set(split.groups):
        raise ValueError("The extension differs from the audited disjoint snapshot")
    valid = split.folds == fold
    official_fit = np.flatnonzero(~valid)
    validation = np.flatnonzero(valid)
    development_groups = split.groups[~split.holdout]
    groups = development_groups[validation]
    training_groups = set(development_groups[official_fit]) | extra_groups
    if training_groups & (set(groups) | set(split.groups[split.holdout])):
        raise ValueError("The sparse replay shares a frozen validation or holdout Prompt group")
    ids = development[ID_COLUMN].iloc[validation].tolist()
    if (len(ids) != metadata["validation_rows"] or len(set(groups)) != metadata["validation_prompt_groups"]
            or set(ids) != set(frozen["sample_id"])):
        raise ValueError("The frozen probability keys do not cover the validation rows")
    control = frozen.set_index("sample_id").loc[ids, probability_columns].to_numpy()
    frame = pd.concat([development[columns], extra], ignore_index=True)
    fit = {"55k": official_fit,
           "expanded": np.concatenate((official_fit, np.arange(len(development), len(frame))))}
    if len(fit["expanded"]) != metadata["training_rows"]["expanded"]:
        raise ValueError("The sparse replay has a different training row count")
    del development, extra, frozen, split

    stages = {}
    stage = partial(measure, stages, track_rss=True)
    seed = protocol["seed"]
    parent = max((extension.parent, Path(os.environ["FITE_WORK"])), key=lambda p: shutil.disk_usage(p).free)
    if shutil.disk_usage(parent).free < 12 * 1024**3:
        raise OSError("The streamed sparse comparison needs 12 GiB of scratch space")
    with TemporaryDirectory(prefix="e1-streamed-softmax-", dir=parent) as folder:
        scratch = Path(folder)
        with stage("vocabulary"):
            vocabulary = fit_vocabulary(frame, official_fit)
        with stage("character_counts"):
            features, counts, extraction = extract_independent(frame, vocabulary, scratch, workers,
                                                                batch_rows=256, persistent=True)
            counts = store_count_fields(counts, scratch)
        lengths = (features["a_chars"] + features["b_chars"]).to_numpy()
        threshold = int(np.quantile(lengths[official_fit], 0.90, method="higher"))
        del features
        with stage("word_counts"):
            counter = fit_word_counter(frame, official_fit, seed=seed)
            needed = np.union1d(fit["expanded"], validation)
            words = store_word_counts(frame, needed, scratch, counter=counter)
        labels = labels_from_one_hot(frame)
        del frame, counter
        fields = tuple(CharacterAndWordCounts(char, word) for char, word in zip(counts, words, strict=True))
        with stage("sparse_character_and_words"):
            ovr, idf = train_sparse_character(fields, fit, labels, seed=seed)
        if not recover_streamed:
            candidate, training = train_streamed_softmax(fields, fit, labels, idf, scratch, stage=stage)
        ovr_parts, candidate_parts = [], []
        with stage("sparse_heads_prediction"):
            for start in range(0, len(validation), BATCH_ROWS):
                original, swapped = orientations(fields, validation[start:start + BATCH_ROWS], idf)
                ovr_parts.append(predict_sparse_average(ovr, original, swapped))
                if not recover_streamed:
                    candidate_parts.append(predict_sparse_average(candidate, original, swapped))
    validation_y = labels[validation]
    ovr_prob = np.vstack(ovr_parts)
    if recover_streamed:
        archived = read_historical_fixed_blend(ids, scope.upper(), reference)
        candidate_prob = ovr_prob + (archived - control) / SPARSE_BLEND_WEIGHT
        training = {"source": f"signed previous {scope.upper()} replay", "historical_iterations": reference["historical_iterations"]}
    else:
        candidate_prob = np.vstack(candidate_parts)
    # Both tree components are already present in the audited official blend.
    blended = control + SPARSE_BLEND_WEIGHT * (candidate_prob - ovr_prob)
    for probabilities in (control, ovr_prob, candidate_prob, blended):
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-12, rtol=0)):
            raise ValueError("Invalid replay probabilities")
    loss_control = per_sample_log_loss(validation_y, control)
    loss_candidate = per_sample_log_loss(validation_y, blended)
    loss_ovr = float(per_sample_log_loss(validation_y, ovr_prob).mean())
    if (abs(loss_control.mean() - metadata["log_loss"]) > 1e-6
            or abs(loss_ovr - replay["historical_ovr_head_log_loss"]) > 1e-6):
        raise ValueError("The frozen ensemble or recomputed OvR head did not reproduce its audited score")
    differences = loss_candidate - loss_control
    subsets = {"a_win": validation_y == 0, "b_win": validation_y == 1, "tie": validation_y == 2,
               "long_answer": lengths[validation] >= threshold}
    prediction_path = output / f"streamed-softmax-{scope}-probabilities.csv"
    predictions = pd.DataFrame(blended, columns=probability_columns)
    predictions.insert(0, "fold", scope.upper())
    predictions.insert(0, "sample_id", ids)
    predictions.to_csv(prediction_path, index=False, float_format="%.17g", lineterminator="\n")
    report = {
        "scope": scope, "status": "complete", "job_id": os.environ["FITE_JOB_ID"],
        "validation_rows": len(ids), "split_sha256": metadata["split_sha256"],
        "training_data_sha256": source_hashes, "train_validation_prompt_group_overlap": 0,
        "frozen_blend_sha256": metadata["probability_sha256"], "streamed_blend_sha256": sha256(prediction_path),
        **({"candidate_freeze_sha256": candidate_sha} if candidate_sha is not None else {}),
        "control_log_loss": float(loss_control.mean()), "streamed_log_loss": float(loss_candidate.mean()),
        "ovr_head_log_loss": loss_ovr, "historical_saga": replay["historical_saga"],
        "paired_delta": paired_delta(differences, groups, seed + fold),
        "blend_probability_max_abs_delta": float(np.max(np.abs(blended - control))),
        "subsets": {name: {"rows": int(mask.sum()), "delta": float(differences[mask].mean())}
                    for name, mask in subsets.items()},
        "training": training, "stages": stages, "count_extraction": extraction,
        "elapsed_seconds": perf_counter() - started,
    }
    if reference:
        report["official_fixed_tie"] = export_fixed_tie(
            output, ids, validation_y, control, ovr_prob, candidate_prob, blended, training, metadata, candidate_sha,
        )
    Path(os.environ["FITE_OUTPUT"]).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
