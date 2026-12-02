"""Measure the effect of adding Arena 140k with and without character SVD."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from arena.data import ID_COLUMN, LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot, prompt_groups
from arena.development import make_development_split
from arena.metrics import bootstrap_group_mean_ci, bootstrap_group_means, per_sample_log_loss
from scripts.arena_char_workers import extract_independent
from scripts.compare_e1_char_svd import COMPONENTS, VOCAB_ROWS, fit_vocabulary, project_fields
from scripts.run_ml_development import fit_and_score
from scripts.train_lgbm_baseline import build_lgbm_classifier

ROOT = Path(__file__).resolve().parents[1]
CONTRASTS = {
    "expansion_e1": ("55k_e1", "expanded_e1"),
    "expansion_char_svd": ("55k_char_svd", "expanded_char_svd"),
    "char_svd_55k": ("55k_e1", "55k_char_svd"),
    "char_svd_expanded": ("expanded_e1", "expanded_char_svd"),
}
SOURCE_WEIGHTS = {"weight_1": 1.0, "weight_0.5": 0.5, "weight_0.25": 0.25}
WEIGHT_CONTRASTS = {name: ("weight_1", name) for name in ("weight_0.5", "weight_0.25")}
BOOTSTRAP_DRAW_SCALE = 10**9


def paired_delta(values, groups, seed, *, keep_draws=False):
    if keep_draws:
        draws, mean = bootstrap_group_means(values, groups, seed=seed)
        lower, upper = np.quantile(draws, [0.025, 0.975])
        return {
            "candidate_minus_reference": mean,
            "prompt_group_bootstrap_95_ci": [float(lower), float(upper)],
            "bootstrap_draws_scale": BOOTSTRAP_DRAW_SCALE,
            "bootstrap_fold_mean_draws_scaled": np.rint(draws * BOOTSTRAP_DRAW_SCALE).astype(np.int64).tolist(),
        }
    low, high, mean = bootstrap_group_mean_ci(values, groups, seed=seed)
    return {"candidate_minus_reference": mean, "prompt_group_bootstrap_95_ci": [low, high]}


def evaluate_split(frame, fit, validation, groups, expected_e1, scratch, *, seed, workers,
                   source_reference=None, bootstrap_seed=None):
    """Fit vocabulary on shared 55k rows, then refit each training pipeline."""
    vocabulary = fit_vocabulary(frame, fit["55k"])
    features, counts, extraction = extract_independent(frame, vocabulary, scratch, workers, batch_rows=256)
    labels = labels_from_one_hot(frame)
    validation_y = labels[validation]
    validation_x = features.iloc[validation]
    lengths = (features["a_chars"] + features["b_chars"]).to_numpy()
    long_threshold = int(np.quantile(lengths[fit["55k"]], 0.90, method="higher"))
    subsets = {"a_win": validation_y == 0, "b_win": validation_y == 1, "tie": validation_y == 2,
               "long_answer": lengths[validation] >= long_threshold}

    def score(training_x, prediction_x, train_rows, sample_weight=None):
        model = build_lgbm_classifier(trees=500, seed=seed)
        metrics, probabilities = fit_and_score(
            model, training_x, labels[train_rows], prediction_x, validation_y, return_probabilities=True,
            sample_weight=sample_weight,
        )
        losses = per_sample_log_loss(validation_y, probabilities)
        return {
            "fit_rows": len(train_rows), "log_loss": metrics["log_loss"], "accuracy": metrics["accuracy"],
            "subsets": {name: {"rows": int(mask.sum()), "log_loss": float(losses[mask].mean()) if mask.any() else None}
                        for name, mask in subsets.items()},
        }, losses

    variants, losses = {}, {}
    columns = [*features.columns, *(f"char_svd_{i}" for i in range(3 * COMPONENTS))]
    fitted_layouts = fit if source_reference is None else {"expanded": fit["expanded"]}
    for name, rows in fitted_layouts.items():
        if source_reference is None:
            baseline = f"{name}_e1"
            variants[baseline], losses[baseline] = score(features.iloc[rows], validation_x, rows)
            if abs(variants[baseline]["log_loss"] - expected_e1[name]) > 1e-6:
                raise ValueError(f"{baseline} did not reproduce the audited split")

        nnz = sum(int(np.sum(field.indptr[rows + 1] - field.indptr[rows], dtype=np.int64)) for field in counts)
        required = 8 * nnz + 384 * 1024**2
        free = shutil.disk_usage(scratch).free
        if free < required:
            return {"status": "insufficient_projection_space", "variant": name,
                    "available_scratch_bytes": free, "required_scratch_bytes": required}, {}
        train_char, validation_char = project_fields(counts, rows, validation, scratch)
        training_x = pd.DataFrame(np.hstack([features.iloc[rows], train_char]), columns=columns)
        prediction_x = pd.DataFrame(np.hstack([validation_x, validation_char]), columns=columns)
        if source_reference is None:
            candidate = f"{name}_char_svd"
            variants[candidate], losses[candidate] = score(training_x, prediction_x, rows)
        else:
            official = np.isin(rows, fit["55k"])
            for candidate, relative in SOURCE_WEIGHTS.items():
                weights = np.where(official, 1.0, relative)
                weights /= weights.mean()
                fit_weights = None if relative == 1.0 else weights
                variant, losses[candidate] = score(training_x, prediction_x, rows, fit_weights)
                if relative == 1.0 and abs(variant["log_loss"] - source_reference) > 1e-6:
                    raise ValueError("equal-weight character baseline did not reproduce the audited split")
                variants[candidate] = {**variant, "relative_external_weight": relative,
                                       "official_rows": int(official.sum()), "external_rows": int((~official).sum()),
                                       "official_weight_total": float(weights[official].sum()),
                                       "external_weight_total": float(weights[~official].sum())}
        del training_x, prediction_x, train_char, validation_char
    del counts

    contrasts = CONTRASTS if source_reference is None else WEIGHT_CONTRASTS
    differences = {name: losses[candidate] - losses[reference] for name, (reference, candidate) in contrasts.items()}
    return {"status": "complete", "validation_rows": len(validation), "variants": variants,
            "vocabulary_size": len(vocabulary), "long_answer_threshold": long_threshold,
            "count_extraction": extraction,
            "deltas": {name: paired_delta(values, groups, seed if bootstrap_seed is None else bootstrap_seed,
                                          keep_draws=bootstrap_seed is not None)
                       for name, values in differences.items()}}, differences


def evaluate(train_path, extension_path, records, scratch, *, workers, split_evaluator=evaluate_split,
             keep_sample_ids=False):
    protocol = json.loads((ROOT / "configs" / "ml_v1.json").read_bytes())
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    if keep_sample_ids or "composition_reference" in records:
        columns = (ID_COLUMN, *columns)
    id_types = {ID_COLUMN: "string"} if keep_sample_ids else None
    official = pd.read_csv(train_path, usecols=columns, dtype=id_types)
    split = make_development_split(official, **{name: protocol[name] for name in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    development = official.loc[~split.holdout]
    development_groups = split.groups[~split.holdout]
    del official
    extension = pd.read_csv(extension_path, usecols=columns, dtype=id_types)
    extension_groups = prompt_groups(extension["prompt"])
    if len(extension) != records["extension_rows"] or set(extension_groups) & set(split.groups):
        raise ValueError("unexpected extension row count or overlapping prompts")
    assignments = np.load(records["partition"], allow_pickle=False)
    if assignments.dtype != np.int8 or assignments.shape != (len(extension),) or not np.isin(assignments, [0, 1, 2]).all():
        raise ValueError("invalid 140k time split assignment")
    early, late = assignments == 1, assignments == 2
    if (early.sum(), late.sum(), (~early & ~late).sum()) != (87_621, 19_431, 529) or (
        set(extension_groups[early]) & set(extension_groups[late])
    ):
        raise ValueError("the historical time split did not reproduce")
    combined = pd.concat([development, extension], ignore_index=True)
    development_ids = np.arange(len(development))
    extension_ids = np.arange(len(development), len(combined))
    del development, extension

    selected = records.get("split", "all")
    source_reference = records.get("source_weight_reference")
    report = {"status": "complete", "extension_rows": records["extension_rows"],
              "extension_sha256": records["extension_sha256"], "vocabulary_training_rows": VOCAB_ROWS,
              "svd_components_per_field": COMPONENTS, "scope": selected, "folds": []}
    folds, validation_groups = report["folds"], []
    differences = {}
    for ref in sorted(records["folds"], key=lambda item: item["fold"]):
        fold = ref["fold"]
        if selected not in ("all", "development", f"f{fold}"):
            continue
        mask = split.folds == fold
        if (int((~mask).sum()), int(mask.sum())) != (ref["kaggle_fit_rows"], ref["validation_rows"]):
            raise ValueError("the historical fold sizes did not reproduce")
        shared = development_ids[~mask]
        fit = {"55k": shared, "expanded": np.concatenate([shared, extension_ids])}
        groups = development_groups[mask]
        expected_e1 = {"55k": ref["baseline"]["log_loss"], "expanded": ref["augmented"]["log_loss"]}
        with TemporaryDirectory(prefix=f"f{fold}-", dir=scratch) as folder:
            weight_options = {} if source_reference is None else {
                "source_reference": source_reference[f"f{fold}"], "bootstrap_seed": protocol["seed"] + fold,
            }
            if "composition_reference" in records or "swap_reference" in records:
                weight_options["bootstrap_seed"] = protocol["seed"] + fold
            result, fold_deltas = split_evaluator(combined, fit, development_ids[mask], groups, expected_e1,
                                                  Path(folder), seed=protocol["seed"], workers=workers, **weight_options)
        folds.append({"fold": fold, **result})
        if result["status"] != "complete":
            return {**report, "status": "failed"}
        validation_groups.append(groups)
        for name, values in fold_deltas.items():
            differences.setdefault(name, []).append(values)

    if folds:
        report["row_weighted"] = summarize_folds(folds, differences, validation_groups, protocol["seed"])
    if selected in ("all", "time"):
        time_frame = combined.iloc[np.concatenate([development_ids, extension_ids[early], extension_ids[late]])]
        del combined
        with TemporaryDirectory(prefix="time-", dir=scratch) as folder:
            time_reference = None if source_reference is None else source_reference["time"]
            time_result = evaluate_time(time_frame, len(development_ids), int(early.sum()), extension_groups[late],
                                        records["time_e1"], Path(folder), protocol["seed"], workers, time_reference,
                                        split_evaluator=split_evaluator)
        report["time_validation"] = time_result
        if time_result["status"] != "complete":
            report["status"] = "failed"
    return report


def summarize_folds(folds, differences, validation_groups, seed):
    row_count = sum(fold["validation_rows"] for fold in folds)
    summary = {"validation_rows": row_count, "variants": {}, "deltas": {}}
    for name in folds[0]["variants"]:
        scores = [fold["variants"][name] for fold in folds]
        summary["variants"][name] = {
            metric: float(np.average([score[metric] for score in scores], weights=[f["validation_rows"] for f in folds]))
            for metric in ("log_loss", "accuracy")
        }
        buckets = summary["variants"][name]["subsets"] = {}
        for bucket in scores[0]["subsets"]:
            entries = [score["subsets"][bucket] for score in scores if score["subsets"][bucket]["rows"]]
            count = sum(entry["rows"] for entry in entries)
            buckets[bucket] = {"rows": count, "log_loss":
                               sum(entry["log_loss"] * entry["rows"] for entry in entries) / count if count else None}
    groups = np.concatenate(validation_groups)
    for name, values in differences.items():
        summary["deltas"][name] = paired_delta(np.concatenate(values), groups, seed)
    return summary


def evaluate_time(frame, official_rows, early_rows, groups, expected_e1, scratch, seed, workers, source_reference=None,
                  *, split_evaluator=evaluate_split):
    fit = {"55k": np.arange(official_rows), "expanded": np.arange(official_rows + early_rows)}
    validation = np.arange(official_rows + early_rows, len(frame))
    options = {} if source_reference is None else {"source_reference": source_reference}
    result, _ = split_evaluator(frame, fit, validation, groups, expected_e1, scratch, seed=seed, workers=workers,
                                **options)
    return result
