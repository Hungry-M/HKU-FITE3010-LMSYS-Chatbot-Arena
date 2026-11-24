"""Compare original-order E1 predictions with the average of both answer orders."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd

from arena.data import labels_from_one_hot
from arena.metrics import multiclass_accuracy, per_sample_log_loss
from scripts.arena_char_workers import extract_independent
from scripts.compare_e1_char_svd import COMPONENTS, fit_vocabulary, project_fields
from scripts.compare_e1_char_svd_training_data import SOURCE_WEIGHTS, paired_delta
from scripts.run_ml_development import fit_and_score
from scripts.train_lgbm_baseline import build_lgbm_classifier

PROMPT_OVERLAP = {"prompt_response_a_jaccard": "prompt_response_b_jaccard",
                  "prompt_response_b_jaccard": "prompt_response_a_jaccard"}
SYMMETRIC_FEATURES = {"same_response", "response_jaccard"}


def swap_pair_features(features):
    """Apply the exact answer exchange to the existing E1 numeric columns."""
    source_names, signs = [], []
    for name in features.columns:
        sign = 1
        if name in PROMPT_OVERLAP:
            source = PROMPT_OVERLAP[name]
        elif name.startswith("a_"):
            source = "b_" + name[2:]
        elif name.startswith("b_"):
            source = "a_" + name[2:]
        elif name.startswith("diff_") or name == "log_char_ratio":
            source, sign = name, -1
        elif name.startswith(("prompt_", "absdiff_")) or name in SYMMETRIC_FEATURES:
            source = name
        else:
            raise ValueError(f"unrecognized E1 feature for answer exchange: {name}")
        source_names.append(source)
        signs.append(sign)
    return features[source_names].to_numpy() * np.asarray(signs, dtype=np.float32)


def predict_swap_average(model, features, projections, columns, *, original=None):
    """Score the two orderings with the same fitted model, then align the classes."""
    prompt, a, b = projections
    if original is None:
        original_design = pd.DataFrame(np.hstack([features, prompt, a, b]), columns=columns)
        original = model.predict_proba(original_design)
    swapped_design = pd.DataFrame(np.hstack([swap_pair_features(features), prompt, b, a]), columns=columns)
    swapped = model.predict_proba(swapped_design)[:, [1, 0, 2]]
    return (original + swapped) * 0.5


def augment_answer_orders(features, projections, labels, weights, columns):
    """Keep each battle's total weight while training on both orientations."""
    prompt, a, b = projections
    original = np.hstack([features, prompt, a, b])
    swapped = np.hstack([swap_pair_features(features), prompt, b, a])
    design = pd.DataFrame(np.vstack([original, swapped]), columns=columns)
    return design, np.concatenate([labels, np.array([1, 0, 2])[labels]]), np.tile(weights * 0.5, 2)


def tie_reliability(labels, probabilities, long_answer):
    """Compare mean predicted tie probability and observed tie rate in fixed bins."""
    predicted = probabilities[:, 2]
    cutoffs = np.linspace(0.1, 0.9, 9)
    bins = np.searchsorted(cutoffs, predicted, side="right")
    result = {}
    for name, subset in (("long_answer", long_answer), ("other_answer", ~long_answer)):
        groups = []
        for i in range(len(cutoffs) + 1):
            selected = subset & (bins == i)
            rows = int(selected.sum())
            groups.append({"rows": rows, "mean_probability": float(predicted[selected].mean()) if rows else None,
                           "ties": int((labels[selected] == 2).sum())})
        result[name] = groups
    return result


def evaluate_swap_split(frame, fit, validation, groups, _expected_e1, scratch, *, seed, workers,
                        baseline, bootstrap_seed=None, augmentation_reference=None, followup=None):
    official, expanded = fit["55k"], fit["expanded"]
    vocabulary = fit_vocabulary(frame, official)
    features, counts, extraction = extract_independent(frame, vocabulary, scratch, workers, batch_rows=256)
    nnz = sum(int(np.sum(field.indptr[expanded + 1] - field.indptr[expanded], dtype=np.int64)) for field in counts)
    required = 8 * nnz + 384 * 1024**2
    free = shutil.disk_usage(scratch).free
    if free < required:
        return {"status": "insufficient_projection_space", "available_scratch_bytes": free,
                "required_scratch_bytes": required}, {}
    train_char, validation_char = project_fields(counts, expanded, validation, scratch)
    del counts
    labels = labels_from_one_hot(frame)
    validation_y = labels[validation]
    validation_x = features.iloc[validation]
    columns = [*features.columns, *(f"char_svd_{i}" for i in range(3 * COMPONENTS))]
    train_design = pd.DataFrame(np.hstack([features.iloc[expanded], train_char]), columns=columns)
    original_design = pd.DataFrame(np.hstack([validation_x, validation_char]), columns=columns)
    official_mask = np.isin(expanded, official)
    weights = np.where(official_mask, 1.0, SOURCE_WEIGHTS["weight_0.5"])
    weights /= weights.mean()
    model = build_lgbm_classifier(trees=500, seed=seed)
    metrics, original = fit_and_score(model, train_design, labels[expanded], original_design, validation_y,
                                      return_probabilities=True, sample_weight=weights)
    if abs(metrics["log_loss"] - baseline) > 1e-6:
        raise ValueError("original-order weighted model did not reproduce the reference")

    averaged = predict_swap_average(model, validation_x, np.hsplit(validation_char, 3), columns, original=original)
    if not np.allclose(averaged.sum(axis=1), 1.0) or not np.isfinite(averaged).all():
        raise ValueError("invalid averaged probability rows")

    lengths = (features["a_chars"] + features["b_chars"]).to_numpy()
    long_threshold = int(np.quantile(lengths[official], 0.90, method="higher"))
    subsets = {"a_win": validation_y == 0, "b_win": validation_y == 1, "tie": validation_y == 2,
               "long_answer": lengths[validation] >= long_threshold}
    predictions = {"original": original, "swap_average": averaged}
    extra, extra_fits, candidate = {}, 0, None
    swap_reference = followup["reference"] if followup else augmentation_reference
    if swap_reference is not None:
        if abs(per_sample_log_loss(validation_y, averaged).mean() - swap_reference) > 1e-6:
            raise ValueError("swap-average model did not reproduce the audited reference")
        extra["swap_reference_log_loss"] = swap_reference
        del train_design
    if augmentation_reference is not None:
        augmented_x, augmented_y, augmented_weights = augment_answer_orders(
            features.iloc[expanded], np.hsplit(train_char, 3), labels[expanded], weights, columns,
        )
        augmented_model = build_lgbm_classifier(trees=500, seed=seed)
        _, augmented_original = fit_and_score(
            augmented_model, augmented_x, augmented_y, original_design, validation_y,
            return_probabilities=True, sample_weight=augmented_weights,
        )
        augmented = predict_swap_average(augmented_model, validation_x, np.hsplit(validation_char, 3), columns,
                                         original=augmented_original)
        candidate, extra_fits = "augmented_swap_average", 1
        predictions[candidate] = augmented
        extra.update(original_total_weight=float(weights.sum()), augmented_total_weight=float(augmented_weights.sum()))
    elif followup:
        from scripts.compare_e1_char_svd_followups import predict_followup

        candidate = followup["method"]
        probabilities, extra_fits, metadata = predict_followup(
            candidate, frame, expanded, validation, features, train_char, validation_char, labels, weights, seed=seed,
        )
        predictions[candidate] = probabilities
        extra["candidate_metadata"] = metadata
    variants, losses = {}, {}
    for name, probabilities in predictions.items():
        loss = per_sample_log_loss(validation_y, probabilities)
        losses[name] = loss
        variants[name] = {
            "fit_rows": len(expanded) * (2 if name == "augmented_swap_average" else 1), "log_loss": float(loss.mean()),
            "accuracy": multiclass_accuracy(validation_y, probabilities),
            "subsets": {key: {"rows": int(mask.sum()), "log_loss": float(loss[mask].mean()) if mask.any() else None}
                        for key, mask in subsets.items()},
        }
    differences = {"swap_average_minus_original": losses["swap_average"] - losses["original"]}
    if candidate is not None:
        name = "augmentation" if augmentation_reference is not None else candidate
        differences[f"{name}_minus_swap_average"] = losses[candidate] - losses["swap_average"]
        extra["tie_reliability"] = {name: tie_reliability(validation_y, predictions[name], subsets["long_answer"])
                                    for name in ("swap_average", candidate)}
    seed_for_interval = seed if bootstrap_seed is None else bootstrap_seed
    return {
        "status": "complete", "validation_rows": len(validation), "variants": variants,
        "reference_log_loss": baseline, "model_fits": 1 + extra_fits,
        "external_relative_weight": SOURCE_WEIGHTS["weight_0.5"],
        "vocabulary_size": len(vocabulary), "long_answer_threshold": long_threshold, "count_extraction": extraction,
        "deltas": {name: paired_delta(values, groups, seed_for_interval, keep_draws=bootstrap_seed is not None)
                   for name, values in differences.items()},
        **extra,
    }, differences
