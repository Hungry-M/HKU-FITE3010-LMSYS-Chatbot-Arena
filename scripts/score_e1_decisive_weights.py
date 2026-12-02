"""Replay one shared A/B weight while preserving each fixed blend's tie probability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.score_e1_length_weights import (
    CALIBRATION_FOLDS, ROOT, SPARSE_BLEND_WEIGHT, best_weight, file_sha256, mix, read_f0_export, summarize_subsets,
)
from scripts.score_e1_task_time_confirmation import add_temporal_args, read_export, read_temporal_panels
from scripts.score_e1_task_weights import load_classifier
from scripts.compare_e1_sparse_character import decisive_probabilities, mix_decisive_sparse
from arena.metrics import bootstrap_group_mean_ci, per_sample_log_loss
from arena.splits import make_group_folds


def fit_weights(tree, sparse, labels):
    decisive = labels != 2
    if not decisive.any():
        raise ValueError("Fitting a decisive weight requires actual A or B wins")
    global_weight = best_weight(tree, sparse, labels)
    decisive_weight = best_weight(decisive_probabilities(tree[decisive]), decisive_probabilities(sparse[decisive]),
                                  labels[decisive])
    return {"global": global_weight, "decisive": decisive_weight}


def predict(tree, sparse, weights):
    return {"fixed": mix(tree, sparse, SPARSE_BLEND_WEIGHT), "global": mix(tree, sparse, weights["global"]),
            "decisive": mix_decisive_sparse(tree, sparse, weight=weights["decisive"])}


def summarize(labels, groups, predictions, masks, *, seed):
    if not np.array_equal(predictions["fixed"][:, 2], predictions["decisive"][:, 2]):
        raise ValueError("The fixed and decisive mixtures must have identical per-row tie probabilities")
    losses = {name: per_sample_log_loss(labels, values) for name, values in predictions.items()}
    comparisons = {}
    for candidate, control in (("global", "fixed"), ("decisive", "fixed"), ("decisive", "global")):
        lower, upper, mean = bootstrap_group_mean_ci(losses[candidate] - losses[control], groups, seed=seed)
        comparisons[f"{candidate}_minus_{control}"] = {"delta": mean, "ci95": [lower, upper]}
    subsets = {**masks, "a_win": labels == 0, "b_win": labels == 1, "tie": labels == 2}
    return {"rows": len(labels), "prompt_groups": len(set(groups)),
            "log_loss": {name: float(value.mean()) for name, value in losses.items()},
            "max_tie_probability_delta": 0.0, "comparisons": comparisons,
            "subsets": summarize_subsets(subsets, losses, groups)}


def assess_f0(args):
    table, branches, labels, groups, _, seed, report, export = read_f0_export(
        args.f0_archive, args.f0_receipt, args.train, ROOT / "configs/ml_v1.json",
    )
    folds = make_group_folds(groups, labels, n_splits=CALIBRATION_FOLDS, seed=seed)
    tree = branches["tree"]
    long = table["answer_chars"].to_numpy() >= report["comparison"]["long_answer_threshold"]
    results = {}
    for name in ("ovr", "streamed"):
        sparse = branches[name]
        probabilities = {key: np.empty_like(tree) for key in ("fixed", "global", "decisive")}
        audits = []
        for fold in range(CALIBRATION_FOLDS):
            score = folds == fold
            if set(groups[score]) & set(groups[~score]):
                raise ValueError("An F0 Prompt group overlaps fitting and scoring")
            weights = fit_weights(tree[~score], sparse[~score], labels[~score])
            for key, value in predict(tree[score], sparse[score], weights).items():
                probabilities[key][score] = value
            audits.append({"fold": fold, "evaluated_rows": int(score.sum()), **weights})
        results[name] = {**summarize(labels, groups, probabilities, {"historical_long_answer": long}, seed=seed),
                         "fit_audits": audits}
    return {"job_id": report["job_id"], "branch_csv_sha256": export["sha256"], "heads": results}


def assess_time(args):
    classifier = load_classifier(args.classifier)
    head = args.time_head
    extra_audit = verify_streamed_calibration(args) if head == "streamed" else {}
    calibration, outer, calibration_id, outer_id, seed = read_temporal_panels(args, classifier, head=head)
    cal_tree, cal_sparse, cal_labels, *_ = calibration
    tree, sparse, labels, groups, _, lengths, _ = outer
    weights = fit_weights(cal_tree, cal_sparse, cal_labels)
    masks = {name: lengths == name for name in classifier.LENGTH_GROUPS}
    return {**summarize(labels, groups, predict(tree, sparse, weights), masks, seed=seed),
            "head": head, "calibration_job_id": calibration_id, "outer_job_id": outer_id,
            "calibration_rows": len(cal_labels), "fit_weights": weights, **extra_audit}


def verify_streamed_calibration(args):
    from scripts.summarize_e1_streamed_validation import optimizer_verified

    revision_path = ROOT / "configs/ml_v1_e1_char_word_streamed_softmax.json"
    freeze_hash = file_sha256(revision_path)
    settings = json.loads(revision_path.read_bytes())["sparse_softmax_streamed"]
    replay, table = read_export(args.calibration_archive, args.calibration_receipt, calibration=True)
    archived, baseline = read_export(args.reference_calibration_archive, args.reference_calibration_receipt, calibration=True)
    time, _ = read_export(args.time_archive, args.time_receipt, calibration=False)
    if replay.get("candidate_freeze_sha256") != freeze_hash or time.get("candidate_freeze_sha256") != freeze_hash:
        raise ValueError("The streamed calibration and time evaluation use a different candidate freeze")
    if (replay["comparison"]["training_side_audit"] != archived["comparison"]["training_side_audit"]
            or replay["increment_sha256"] != archived["increment_sha256"] or len(table) != len(baseline)
            or set(table.index) != set(baseline.index)):
        raise ValueError("The streamed calibration uses a different training-side panel or source")
    controls = [f"{name}_p_{label}" for name in ("tree", "ovr") for label in ("A", "B", "tie")]
    differences = np.abs(table.loc[baseline.index, controls].to_numpy() - baseline[controls].to_numpy())
    if not np.isfinite(differences).all() or differences.max() > 1e-10:
        raise ValueError("The streamed calibration did not reproduce the archived tree and OvR probabilities")
    reports = {"calibration": replay, "time": time}
    optimizer = {}
    for name, report in reports.items():
        training = report["comparison"]["variants"]["sparse_softmax_streamed"]["training"]
        optimizer[name] = {"iterations": training["iterations"], "gradient_max_abs": training["gradient_max_abs"],
                           "objective_window_span": training["objective_window_span"],
                           "meets_frozen_stop_conditions": optimizer_verified(training, settings)}
    return {"candidate_freeze_sha256": freeze_hash, "reference_calibration_job_id": archived["job_id"],
            "archived_control_max_probability_delta": float(differences.max()), "optimizer": optimizer}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_temporal_args(parser)
    parser.add_argument("--time-head", choices=("ovr", "streamed"), default="ovr")
    parser.add_argument("--reference-calibration-archive", type=Path)
    parser.add_argument("--reference-calibration-receipt", type=Path)
    for argument in ("f0-archive", "f0-receipt", "train", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    if args.time_head == "streamed" and not (args.reference_calibration_archive and args.reference_calibration_receipt):
        parser.error("streamed calibration requires the verified reference archive and receipt")
    time_key = f"time_{args.time_head}_replay"
    result = {"fit": "mix conditional A/B branch probabilities against actual winners; keep p_tie at fixed 45/45/10",
              "f0_prompt_cross_fit": assess_f0(args), time_key: assess_time(args)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"f0": {name: head["comparisons"] for name, head in result["f0_prompt_cross_fit"]["heads"].items()},
                      "time": result[time_key]["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
