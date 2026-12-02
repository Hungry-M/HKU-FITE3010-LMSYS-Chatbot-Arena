"""Fit task weights on early Arena140k OOF predictions and score the frozen time panel."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.score_e1_task_weights import CLASSIFIER_SHA256, assign_groups, load_classifier
from scripts.score_e1_length_weights import (
    SHRINKAGE_PROMPT_GROUPS, SPARSE_BLEND_WEIGHT, file_sha256, fit_group_weights, mix, summarize_subsets,
)
from arena.data import ID_COLUMN, LABEL_COLUMNS, labels_from_one_hot, prompt_groups
from arena.metrics import bootstrap_group_mean_ci, per_sample_log_loss
from arena.splits import make_hash_group_holdout
from scripts.compare_e1_conditional_blend import CALIBRATION_FRACTION, CALIBRATION_SALT


CONTROL = "blend_sparse_character_and_words"


def read_export(archive_path, receipt_path, *, calibration):
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["status"] != "succeeded" or file_sha256(archive_path) != receipt["result_sha256"]:
        raise ValueError("The branch archive differs from the verified target receipt")
    with ZipFile(archive_path) as archive:
        report = json.loads(archive.read("artifacts/report.json"))
        variants = report["comparison"]["variants"]
        export = (variants[CONTROL]["calibration_export"] if calibration
                  else variants["blend_sparse_softmax_streamed"]["branch_export"])
        data = archive.read("artifacts/" + export["file"])
    if (report["status"] != "complete" or report["job_id"] != receipt["id"] or report["scope"] != "time"
            or sha256(data).hexdigest() != export["sha256"]):
        raise ValueError("The exported probabilities do not match the signed time comparison")
    table = pd.read_csv(BytesIO(data), dtype={"sample_id": "string"}, float_precision="round_trip")
    if (table["sample_id"].isna().any() or table["sample_id"].duplicated().any()
            or len(table) != export["rows"] or not table["scope"].eq("time-calibration" if calibration else "time").all()):
        raise ValueError("Wrong calibration or validation probability rows")
    return report, table.set_index("sample_id")


def panel(source, source_rows, ids, table, report, all_groups, classifier, *, head="ovr"):
    if len(table) != len(ids) or set(table.index) != set(ids):
        raise ValueError("The probabilities do not exactly cover the locked sample IDs")
    selected = set(source_rows + 1)
    outcomes = pd.read_csv(source, usecols=[ID_COLUMN, *LABEL_COLUMNS], dtype={ID_COLUMN: "string"},
                           skiprows=lambda index: index != 0 and index not in selected)
    if outcomes[ID_COLUMN].tolist() != ids.tolist():
        raise ValueError("The source labels are not in the frozen sample order")
    labels = labels_from_one_hot(outcomes)
    table = table.loc[ids]
    branches = [table[[f"{name}_p_{label}" for label in ("A", "B", "tie")]].to_numpy() for name in ("tree", head)]
    for probabilities in branches:
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
            raise ValueError("Invalid three-class branch probabilities")
    tree, sparse = branches
    key = CONTROL if head == "ovr" else "blend_sparse_softmax_streamed"
    fixed = float(per_sample_log_loss(labels, mix(tree, sparse, SPARSE_BLEND_WEIGHT)).mean())
    if abs(fixed - report["comparison"]["variants"][key]["log_loss"]) > 1e-10:
        raise ValueError("The fixed replay differs from the signed report")
    lengths, tasks, _, fallback = assign_groups(source, source_rows, ids, classifier)
    task_index = {name: index for index, name in enumerate(classifier.TASK_GROUPS)}
    categories = np.array([task_index[task] for task in tasks])
    return tree, sparse, labels, all_groups[source_rows], categories, lengths, fallback


def read_temporal_panels(args, classifier, *, head="ovr"):
    calibration, calibration_table = read_export(args.calibration_archive, args.calibration_receipt, calibration=True)
    outer, outer_table = read_export(args.time_archive, args.time_receipt, calibration=False)
    audit = calibration["comparison"]["training_side_audit"]
    if (calibration["extension_sha256"] != outer["extension_sha256"]
            or calibration["increment_sha256"] != outer["increment_sha256"]
            or calibration["increment_selected_rows"] != outer["increment_selected_rows"]
            or file_sha256(args.extension) != outer["extension_sha256"]
            or (audit["source"], audit["prompt_group_overlap"], audit["fraction"], audit["salt"])
            != ("early Arena140k", 0, CALIBRATION_FRACTION, CALIBRATION_SALT)):
        raise ValueError("The temporal calibration and confirmation lineage does not match")
    with ZipFile(args.time_bundle) as bundle:
        assignments = np.load(BytesIO(bundle.read("runtime/time-assignments.npy")), allow_pickle=False)
        split = json.loads(bundle.read("runtime/configs/ml_v1.json"))
    source = pd.read_csv(args.extension, usecols=[ID_COLUMN, "prompt"], dtype={ID_COLUMN: "string"})
    if (assignments.dtype != np.int8 or assignments.shape != (len(source),)
            or tuple(np.count_nonzero(assignments == x) for x in (1, 2)) != (87_621, 19_431)):
        raise ValueError("The submitted time assignment is not the frozen panel")
    all_groups = prompt_groups(source["prompt"])
    early = np.flatnonzero(assignments == 1)
    late = np.flatnonzero(assignments == 2)
    selected = early[make_hash_group_holdout(all_groups[early], fraction=CALIBRATION_FRACTION, salt=CALIBRATION_SALT)]
    selected_groups = set(all_groups[selected])
    if selected_groups & set(all_groups[late]) or len(selected_groups) != audit["calibration_groups"]:
        raise ValueError("Calibration and outer confirmation Prompt groups were not isolated")
    calibration_panel = panel(
        args.extension, selected, source[ID_COLUMN].iloc[selected], calibration_table, calibration, all_groups, classifier,
        head=head,
    )
    outer_panel = panel(
        args.extension, late, source[ID_COLUMN].iloc[late], outer_table, outer, all_groups, classifier,
        head=head,
    )
    return calibration_panel, outer_panel, calibration["job_id"], outer["job_id"], split["seed"]


def add_temporal_args(parser):
    for name in ("calibration-archive", "calibration-receipt", "time-archive", "time-receipt", "time-bundle",
                 "extension", "classifier"):
        parser.add_argument(f"--{name}", type=Path, required=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_temporal_args(parser)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    classifier = load_classifier(args.classifier)
    names = classifier.TASK_GROUPS
    calibration, outer, calibration_id, outer_id, seed = read_temporal_panels(args, classifier)
    tree, ovr, labels, groups, categories, _, cal_fallback = calibration
    calibration_rows, calibration_groups = len(labels), len(set(groups))
    global_weight, weights, group_counts = fit_group_weights(tree, ovr, labels, groups, categories, len(names))
    tree, ovr, labels, groups, categories, lengths, outer_fallback = outer
    losses = {name: per_sample_log_loss(labels, mix(tree, ovr, weight)) for name, weight in (
        ("fixed", SPARSE_BLEND_WEIGHT), ("global", global_weight), ("task", np.asarray(weights)[categories]),
    )}
    comparisons = {}
    for candidate, reference in (("global", "fixed"), ("task", "fixed"), ("task", "global")):
        lo, hi, mean = bootstrap_group_mean_ci(losses[candidate] - losses[reference], groups, seed=seed)
        comparisons[f"{candidate}_minus_{reference}"] = {"delta": mean, "ci95": [lo, hi]}
    subsets = {**{name: categories == i for i, name in enumerate(names)},
               **{name: lengths == name for name in classifier.LENGTH_GROUPS},
               "a_win": labels == 0, "b_win": labels == 1, "tie": labels == 2}
    result = {"scope": "independent time confirmation of OvR task routing", "classifier_sha256": CLASSIFIER_SHA256,
              "grouping_version": classifier.GROUPING_VERSION, "calibration_job_id": calibration_id,
              "outer_job_id": outer_id, "calibration_rows": calibration_rows, "calibration_groups": calibration_groups,
              "validation_rows": len(labels), "validation_prompt_groups": len(set(groups)),
              "calibration_validation_prompt_group_overlap": 0, "global_weight": global_weight,
              "shrinkage_prompt_groups": SHRINKAGE_PROMPT_GROUPS,
              "task_weights": dict(zip(names, weights, strict=True)),
              "calibration_task_prompt_groups": dict(zip(names, group_counts, strict=True)),
              "fallback_fields": {"calibration": cal_fallback, "outer": outer_fallback},
              "log_loss": {name: float(value.mean()) for name, value in losses.items()}, "comparisons": comparisons,
              "subsets": summarize_subsets(subsets, losses, groups)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("calibration_rows", "global_weight", "task_weights", "log_loss",
                                                  "comparisons")}, indent=2))


if __name__ == "__main__":
    main()
