"""Audit the streamed candidate across all three development folds and the time split."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from scripts.score_e1_length_weights import ROOT, SPARSE_BLEND_WEIGHT, file_sha256, mix, read_f0_export
from scripts.score_e1_task_time_confirmation import read_export
from scripts.score_e1_task_weights import CLASSIFIER_SHA256, assign_groups, load_classifier
from arena.data import ID_COLUMN, LABEL_COLUMNS, labels_from_one_hot, prompt_groups
from arena.development import make_development_split
from arena.metrics import bootstrap_group_mean_ci, per_sample_log_loss
from lan_runner.lan_ml_api import DATA_SHA256
from lan_runner.run_e1_compute2 import FROZEN_WORD_BLEND_SPLIT_SHA256


def signed_replay(directory, scope):
    stem = "streamed-softmax-stability-f1" if scope == "f1" else "streamed-softmax-replay-f2"
    receipt = json.loads((directory / f"{stem}-result-receipt.json").read_bytes())
    result = directory / f"target-{stem}.zip"
    if receipt["status"] != "succeeded" or file_sha256(result) != receipt["result_sha256"]:
        raise ValueError(f"Invalid signed replay for {scope}")
    with ZipFile(result) as archive:
        report = json.loads(archive.read("artifacts/report.json"))
        csv = archive.read(f"artifacts/streamed-softmax-{scope}-probabilities.csv")
    if (report["status"] != "complete" or report["scope"] != scope or report["job_id"] != receipt["id"]
            or report["split_sha256"] != FROZEN_WORD_BLEND_SPLIT_SHA256
            or report["streamed_blend_sha256"] != sha256(csv).hexdigest()):
        raise ValueError(f"The replay manifest for {scope} does not match")
    return report, probability_table(csv, scope)


def probability_table(csv, scope):
    table = pd.read_csv(BytesIO(csv), dtype={"sample_id": "string"}, float_precision="round_trip")
    columns = ["sample_id", "fold", "p_A", "p_B", "p_tie"]
    if list(table) != columns or not table["fold"].eq(scope.upper()).all():
        raise ValueError(f"Wrong probability schema for {scope}")
    if table["sample_id"].isna().any() or table["sample_id"].duplicated().any():
        raise ValueError(f"Invalid sample IDs for {scope}")
    return table.drop(columns="fold").set_index("sample_id")


def aligned(table, ids):
    if len(table) != len(ids) or set(table.index) != set(ids):
        raise ValueError("Probability coverage differs from the expected sample IDs")
    probabilities = table.loc[ids].to_numpy()
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid probability triples")
    return probabilities


def score(control, candidate, groups, labels, lengths, length_names, *, seed):
    difference = candidate - control
    lower, upper, mean = bootstrap_group_mean_ci(difference, groups, seed=seed)
    masks = {"a_win": labels == 0, "b_win": labels == 1, "tie": labels == 2}
    masks.update({name: lengths == name for name in length_names})
    subsets = {name: {"rows": int(mask.sum()), "delta": float(difference[mask].mean()) if mask.any() else None}
               for name, mask in masks.items()}
    return {"rows": len(labels), "prompt_groups": len(set(groups)), "control": float(control.mean()),
            "candidate": float(candidate.mean()), "delta": mean, "ci95": [lower, upper], "subsets": subsets}


def optimizer_verified(training, settings):
    return (training["settings"] == settings and training["gradient_max_abs"] <= settings["original_gradient_tol"]
            and training["objective_window_span"] is not None
            and training["objective_window_span"] <= settings["objective_stability_tol"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("artifacts", "official-cache", "train", "time-archive", "time-receipt", "time-bundle",
                 "extension", "classifier", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    classifier = load_classifier(args.classifier)
    config_path = ROOT / "configs/ml_v1.json"
    protocol_bytes = config_path.read_bytes()
    if (sha256(protocol_bytes.replace(b"\r\n", b"\n")).hexdigest() != FROZEN_WORD_BLEND_SPLIT_SHA256
            or file_sha256(args.train) != DATA_SHA256):
        raise ValueError("Wrong source or split protocol")
    protocol = json.loads(protocol_bytes)
    seed = protocol["seed"]
    freeze = ROOT / "configs/ml_v1_e1_char_word_streamed_softmax.json"
    settings = json.loads(freeze.read_bytes())["sparse_softmax_streamed"]
    candidate_sha = file_sha256(freeze)
    official = pd.read_csv(args.train, usecols=[ID_COLUMN, "prompt", *LABEL_COLUMNS], dtype={ID_COLUMN: "string"})
    split = make_development_split(official, **{key: protocol[key] for key in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    source_rows = np.flatnonzero(~split.holdout)
    ids = official[ID_COLUMN].iloc[source_rows]
    lengths, _, _, _ = assign_groups(args.train, source_rows, ids, classifier)
    groups, labels = split.groups[source_rows], split.labels
    control_loss, candidate_loss = np.empty(len(ids)), np.empty(len(ids))
    rows = {}
    for fold in range(3):
        scope = f"f{fold}"
        mask = split.folds == fold
        fold_ids = ids.iloc[np.flatnonzero(mask)]
        exported = (args.official_cache / f"{scope}-58830231-probabilities.csv").read_bytes()
        metadata = json.loads((args.official_cache / f"{scope}-58830231-metadata.json").read_bytes())
        if (metadata["kaggle_submission"] != 58830231 or metadata["split_sha256"] != FROZEN_WORD_BLEND_SPLIT_SHA256
                or metadata["probability_sha256"] != sha256(exported).hexdigest()):
            raise ValueError("The formal OOF cache differs from its frozen control")
        control = aligned(probability_table(exported, scope), fold_ids)
        if fold == 0:
            data, branches, _, _, _, _, report, _ = read_f0_export(
                args.artifacts / "target-streamed-softmax-branches-f0.zip",
                args.artifacts / "streamed-softmax-branches-f0-result-receipt.json", args.train, config_path,
            )
            if (not data.index.equals(pd.Index(fold_ids))
                    or not np.allclose(control, mix(branches["tree"], branches["ovr"], SPARSE_BLEND_WEIGHT), rtol=0, atol=1e-12)):
                raise ValueError("F0 control probabilities differ between audited archives")
            candidate = mix(branches["tree"], branches["streamed"], SPARSE_BLEND_WEIGHT)
            variant = report["comparison"]["variants"]
            expected = variant["blend_sparse_softmax_streamed"]["log_loss"]
            training = variant["sparse_softmax_streamed"]["training"]
        else:
            report, table = signed_replay(args.artifacts, scope)
            if report["frozen_blend_sha256"] != metadata["probability_sha256"]:
                raise ValueError("The replay used a different frozen blend")
            candidate = aligned(table, fold_ids)
            expected, training = report["streamed_log_loss"], report["training"]
        if fold != 1 and report.get("candidate_freeze_sha256") != candidate_sha:
            raise ValueError("The result uses a different candidate freeze")
        control_loss[mask] = per_sample_log_loss(labels[mask], control)
        candidate_loss[mask] = per_sample_log_loss(labels[mask], candidate)
        result = score(control_loss[mask], candidate_loss[mask], groups[mask], labels[mask], lengths[mask],
                       classifier.LENGTH_GROUPS, seed=seed + fold)
        if abs(result["control"] - metadata["log_loss"]) > 1e-10 or abs(result["candidate"] - expected) > 1e-10:
            raise ValueError(f"Local {scope} scores differ from the signed report")
        rows[scope] = {**result, "job_id": report["job_id"], "iterations": training["iterations"],
                       "meets_optimizer_stop": optimizer_verified(training, settings)}

    time_report, temporal = read_export(args.time_archive, args.time_receipt, calibration=False)
    if file_sha256(args.extension) != time_report["extension_sha256"]:
        raise ValueError("The time extension differs from the signed source")
    with ZipFile(args.time_bundle) as bundle:
        assignment = np.load(BytesIO(bundle.read("runtime/time-assignments.npy")), allow_pickle=False)
    extension = pd.read_csv(args.extension, usecols=[ID_COLUMN, "prompt", *LABEL_COLUMNS], dtype={ID_COLUMN: "string"})
    if assignment.shape != (len(extension),) or assignment.dtype != np.int8:
        raise ValueError("Wrong frozen time assignment")
    late = np.flatnonzero(assignment == 2)
    panel = extension.iloc[late]
    time_ids = panel[ID_COLUMN]
    if len(time_ids) != 19_431:
        raise ValueError("The frozen time panel has a different number of rows")
    time_labels, time_groups = labels_from_one_hot(panel), prompt_groups(panel["prompt"])
    time_lengths, _, _, _ = assign_groups(args.extension, late, time_ids, classifier)
    tree, ovr, sparse = (aligned(temporal[[f"{head}_p_{label}" for label in ("A", "B", "tie")]], time_ids)
                         for head in ("tree", "ovr", "streamed"))
    time_control = per_sample_log_loss(time_labels, mix(tree, ovr, SPARSE_BLEND_WEIGHT))
    time_candidate = per_sample_log_loss(time_labels, mix(tree, sparse, SPARSE_BLEND_WEIGHT))
    variant = time_report["comparison"]["variants"]
    training = variant["sparse_softmax_streamed"]["training"]
    if (time_report["candidate_freeze_sha256"] != candidate_sha
            or abs(time_control.mean() - variant["blend_sparse_character_and_words"]["log_loss"]) > 1e-10
            or abs(time_candidate.mean() - variant["blend_sparse_softmax_streamed"]["log_loss"]) > 1e-10):
        raise ValueError("The time replay differs from the signed result")
    time = {**score(time_control, time_candidate, time_groups, time_labels, time_lengths, classifier.LENGTH_GROUPS,
                    seed=seed), "job_id": time_report["job_id"], "iterations": training["iterations"],
            "meets_optimizer_stop": optimizer_verified(training, settings)}
    development = score(control_loss, candidate_loss, groups, labels, lengths, classifier.LENGTH_GROUPS, seed=seed)
    result = {"scored_control": 58830231, "candidate_freeze_sha256": candidate_sha,
              "grouping_version": classifier.GROUPING_VERSION, "classifier_sha256": CLASSIFIER_SHA256,
              "folds": rows, "development": development, "time_2025": time}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"development": development, "time_2025": time}, indent=2))


if __name__ == "__main__":
    main()
