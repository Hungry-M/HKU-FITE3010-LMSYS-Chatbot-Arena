"""Screen length-dependent weights on an audited F0 branch export."""

from __future__ import annotations

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.development import make_development_split
from arena.metrics import bootstrap_group_mean_ci, per_sample_log_loss
from arena.splits import make_group_folds
from scripts.compare_e1_sparse_character import SPARSE_BLEND_WEIGHT
from scripts.prepare_arena_releases import sha256 as file_sha256

SHRINKAGE_PROMPT_GROUPS = 128
BUCKET_NAMES = ("short", "medium", "long")
CALIBRATION_FOLDS = 5


def mix(tree, sparse, coefficients):
    weights = np.asarray(coefficients)[..., None]
    return (1 - weights) * tree + weights * sparse


def best_weight(tree, sparse, labels):
    def loss(weight):
        return float(per_sample_log_loss(labels, mix(tree, sparse, weight)).mean())

    fitted = minimize_scalar(loss, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-9})
    if not fitted.success:
        raise RuntimeError("The single fusion weight fit did not converge")
    return float(min((0.0, fitted.x, 1.0), key=loss))


def fit_group_weights(tree, sparse, labels, groups, buckets, group_count):
    shared = best_weight(tree, sparse, labels)
    weights, counts = [], []
    for index in range(group_count):
        selected = buckets == index
        unique_groups = len(set(groups[selected]))
        counts.append(unique_groups)
        if unique_groups == 0:
            weights.append(shared)
            continue
        fitted = best_weight(tree[selected], sparse[selected], labels[selected])
        fraction = unique_groups / (unique_groups + SHRINKAGE_PROMPT_GROUPS)
        weights.append(shared + fraction * (fitted - shared))
    return shared, weights, counts


def screen_group_weights(tree, sparse, labels, groups, buckets, names, *, seed, policy):
    folds = make_group_folds(groups, labels, n_splits=CALIBRATION_FOLDS, seed=seed)
    shared, conditional = np.empty_like(tree), np.empty_like(tree)
    fit_audits = []
    for fold in range(CALIBRATION_FOLDS):
        score = folds == fold
        fit = ~score
        if set(groups[score]) & set(groups[fit]):
            raise ValueError("A Prompt group overlaps weight fitting and scoring")
        weight, weights, counts = fit_group_weights(tree[fit], sparse[fit], labels[fit], groups[fit], buckets[fit],
                                                   len(names))
        shared[score] = mix(tree[score], sparse[score], weight)
        conditional[score] = mix(tree[score], sparse[score], np.asarray(weights)[buckets[score]])
        fit_audits.append({"fold": fold, "evaluated_rows": int(score.sum()), "global_weight": weight,
                           "bucket_weights": dict(zip(names, weights, strict=True)),
                           "calibration_prompt_groups": dict(zip(names, counts, strict=True))})
    losses = {name: per_sample_log_loss(labels, probabilities) for name, probabilities in (
        ("fixed", mix(tree, sparse, SPARSE_BLEND_WEIGHT)), ("global", shared), (policy, conditional),
    )}
    comparisons = {}
    for candidate, reference in (("global", "fixed"), (policy, "fixed"), (policy, "global")):
        difference = losses[candidate] - losses[reference]
        lower, upper, mean = bootstrap_group_mean_ci(difference, groups, seed=seed)
        comparisons[f"{candidate}_minus_{reference}"] = {"delta": mean, "ci95": [lower, upper]}
    return losses, comparisons, fit_audits


def summarize_subsets(subsets, losses, groups):
    return {name: {"rows": int(mask.sum()), "prompt_groups": len(set(groups[mask])),
                   "log_loss": {key: float(value[mask].mean()) if mask.any() else None
                                for key, value in losses.items()}} for name, mask in subsets.items()}


def screen_weights(tree, sparse, labels, groups, lengths, length_edges, *, seed, long_threshold):
    if len(length_edges) != 2 or length_edges[0] > length_edges[1]:
        raise ValueError("Expected two ordered, frozen length boundaries")
    buckets = np.searchsorted(length_edges, lengths, side="left")
    losses, comparisons, fit_audits = screen_group_weights(
        tree, sparse, labels, groups, buckets, BUCKET_NAMES, seed=seed, policy="length",
    )
    subsets = {name: buckets == index for index, name in enumerate(BUCKET_NAMES)}
    subsets.update(a_win=labels == 0, b_win=labels == 1, tie=labels == 2, historical_long=lengths >= long_threshold)
    return {"scope": "F0 gate cross-fit screening", "validation_rows": len(labels),
            "prompt_groups": len(set(groups)), "fixed_sparse_weight": SPARSE_BLEND_WEIGHT,
            "length_edges": list(length_edges), "shrinkage_prompt_groups": SHRINKAGE_PROMPT_GROUPS,
            "log_loss": {name: float(value.mean()) for name, value in losses.items()},
            "comparisons": comparisons, "subsets": summarize_subsets(subsets, losses, groups), "fit_audits": fit_audits}


def read_f0_export(archive_path, receipt_path, train_path, protocol_path):
    receipt = json.loads(receipt_path.read_bytes())
    if receipt["status"] != "succeeded" or file_sha256(archive_path) != receipt["result_sha256"]:
        raise ValueError("The collected archive differs from its verified receipt")
    with ZipFile(archive_path) as archive:
        report = json.loads(archive.read("artifacts/report.json"))
        variant = report["comparison"]["variants"]["blend_sparse_softmax_streamed"]
        export = variant["branch_export"]
        probabilities_bytes = archive.read("artifacts/" + export["file"])
    if (report["scope"] != "f0" or report["status"] != "complete" or report["job_id"] != receipt["id"]
            or sha256(probabilities_bytes).hexdigest() != export["sha256"]):
        raise ValueError("The artifact is not the audited F0 branch export")
    from lan_runner.lan_ml_api import DATA_SHA256
    from lan_runner.run_e1_compute2 import FROZEN_WORD_BLEND_SPLIT_SHA256

    protocol_bytes = protocol_path.read_bytes()
    if (sha256(protocol_bytes.replace(b"\r\n", b"\n")).hexdigest() != FROZEN_WORD_BLEND_SPLIT_SHA256
            or file_sha256(train_path) != DATA_SHA256):
        raise ValueError("The training source or split does not match the frozen F0")
    protocol = json.loads(protocol_bytes)
    official = pd.read_csv(train_path, usecols=[ID_COLUMN, "prompt", *LABEL_COLUMNS], dtype={ID_COLUMN: "string"})
    split = make_development_split(official, **{key: protocol[key] for key in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    f0 = split.folds == 0
    source_rows = np.flatnonzero(~split.holdout)[f0]
    ids = official[ID_COLUMN].iloc[source_rows]
    data = pd.read_csv(io.BytesIO(probabilities_bytes), dtype={"sample_id": "string"}, float_precision="round_trip")
    if (len(data) != len(ids) or data["sample_id"].duplicated().any() or not data["scope"].eq("f0").all()
            or set(data["sample_id"]) != set(ids)):
        raise ValueError("The streamed export does not cover the locked F0 rows exactly")
    data = data.set_index("sample_id").loc[ids]
    branches = {name: data[[f"{name}_p_{label}" for label in ("A", "B", "tie")]].to_numpy()
                for name in ("tree", "ovr", "streamed")}
    for probabilities in branches.values():
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12)):
            raise ValueError("Invalid per-branch probabilities")
    labels, groups = split.labels[f0], split.groups[~split.holdout][f0]
    for name, key in (("ovr", "blend_sparse_character_and_words"), ("streamed", "blend_sparse_softmax_streamed")):
        fixed = per_sample_log_loss(labels, mix(branches["tree"], branches[name], SPARSE_BLEND_WEIGHT)).mean()
        if abs(fixed - report["comparison"]["variants"][key]["log_loss"]) > 1e-10:
            raise ValueError(f"The fixed replay failed to match the audited {name} ensemble")
    return data, branches, labels, groups, source_rows, protocol["seed"], report, export


def load_f0_export(archive_path, receipt_path, train_path, protocol_path):
    data, branches, labels, groups, _, seed, report, export = read_f0_export(
        archive_path, receipt_path, train_path, protocol_path,
    )
    return screen_weights(branches["tree"], branches["streamed"], labels, groups, data["answer_chars"].to_numpy(),
                          export["length_edges"], seed=seed, long_threshold=report["comparison"]["long_answer_threshold"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "receipt", "train", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = load_f0_export(args.archive, args.receipt, args.train, ROOT / "configs/ml_v1.json")
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"log_loss": report["log_loss"], "comparisons": report["comparisons"],
                      "length_edges": report["length_edges"]}, indent=2))


if __name__ == "__main__":
    main()
