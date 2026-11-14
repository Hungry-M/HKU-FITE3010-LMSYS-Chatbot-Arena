"""Measure Arena 140k training changes on locked Kaggle development folds."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path, help="Original Kaggle train.csv")
    parser.add_argument("--extension-csv", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fold", type=int, action="append", help="Repeat to compare multiple folds; default F0")
    parser.add_argument("--native-csv", type=Path)
    parser.add_argument("--native-audit", type=Path)
    parser.add_argument("--feature-workers", type=int, default=1)
    parser.add_argument("--model-threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.feature_workers, args.model_threads) < 1 or args.output.exists():
        parser.error("worker counts must be positive and --output must be new")
    if (args.native_csv is None) != (args.native_audit is None):
        parser.error("supply both --native-csv and --native-audit to compare native repeats")

    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import numpy as np
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot, prompt_groups
    from arena.development import make_development_split
    from arena.metrics import bootstrap_group_mean_ci, per_sample_log_loss
    from arena.parallel_text_features import extract_pair_features
    from scripts.prepare_arena_releases import KAGGLE_TRAIN_SHA256, MIRROR_REVISION, sha256
    from scripts.run_ml_development import fit_and_score
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    audit = json.loads(args.audit.read_bytes())
    extension_audit = audit["prepared_140k"]
    if (audit["mirror_revision"] != MIRROR_REVISION
            or sha256(args.train_csv) != KAGGLE_TRAIN_SHA256
            or sha256(args.extension_csv) != extension_audit["sha256"]):
        raise ValueError("the inputs do not match the audited snapshots")
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    original = pd.read_csv(args.train_csv, usecols=columns)
    extension = pd.read_csv(args.extension_csv, usecols=columns)
    if len(extension) != extension_audit["rows"] or set(prompt_groups(extension["prompt"])) & set(prompt_groups(original["prompt"])):
        raise ValueError("unexpected extension row count or shared Kaggle prompt group")

    protocol = json.loads((ROOT / "configs" / "ml_v1.json").read_bytes())
    folds = args.fold or [protocol["screening_fold"]]
    if len(folds) != len(set(folds)) or any(fold not in range(protocol["development_folds"]) for fold in folds):
        parser.error("each requested development fold must be valid and unique")
    split = make_development_split(original, **{name: protocol[name] for name in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    dev = original.loc[~split.holdout]
    development_groups = split.groups[~split.holdout]
    native_x = native_y = native_groups = native_kinds = None
    if args.native_csv:
        native_audit = json.loads(args.native_audit.read_bytes())
        if (native_audit["mirror_revision"] != MIRROR_REVISION
                or native_audit["kaggle_train_sha256"] != KAGGLE_TRAIN_SHA256
                or native_audit["strict_extension_sha256"] != extension_audit["sha256"]
                or sha256(args.native_csv) != native_audit["sha256"]):
            raise ValueError("the native comparison does not match the audited snapshots")
        native = pd.read_csv(args.native_csv, usecols=("id", "kind", *columns))
        native_groups = prompt_groups(native["prompt"])
        native_kinds = native["kind"].to_numpy()
        if (len(native) != native_audit["rows"] or not native["id"].is_unique
                or set(native_groups) & set(split.groups[split.holdout])):
            raise ValueError("the native comparison includes invalid rows or Kaggle holdout groups")
        native_y = labels_from_one_hot(native)
        native_x = extract_pair_features(native, workers=args.feature_workers)
        del native
    del original
    base = extract_pair_features(dev, workers=args.feature_workers)
    del dev
    extra_y = labels_from_one_hot(extension)
    extra_x = extract_pair_features(extension, workers=args.feature_workers)
    del extension
    if not base.columns.equals(extra_x.columns) or (native_x is not None and not base.columns.equals(native_x.columns)):
        raise ValueError("augmentation feature columns differ from E1")

    def improvement(before, after, groups):
        low, high, mean = bootstrap_group_mean_ci(before - after, groups, seed=protocol["seed"])
        return {"log_loss_improvement": mean, "prompt_group_bootstrap_95_ci": [low, high]}

    results = []
    expansion_deltas = []
    native_deltas = []
    all_validation_groups = []
    for fold in folds:
        validate = split.folds == fold
        fit_y, val_y = split.labels[~validate], split.labels[validate]
        val_groups = development_groups[validate]
        fit_x, val_x = base.iloc[~validate], base.iloc[validate]
        if fold == 0 and (len(fit_y), len(val_y)) != (30_483, 15_439):
            raise ValueError("unexpected Kaggle F0 split")

        def score(features, labels):
            model = build_lgbm_classifier(trees=500, seed=protocol["seed"]).set_params(n_jobs=args.model_threads)
            metrics, probabilities = fit_and_score(
                model, features, labels, val_x, val_y, return_probabilities=True,
            )
            return metrics, per_sample_log_loss(val_y, probabilities)

        baseline, base_loss = score(fit_x, fit_y)
        if fold == 0 and abs(baseline["log_loss"] - 1.035162095949214) > 1e-5:
            raise ValueError("original E1 F0 did not reproduce")
        expanded_x = pd.concat([fit_x, extra_x], ignore_index=True)
        expanded_y = np.concatenate([fit_y, extra_y])
        augmented, augmented_loss = score(expanded_x, expanded_y)
        expansion_deltas.append(base_loss - augmented_loss)
        all_validation_groups.append(val_groups)
        result = {
            "fold": fold, "kaggle_fit_rows": len(fit_y), "validation_rows": len(val_y),
            "baseline": baseline, "augmented": augmented,
            **improvement(base_loss, augmented_loss, val_groups),
            "accuracy_change": augmented["accuracy"] - baseline["accuracy"],
        }
        if native_x is not None:
            usable = ~np.isin(native_groups, np.unique(val_groups))
            selected_kinds, counts = np.unique(native_kinds[usable], return_counts=True)
            preserved, preserved_loss = score(
                pd.concat([expanded_x, native_x.iloc[usable]], ignore_index=True),
                np.concatenate([expanded_y, native_y[usable]]),
            )
            result["preserved_native"] = {
                **preserved, "added_rows": int(usable.sum()),
                "added_by_kind": dict(zip(selected_kinds, map(int, counts), strict=True)),
            }
            result["native_effect"] = {
                **improvement(augmented_loss, preserved_loss, val_groups),
                "accuracy_change": preserved["accuracy"] - augmented["accuracy"],
            }
            native_deltas.append(augmented_loss - preserved_loss)
        print(f"F{fold}: expansion {result['log_loss_improvement']:+.6f}", flush=True)
        results.append(result)
    result = {
        "protocol": protocol["protocol"], "extension_rows": len(extra_y),
        "extension_sha256": extension_audit["sha256"],
        **(results[0] if len(results) == 1 else {"folds": results}),
    }
    if args.native_audit:
        result["native_sha256"] = native_audit["sha256"]
    if len(results) > 1:
        weights = [fold["validation_rows"] for fold in results]
        groups = np.concatenate(all_validation_groups)
        summary = {"validation_rows": sum(weights)}
        for variant in ("baseline", "augmented", "preserved_native"):
            if variant in results[0]:
                summary[variant] = {
                    metric: float(np.average([fold[variant][metric] for fold in results], weights=weights))
                    for metric in ("log_loss", "accuracy")
                }
        for name, deltas in (("expansion", expansion_deltas), ("native_effect", native_deltas)):
            if deltas:
                low, high, mean = bootstrap_group_mean_ci(np.concatenate(deltas), groups, seed=protocol["seed"])
                summary[name] = {"log_loss_improvement": mean, "prompt_group_bootstrap_95_ci": [low, high]}
        result["row_weighted"] = summary
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
