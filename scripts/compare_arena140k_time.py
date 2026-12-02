"""Compare E1 variants on an independent late block of the audited 140k release."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]


def load_vote_metadata(arena_dir: Path) -> dict:
    """Read timestamps and session IDs from the pinned 140k release."""
    import pyarrow.parquet as pq

    from scripts.prepare_arena_releases import SHARDS, verify_arena_shards

    verify_arena_shards(arena_dir, ("140k",))
    metadata = {}
    for name in SHARDS["140k"]:
        shard = arena_dir / "arena-human-preference-140k" / "data" / name
        for batch in pq.ParquetFile(shard).iter_batches(columns=["id", "timestamp", "evaluation_session_id"]):
            for row in batch.to_pylist():
                metadata[f"arena140k:{row['id']}"] = row["timestamp"], row["evaluation_session_id"]
    return metadata


def time_partition(strict, strict_groups, metadata, cutoff):
    """Preserve the archived comparison's cutoff and prompt/session purge."""
    import numpy as np
    import pandas as pd

    times, sessions = map(np.asarray, zip(*(metadata[item] for item in strict["id"])))
    late = times >= cutoff
    validation_groups, validation_sessions = strict_groups[late], sessions[late]
    overlap = pd.Index(strict_groups).isin(validation_groups) | pd.Index(sessions).isin(validation_sessions)
    return ~(late | overlap), late, validation_groups, validation_sessions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--arena-dir", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--cutoff-utc", required=True, type=datetime.fromisoformat)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--feature-workers", type=int, default=4)
    parser.add_argument("--model-threads", type=int, default=4)
    args = parser.parse_args()
    if args.output.exists() or args.cutoff_utc.tzinfo or min(args.feature_workers, args.model_threads) < 1:
        parser.error("use a new output, positive worker counts, and a UTC cutoff without a timezone suffix")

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

    strict_audit = json.loads((args.prepared / "audit.json").read_bytes())
    native_audit = json.loads((args.prepared / "native-additions-audit.json").read_bytes())
    strict_path = args.prepared / "train-extension.csv"
    native_path = args.prepared / "train-extension-native-additions.csv"
    strict_sha = strict_audit["prepared_140k"]["sha256"]
    if (strict_audit["mirror_revision"] != MIRROR_REVISION or native_audit["mirror_revision"] != MIRROR_REVISION
            or native_audit["kaggle_train_sha256"] != KAGGLE_TRAIN_SHA256 or sha256(args.train_csv) != KAGGLE_TRAIN_SHA256
            or native_audit["strict_extension_sha256"] != strict_sha or sha256(strict_path) != strict_sha
            or sha256(native_path) != native_audit["sha256"]):
        raise ValueError("inputs do not match the audited snapshots")
    metadata = load_vote_metadata(args.arena_dir)
    columns = (*PROMPT_COLUMNS, *LABEL_COLUMNS)
    protocol = json.loads((ROOT / "configs" / "ml_v1.json").read_bytes())
    original = pd.read_csv(args.train_csv, usecols=columns)
    split = make_development_split(original, **{name: protocol[name] for name in (
        "holdout_fraction", "split_salt", "development_folds", "seed",
    )})
    original = original.iloc[~split.holdout]

    strict = pd.read_csv(strict_path, usecols=("id", *columns))
    native = pd.read_csv(native_path, usecols=("id", "kind", *columns))
    strict_groups = prompt_groups(strict["prompt"])
    native_groups = prompt_groups(native["prompt"])
    early, late, validation_groups, validation_sessions = time_partition(strict, strict_groups, metadata, args.cutoff_utc)
    native_times, native_sessions = map(np.asarray, zip(*(metadata[item] for item in native["id"])))
    if pd.Index(split.groups).isin(validation_groups).any():
        raise ValueError("time validation overlaps a 55k prompt group")
    additions = ((native_times < args.cutoff_utc) & ~pd.Index(native_groups).isin(validation_groups)
                 & ~pd.Index(native_sessions).isin(validation_sessions))
    if not early.any() or not late.any() or not additions.any():
        raise ValueError("the cutoff must leave all three comparison partitions populated")
    earlier = strict.iloc[early]
    later = strict.iloc[late]
    native = native.iloc[additions]
    del strict
    base_y, earlier_y, later_y, native_y = (labels_from_one_hot(frame) for frame in (original, earlier, later, native))
    base_x, earlier_x, later_x, native_x = (
        extract_pair_features(frame, workers=args.feature_workers) for frame in (original, earlier, later, native)
    )
    if not all(base_x.columns.equals(frame.columns) for frame in (earlier_x, later_x, native_x)):
        raise ValueError("time comparison requires identical E1 feature columns")

    def fit(features, labels):
        model = build_lgbm_classifier(trees=500, seed=protocol["seed"]).set_params(n_jobs=args.model_threads)
        metrics, probabilities = fit_and_score(model, features, labels, later_x, later_y, return_probabilities=True)
        return metrics, per_sample_log_loss(later_y, probabilities)

    def difference(before, after):
        low, high, mean = bootstrap_group_mean_ci(before - after, validation_groups, seed=protocol["seed"])
        return {"log_loss_improvement": mean, "prompt_group_bootstrap_95_ci": [low, high]}

    baseline, baseline_loss = fit(base_x, base_y)
    expanded_x = pd.concat([base_x, earlier_x], ignore_index=True)
    expanded_y = np.concatenate([base_y, earlier_y])
    expanded, expanded_loss = fit(expanded_x, expanded_y)
    preserved, preserved_loss = fit(pd.concat([expanded_x, native_x], ignore_index=True), np.concatenate([expanded_y, native_y]))
    report = {
        "cutoff_utc": args.cutoff_utc.isoformat() + "Z",
        "validation_rows": len(later), "validation_prompt_groups": len(set(validation_groups)),
        "original_fit_rows": len(original), "earlier_140k_fit_rows": len(earlier), "native_fit_rows": len(native),
        "earlier_rows_removed_for_validation_overlap": int((~late & ~early).sum()),
        "extension_sha256": strict_sha, "native_sha256": native_audit["sha256"],
        "baseline": baseline, "augmented": expanded, "preserved_native": preserved,
        "expansion_effect": difference(baseline_loss, expanded_loss), "native_effect": difference(expanded_loss, preserved_loss),
    }
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
