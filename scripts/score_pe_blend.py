"""Recompute fixed prompt-judge blends from aligned development predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from arena.metrics import multiclass_accuracy, per_sample_log_loss  # noqa: E402


def score(rows: pd.DataFrame, *, draws: int = 10_000) -> dict:
    """Score one already-joined row per prompt group. Labels use A=0, B=1, tie=2."""
    if rows.empty or rows["id"].isna().any() or rows["id"].duplicated().any():
        raise ValueError("Expected nonempty, unique row IDs.")
    bands = rows["band"].to_numpy()
    allowed = ("short", "medium", "long", "tail")
    if not set(bands) <= set(allowed):
        raise ValueError("Unknown length band.")
    labels = rows["label"].to_numpy()
    if not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Expected labels A=0, B=1, tie=2.")
    labels = labels.astype(int)
    predictions = {
        name: rows[[f"{name}_{outcome}" for outcome in ("a", "b", "tie")]].to_numpy(float)
        for name in ("ml", "pe", "ft")
    }
    for p in predictions.values():
        per_sample_log_loss(labels, p)
    predictions["pe"] = 0.97 * predictions["pe"] + 0.01
    predictions["ml50_pe50"] = 0.50 * predictions["ml"] + 0.50 * predictions["pe"]
    predictions["ft75_pe25"] = 0.75 * predictions["ft"] + 0.25 * predictions["pe"]

    result = {}
    for band in ("overall", *allowed):
        mask = np.ones(len(rows), dtype=bool) if band == "overall" else bands == band
        n = int(mask.sum())
        if not n:
            continue
        y = labels[mask]
        loss = {name: per_sample_log_loss(y, p[mask]) for name, p in predictions.items()}
        local_bands = bands[mask]
        rng = np.random.default_rng(20261119)
        samples = []
        for length in np.unique(local_bands):
            indices = np.flatnonzero(local_bands == length)
            samples.append(rng.choice(indices, size=(draws, len(indices)), replace=True))
        paired = {}
        for candidate, baseline in (("pe", "ml"), ("ml50_pe50", "ml"), ("ft75_pe25", "ft")):
            delta = loss[candidate] - loss[baseline]
            boot = sum(delta[indices].sum(axis=1) for indices in samples) / n
            paired[f"{candidate} minus {baseline}"] = {
                "delta": float(delta.mean()),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            }
        result[band] = {
            "n": n,
            "scores": {
                name: {"log_loss": float(loss[name].mean()), "accuracy": multiclass_accuracy(y, p[mask])}
                for name, p in predictions.items()
            },
            "paired": paired,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired_csv", type=Path, help="Local labeled CSV in the format documented in reports/prompt_engineering.md")
    args = parser.parse_args()
    rows = pd.read_csv(args.paired_csv, dtype={"id": str})
    print(json.dumps(score(rows), indent=2))


if __name__ == "__main__":
    main()
