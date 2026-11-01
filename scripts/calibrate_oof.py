"""Cross-fit temperature calibration and prior blending on saved OOF predictions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from arena.calibration import cross_fit_calibration  # noqa: E402
from arena.metrics import (  # noqa: E402
    multiclass_accuracy,
    multiclass_log_loss,
    per_sample_log_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/fold_manifest.csv"),
    )
    parser.add_argument(
        "--oof",
        type=Path,
        default=Path("data/processed/oof_tfidf.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/oof_tfidf_calibrated.csv"),
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("reports/tfidf_calibrated_metrics.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = pd.read_csv(args.manifest)
    oof_frame = pd.read_csv(args.oof)
    if manifest["id"].astype(str).tolist() != oof_frame["id"].astype(str).tolist():
        raise ValueError("OOF predictions and fold manifest IDs do not match")

    labels = manifest["label"].to_numpy(dtype=int)
    folds = manifest["fold"].to_numpy(dtype=int)
    probabilities = oof_frame[
        ["winner_model_a", "winner_model_b", "winner_tie"]
    ].to_numpy(dtype=float)

    calibrated, parameters = cross_fit_calibration(
        probabilities,
        labels,
        folds,
    )
    prior = np.bincount(labels, minlength=3) / len(labels)
    prior_probabilities = np.tile(prior, (len(labels), 1))

    output = pd.DataFrame(
        calibrated,
        columns=["winner_model_a", "winner_model_b", "winner_tie"],
    )
    output.insert(0, "id", oof_frame["id"].to_numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)

    raw_loss = per_sample_log_loss(labels, probabilities)
    calibrated_loss = per_sample_log_loss(labels, calibrated)
    prior_loss = per_sample_log_loss(labels, prior_probabilities)
    result = {
        "kind": "cross_fitted_temperature_and_prior_blend",
        "rows": int(len(labels)),
        "prior_probabilities": prior.tolist(),
        "parameters": parameters,
        "models": {
            "prior": {
                "log_loss": multiclass_log_loss(labels, prior_probabilities),
                "accuracy": multiclass_accuracy(labels, prior_probabilities),
            },
            "raw": {
                "log_loss": multiclass_log_loss(labels, probabilities),
                "accuracy": multiclass_accuracy(labels, probabilities),
            },
            "calibrated": {
                "log_loss": multiclass_log_loss(labels, calibrated),
                "accuracy": multiclass_accuracy(labels, calibrated),
            },
        },
        "calibrated_minus_raw_row_loss": float(
            (calibrated_loss - raw_loss).mean()
        ),
        "calibrated_minus_prior_row_loss": float(
            (calibrated_loss - prior_loss).mean()
        ),
    }
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    args.metrics.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )

    for name in ("prior", "raw", "calibrated"):
        metrics = result["models"][name]
        print(
            f"{name:10s} log_loss={metrics['log_loss']:.6f} "
            f"accuracy={metrics['accuracy']:.4f}"
        )
    print(f"Wrote {args.output}")
    print(f"Wrote {args.metrics}")


if __name__ == "__main__":
    main()
