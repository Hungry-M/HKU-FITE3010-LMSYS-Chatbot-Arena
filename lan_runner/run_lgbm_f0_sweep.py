"""Run the three predeclared LightGBM single-variable comparisons on the target."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lan_ml_api import DATA_SHA256, LOSS_TOLERANCE, REFERENCE_LOSS, RunnerError  # noqa: E402
from lan_ml_api import armed, host_info, preflight, sha256  # noqa: E402

VARIANTS = {
    "leaves_15": {"num_leaves": 15},
    "min_leaf_100": {"min_child_samples": 100},
    "l2_5": {"reg_lambda": 5.0},
}
CONFIRMATION_THRESHOLD = 0.005


def compare(build_model, score_model, *, seed: int) -> dict:
    """Keep the base estimator fixed and require its reference score before tuning."""
    anchor = score_model(build_model(trees=500, seed=seed))
    reference_difference = abs(anchor["log_loss"] - REFERENCE_LOSS)
    if not math.isfinite(reference_difference) or reference_difference > LOSS_TOLERANCE:
        raise RunnerError("e1_reference_not_reproduced")

    variants = {}
    for name, change in VARIANTS.items():
        model = build_model(trees=500, seed=seed)
        result = score_model(model.set_params(**change))
        delta = anchor["log_loss"] - result["log_loss"]
        variants[name] = {
            "change": change,
            **result,
            "log_loss_improvement": delta,
            "meets_confirmation_threshold": delta >= CONFIRMATION_THRESHOLD,
        }
        print(f"{name} complete", file=sys.stderr, flush=True)
    return {
        "anchor": anchor,
        "reference_log_loss": REFERENCE_LOSS,
        "absolute_reference_difference": reference_difference,
        "confirmation_threshold": CONFIRMATION_THRESHOLD,
        "variants": variants,
    }


def run_sweep(train_csv: Path) -> dict:
    runtime = ROOT / "runtime"
    sys.path[:0] = [str(runtime / "src"), str(runtime)]
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = "4"

    import numpy as np
    import pandas as pd

    from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
    from arena.development import make_development_split
    from arena.text_features import pair_features
    from scripts.run_ml_development import fit_and_score
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    protocol = json.loads((runtime / "configs" / "ml_v1.json").read_text(encoding="utf-8"))
    train = pd.read_csv(train_csv, usecols=(*PROMPT_COLUMNS, *LABEL_COLUMNS))
    split = make_development_split(train, **{
        key: protocol[key] for key in ("holdout_fraction", "split_salt", "development_folds", "seed")
    })
    fold = protocol["screening_fold"]
    development = train.iloc[~split.holdout]
    del train
    validate = split.folds == fold
    fit_rows = development.iloc[~validate]
    validation_rows = development.iloc[validate]
    fit_y, validation_y = split.labels[~validate], split.labels[validate]
    if (
        (fold, len(fit_rows), len(validation_rows)) != (0, 30483, 15439)
        or set(np.unique(fit_y)) != {0, 1, 2} or set(np.unique(validation_y)) != {0, 1, 2}
    ):
        raise RunnerError("unexpected_development_partition")

    started = time.perf_counter()
    fit_x, names = pair_features(*(fit_rows[name] for name in PROMPT_COLUMNS))
    validation_x, validation_names = pair_features(*(validation_rows[name] for name in PROMPT_COLUMNS))
    if len(names) != 80 or names != validation_names:
        raise RunnerError("unexpected_feature_schema")
    feature_seconds = time.perf_counter() - started

    result = compare(
        build_lgbm_classifier,
        lambda model: fit_and_score(model, fit_x, fit_y, validation_x, validation_y),
        seed=protocol["seed"],
    )
    return {
        "protocol": protocol, "fold": fold, "fit_rows": len(fit_y),
        "validation_rows": len(validation_y), "feature_count": len(names),
        "feature_seconds": feature_seconds, **result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--expected-machine-id", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    identity = host_info()
    if not identity["hardware_match"] or identity["machine_id"] != args.expected_machine_id:
        raise RunnerError("wrong_target_machine")
    if args.output.exists():
        raise RunnerError("output_already_exists")
    train_csv = args.train_csv.resolve(strict=True)
    probe = preflight(ROOT, train_csv)
    armed(probe, True, args.expected_machine_id)

    started = time.perf_counter()
    result = run_sweep(train_csv)
    if sha256(train_csv) != DATA_SHA256:
        raise RunnerError("dataset_changed_during_training")
    report = {
        **probe, "task": "E1_F0_SINGLE_VARIABLE_SWEEP",
        "runner_sha256": sha256(Path(__file__)),
        "elapsed_seconds": time.perf_counter() - started,
        "development_metrics": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Saved aggregate F0 sweep report.")


if __name__ == "__main__":
    try:
        main()
    except RunnerError as error:
        sys.exit(f"F0 sweep: {error}")
    except (KeyError, OSError, ValueError):
        sys.exit("F0 sweep: input_or_output_failed")
