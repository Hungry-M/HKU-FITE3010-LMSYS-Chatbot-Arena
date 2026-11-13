"""Compare a fixed eight-feature length control with E1 on target development F0."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from lan_ml_api import (  # noqa: E402
    DATA_SHA256, LOSS_TOLERANCE, REFERENCE_LOSS, RunnerError, armed, host_info, preflight, sha256,
)

MACHINE = "9e26916a1df4b1d7f05df00de603507f52dfbe84cf6a09e9c2c7ab42dccd5bbc"
TASK = "E1_F0_LENGTH_CONTROL"


def length_features(frame):
    import pandas as pd

    from arena.text_features import decode_text

    a = frame["response_a"].map(decode_text)
    b = frame["response_b"].map(decode_text)
    a_length, b_length = a.str.len(), b.str.len()
    a_empty = a.str.strip().eq("").astype(int)
    b_empty = b.str.strip().eq("").astype(int)
    total = a_length + b_length
    difference = a_length - b_length
    return pd.DataFrame({
        "a_chars": a_length,
        "b_chars": b_length,
        "diff_chars": difference,
        "mean_chars": total / 2,
        "relative_diff_chars": difference / total.clip(lower=1),
        "a_empty": a_empty,
        "b_empty": b_empty,
        "diff_empty": a_empty - b_empty,
    }, dtype="float32")


def run_comparison(train_csv: Path) -> dict:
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
    validate = split.folds == fold
    fit_y, validation_y = split.labels[~validate], split.labels[validate]
    if (fold, len(fit_y), len(validation_y)) != (0, 30483, 15439) or any(
        set(np.unique(labels)) != {0, 1, 2} for labels in (fit_y, validation_y)
    ):
        raise RunnerError("unexpected_development_partition")
    development = train.iloc[~split.holdout]
    del train
    fit_rows, validation_rows = development.iloc[~validate], development.iloc[validate]
    e1_fit, names = pair_features(*(fit_rows[name] for name in PROMPT_COLUMNS))
    e1_validation, validation_names = pair_features(*(validation_rows[name] for name in PROMPT_COLUMNS))
    if len(names) != 80 or names != validation_names:
        raise RunnerError("unexpected_feature_schema")

    def score_features(fit_x, validation_x):
        model = build_lgbm_classifier(trees=500, seed=protocol["seed"])
        result = fit_and_score(model, fit_x, fit_y, validation_x, validation_y)
        return {"feature_count": fit_x.shape[1], **result}

    anchor = score_features(e1_fit, e1_validation)
    difference = abs(anchor["log_loss"] - REFERENCE_LOSS)
    if not math.isfinite(difference) or difference > LOSS_TOLERANCE:
        raise RunnerError("e1_reference_not_reproduced")
    control = score_features(length_features(fit_rows), length_features(validation_rows))
    return {
        "protocol": protocol, "fold": fold, "fit_rows": len(fit_y), "validation_rows": len(validation_y),
        "e1": anchor, "length_control": control, "absolute_e1_reference_difference": difference,
        "e1_log_loss_improvement_over_length_control": control["log_loss"] - anchor["log_loss"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    identity = host_info()
    if not identity["hardware_match"] or identity["machine_id"] != MACHINE:
        raise RunnerError("wrong_target_machine")
    if args.output.suffix.lower() != ".json" or args.output.exists():
        raise RunnerError("output_must_be_a_new_json_file")
    train_csv = args.train_csv.resolve(strict=True)
    probe = preflight(ROOT, train_csv)
    armed(probe, True, MACHINE)
    started = perf_counter()
    metrics = run_comparison(train_csv)
    if sha256(train_csv) != DATA_SHA256:
        raise RunnerError("dataset_changed_during_training")
    result = {
        **probe, "task": TASK, "runner_sha256": sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started, "development_metrics": metrics,
    }
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(serialized)
    print("Saved aggregate F0 length-control report.")


if __name__ == "__main__":
    try:
        main()
    except RunnerError as error:
        sys.exit(f"F0 length control: {error}")
    except (KeyError, OSError, ValueError):
        sys.exit("F0 length control: input_or_output_failed")
