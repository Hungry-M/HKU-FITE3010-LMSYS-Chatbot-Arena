"""Verify the weighted Kaggle notebook against the official public input files."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
NOTEBOOK = RUNTIME / "notebooks/submit_e1_arena140k_char_svd_weighted.ipynb"
SWAP_NOTEBOOK = RUNTIME / "notebooks/submit_e1_arena140k_char_svd_weighted_swap.ipynb"
AUGMENTED_NOTEBOOK = RUNTIME / "notebooks/submit_e1_arena140k_char_svd_weighted_augmented.ipynb"
FREEZE = RUNTIME / "configs/ml_v1_e1_char_weighted.json"
SWAP_FREEZE = RUNTIME / "configs/ml_v1_e1_char_weighted_swap.json"
AUGMENTED_FREEZE = RUNTIME / "configs/ml_v1_e1_char_weighted_augmented.json"
BASE_FREEZE = RUNTIME / "configs/ml_v1_m4.json"
TASK = "E1_CHAR_SVD_WEIGHTED_NOTEBOOK_CHECK"
SWAP_TASK = "E1_CHAR_SVD_SWAP_NOTEBOOK_CHECK"
AUGMENTED_TASK = "E1_CHAR_SVD_AUGMENTED_NOTEBOOK_CHECK"
TEST_SHA256 = "4d6a47208951532a0b6bf862a75531806270f4782afc342125fd399682d09957"
SAMPLE_SHA256 = "e57b163939f13472cb79f019436a3d980fa1fd6fc69db6177d9fcf8c7b55d4e9"

if __package__:
    from . import lan_ml_api as api
else:
    sys.path.insert(0, str(ROOT))
    import lan_ml_api as api


def deny_network(*args, **kwargs):
    raise RuntimeError("network is disabled for notebook validation")


def notebook_variant():
    if AUGMENTED_FREEZE.is_file():
        return AUGMENTED_NOTEBOOK, AUGMENTED_FREEZE, AUGMENTED_TASK
    if SWAP_FREEZE.is_file():
        return SWAP_NOTEBOOK, SWAP_FREEZE, SWAP_TASK
    return NOTEBOOK, None, TASK


def verify(train_csv: Path, extension: Path, freeze: dict, scratch: Path, working: Path) -> dict:
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    import numpy as np
    import pandas as pd

    test, sample = train_csv.with_name("test.csv"), train_csv.with_name("sample_submission.csv")
    if train_csv.name != "train.csv" or api.sha256(test) != TEST_SHA256 or api.sha256(sample) != SAMPLE_SHA256:
        raise api.RunnerError("official_public_test_sample_mismatch")
    base = json.loads(BASE_FREEZE.read_bytes())
    if api.sha256(BASE_FREEZE) != freeze["base_config_sha256"]:
        raise api.RunnerError("unexpected_base_model_freeze")
    notebook_path, inference_path, _ = notebook_variant()
    notebook = json.loads(notebook_path.read_bytes())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    namespace = {"__name__": "__main__"}
    overrides = {
        "LMSYS_INPUT_DIR": str(train_csv.parent), "LMSYS_EXTENSION_CSV": str(extension),
        "LMSYS_WORKING_DIR": str(working), "LMSYS_SCRATCH_DIR": str(scratch),
    }
    with (patch.dict(os.environ, overrides), patch.object(socket.socket, "connect", deny_network),
          patch.object(socket.socket, "connect_ex", deny_network), patch.object(socket, "getaddrinfo", deny_network),
          patch.object(socket, "create_connection", deny_network)):
        for cell in cells:
            exec(compile("".join(cell["source"]), f"notebook:{cell['id']}", "exec"), namespace)

    expected_params = {**base["model"], "n_jobs": base["runtime"]["notebook_model_threads"]}
    params = namespace["model"].get_params()
    if namespace["FREEZE"] != freeze or any(params.get(k) != v for k, v in expected_params.items()):
        raise api.RunnerError("notebook_model_does_not_match_freeze")
    weights = namespace["weights"]
    official, external = freeze["training"]["official_rows"], freeze["training"]["external_rows"]
    if (weights.shape != (official + external,) or not np.isclose(weights.mean(), 1.0)
            or not np.allclose(weights[:official], weights[0])
            or not np.allclose(weights[official:], weights[0] * 0.5)):
        raise api.RunnerError("notebook_source_weight_mismatch")
    output = pd.read_csv(working / "submission.csv")
    sample_frame = pd.read_csv(sample)
    columns = ["id", *base["class_order"]]
    if list(output.columns) != columns or list(sample_frame.columns) != columns or not output["id"].equals(sample_frame["id"]):
        raise api.RunnerError("notebook_submission_schema_or_order_mismatch")
    namespace["validate_submission"](output, sample_frame["id"])
    metrics = {
        "status": "complete", "freeze_id": freeze["freeze_id"], "freeze_sha256": api.sha256(FREEZE),
        "notebook_sha256": api.sha256(notebook_path), "code_cells_executed": len(cells), "test_input": "official_public_sample",
        "official_train_rows": official, "extension_train_rows": external, "train_rows": len(weights),
        "feature_count": namespace["prepared"]["feature_count"], "vocabulary_size": namespace["prepared"]["vocabulary_size"],
        "normalized_weight_mean": float(weights.mean()), "external_relative_weight": float(weights[-1] / weights[0]),
        "extension_sha256": namespace["prepared"]["extension_sha256"], "submission_rows": len(output),
        "sample_submission_checked": True, "columns": columns,
        "max_row_sum_error": float(np.abs(output[base["class_order"]].sum(axis=1) - 1.0).max()),
    }
    if inference_path is not None:
        inference = json.loads(inference_path.read_bytes())
        if (namespace.get("INFERENCE_FREEZE") != inference or inference["training_freeze_sha256"] != api.sha256(FREEZE)
                or inference["inference"] != "equal_average_of_both_answer_orders"):
            raise api.RunnerError("notebook_inference_does_not_match_freeze")
        public_rows = namespace["test"]
        swapped_numeric, _ = namespace["pair_features"](
            public_rows["prompt"], public_rows["response_b"], public_rows["response_a"],
        )
        prompt, a, b = namespace["projected"]
        swapped = namespace["predict_swap_average"](
            namespace["model"], swapped_numeric, (prompt, b, a), namespace["names"],
        )[:, [1, 0, 2]]
        difference = float(np.abs(output[base["class_order"]].to_numpy() - swapped).max())
        if not np.isfinite(difference) or difference > 1e-12:
            raise api.RunnerError("notebook_answer_order_consistency_failed")
        metrics.update(inference_freeze_sha256=api.sha256(inference_path), inference=inference["inference"],
                       max_answer_order_error=difference)
    if inference_path == AUGMENTED_FREEZE:
        fit_weights = namespace.get("fit_weights")
        labels = namespace.get("fit_labels")
        rows = len(weights)
        if (inference["training_method"] != "half_weight_per_answer_order"
                or not np.array_equal(fit_weights, np.tile(weights * 0.5, 2))
                or labels is None or labels.shape != (2 * rows,)
                or not np.array_equal(labels[rows:], np.array([1, 0, 2])[labels[:rows]])
                or not np.isclose(fit_weights.sum(), weights.sum())):
            raise api.RunnerError("notebook_answer_order_training_mismatch")
        metrics.update(fit_orientations=len(labels), total_fit_weight=float(fit_weights.sum()),
                       original_weight_sum=float(weights.sum()), training_method=inference["training_method"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-machine-id", required=True)
    args = parser.parse_args()
    train_csv = args.train_csv.resolve(strict=True)
    preflight = api.preflight(ROOT, train_csv)
    api.armed(preflight, True, args.expected_machine_id)
    freeze = json.loads(FREEZE.read_bytes())
    started = perf_counter()
    extension = train_csv.parent / "arena140k-v1" / "train-extension.csv"
    stage = "select_scratch"
    try:
        scratch = max((extension.parent, Path(os.environ["TEMP"])), key=lambda path: shutil.disk_usage(path).free)
        stage = "verify_notebook"
        with TemporaryDirectory(prefix="weighted-notebook-", dir=args.output.parent) as working:
            metrics = verify(train_csv, extension, freeze, scratch, Path(working))
        stage = "recheck_snapshots"
        if (api.sha256(train_csv) != freeze["training"]["official_sha256"]
                or api.sha256(extension) != freeze["training"]["external_sha256"]):
            raise api.RunnerError("training_dataset_changed_during_notebook_check")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        metrics = {"status": "failed", "stage": stage, "exception": type(error).__name__}
        if isinstance(error, api.RunnerError):
            metrics["code"] = str(error)
    _, _, task = notebook_variant()
    result = {**preflight, "task": task, "runner_sha256": api.sha256(Path(__file__)),
              "elapsed_seconds": perf_counter() - started, "development_metrics": metrics}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
