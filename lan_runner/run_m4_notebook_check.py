"""Execute all cells of the frozen Kaggle notebook and return aggregate checks."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
NOTEBOOK = RUNTIME / "notebooks/submit_lgbm_baseline.ipynb"
FREEZE = RUNTIME / "configs/ml_v1_m4.json"
sys.path.insert(0, str(ROOT))

import lan_ml_api as api  # noqa: E402

TEST_SHA256 = "4d6a47208951532a0b6bf862a75531806270f4782afc342125fd399682d09957"
SAMPLE_SHA256 = "e57b163939f13472cb79f019436a3d980fa1fd6fc69db6177d9fcf8c7b55d4e9"


def deny_network(*args, **kwargs):
    raise RuntimeError("network is disabled for notebook validation")


def verify(train_csv: Path, freeze: dict, working_dir: Path) -> dict:
    os.environ.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    import numpy as np
    import pandas as pd

    public_test = train_csv.with_name("test.csv")
    sample = train_csv.with_name("sample_submission.csv")
    official = public_test.is_file() and api.sha256(public_test) == TEST_SHA256
    input_dir = train_csv.parent
    if not official:
        input_dir = working_dir / "input"
        input_dir.mkdir()
        # The notebook reads the original training file; only the test rows are synthetic.
        try:
            os.link(train_csv, input_dir / "train.csv")
        except OSError:
            import shutil

            shutil.copyfile(train_csv, input_dir / "train.csv")
        pd.DataFrame({
            "id": list(range(1, 8)), "prompt": ["Test prompt"] * 7,
            "response_a": ["Answer A"] * 7, "response_b": ["Answer B"] * 7,
        }).to_csv(input_dir / "test.csv", index=False)

    notebook = json.loads(NOTEBOOK.read_bytes())
    namespace = {"__name__": "__main__"}
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    overrides = {"LMSYS_INPUT_DIR": str(input_dir), "LMSYS_WORKING_DIR": str(working_dir)}
    with (patch.dict(os.environ, overrides), patch.object(socket.socket, "connect", deny_network),
          patch.object(socket.socket, "connect_ex", deny_network),
          patch.object(socket, "create_connection", deny_network),
          patch.object(socket, "getaddrinfo", deny_network)):
        for cell in cells:
            exec(compile("".join(cell["source"]), f"notebook:{cell['id']}", "exec"), namespace)

    actual_params = namespace["make_model"]().get_params()
    expected_params = {**freeze["model"], "n_jobs": freeze["runtime"]["notebook_model_threads"]}
    if any(actual_params.get(name) != value for name, value in expected_params.items()):
        raise api.RunnerError("notebook_model_does_not_match_freeze")
    train = namespace["train"]
    if len(train) != freeze["split"]["fit_rows"] + freeze["split"]["holdout_rows"]:
        raise api.RunnerError("notebook_training_row_count_mismatch")
    test = namespace["test"]
    output = pd.read_csv(working_dir / "submission.csv")
    expected_columns = ["id", *freeze["class_order"]]
    if list(output.columns) != expected_columns or not output["id"].equals(test["id"]):
        raise api.RunnerError("notebook_submission_schema_or_order_mismatch")
    namespace["validate_submission"](output, test["id"])
    sample_checked = official and sample.is_file() and api.sha256(sample) == SAMPLE_SHA256
    if sample_checked:
        sample_frame = pd.read_csv(sample)
        if list(sample_frame.columns) != expected_columns:
            raise api.RunnerError("notebook_sample_schema_mismatch")
        namespace["validate_submission"](output, sample_frame["id"])
    return {
        "freeze_id": freeze["freeze_id"], "freeze_sha256": api.sha256(FREEZE),
        "notebook_sha256": api.sha256(NOTEBOOK), "code_cells_executed": len(cells),
        "train_rows": len(train), "test_rows": len(test), "submission_rows": len(output),
        "test_input": "official_public_sample" if official else "synthetic_unlabelled",
        "sample_submission_checked": sample_checked,
        "columns": expected_columns,
        "max_row_sum_error": float(np.abs(output[freeze["class_order"]].sum(axis=1) - 1).max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_csv = args.train_csv.resolve(strict=True)
    probe = api.preflight(ROOT, train_csv)
    freeze = json.loads(FREEZE.read_bytes())
    if not probe["dataset_match"] or probe["dataset_sha256"] != freeze["data_sha256"]:
        raise api.RunnerError("unexpected_notebook_training_data")
    if args.output.exists():
        raise api.RunnerError("output_already_exists")

    started = perf_counter()
    with TemporaryDirectory(prefix="notebook-check-", dir=args.output.parent) as folder:
        metrics = verify(train_csv, freeze, Path(folder))
    if api.sha256(train_csv) != freeze["data_sha256"]:
        raise api.RunnerError("dataset_changed_during_notebook_validation")
    report = {
        **probe, "task": "M4_E1_NOTEBOOK_CHECK", "runner_sha256": api.sha256(Path(__file__)),
        "elapsed_seconds": perf_counter() - started, "development_metrics": metrics,
    }
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
