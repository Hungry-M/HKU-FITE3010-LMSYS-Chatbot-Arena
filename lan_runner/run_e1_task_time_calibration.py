"""Export branch predictions for the frozen temporal training-side calibration split."""

from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_e1_compute2 import RUNTIME, evaluate_compute2_split, evaluate_data_expansion
from lan_ml_api import DATA_SHA256, sha256 as file_sha256


def export_branch_probabilities(directory, ids, tree, ovr, streamed=None):
    import pandas as pd

    if len(ids) != len(tree) or ids.isna().any() or ids.duplicated().any():
        raise ValueError("Training-side calibration rows must have unique sample IDs")
    table = pd.DataFrame({"sample_id": ids.to_numpy(), "scope": "time-calibration"})
    branches = {"tree": tree, "ovr": ovr}
    if streamed is not None:
        branches["streamed"] = streamed
    for name, probabilities in branches.items():
        for index, label in enumerate(("A", "B", "tie")):
            table[f"{name}_p_{label}"] = probabilities[:, index]
    path = directory / "time-task-calibration-branches.csv"
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")
    return {"file": path.name, "sha256": sha256(path.read_bytes()).hexdigest(), "rows": len(table)}


def evaluate_calibration(frame, fit, validation, groups, expected, scratch, *, streamed=False, **kwargs):
    from arena.data import ID_COLUMN, prompt_groups
    from scripts.compare_e1_conditional_blend import CALIBRATION_FRACTION, CALIBRATION_SALT

    fit_groups = set(prompt_groups(frame["prompt"].iloc[fit["candidate"]]))
    if fit_groups & set(groups):
        raise ValueError("Inner training Prompt groups overlap the training-side calibration panel")
    export = partial(export_branch_probabilities, Path(os.environ["FITE_ARTIFACTS"]), frame[ID_COLUMN].iloc[validation])
    result, losses = evaluate_compute2_split(
        frame, fit, validation, groups, expected, scratch, model_threads=[24], reference=None,
        blend=True, low_memory_projection=True, sparse_character=True, persistent_workers=True,
        compare_words=True, compare_streamed_softmax=streamed, export_calibration_branches=export, **kwargs,
    )
    result["training_side_audit"] = {"source": "early Arena140k", "prompt_group_overlap": 0,
                                    "calibration_groups": len(set(groups)), "fraction": CALIBRATION_FRACTION,
                                    "salt": CALIBRATION_SALT, "training_rows": {name: len(rows) for name, rows in fit.items()}}
    return result, losses


def main():
    workers = int(os.environ["FITE_WORKERS"])
    if workers != 8 or int(os.environ["FITE_THREADS"]) < 24:
        raise ValueError("Use the frozen eight-worker, 24-model-thread configuration")
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    freeze_path = RUNTIME / "streamed-softmax-freeze.json"
    streamed = freeze_path.is_file()
    if streamed:
        from scripts.compare_e1_sparse_character import STREAMED_SOFTMAX_SETTINGS

        freeze = json.loads(freeze_path.read_bytes())
        if freeze["sparse_softmax_streamed"] != STREAMED_SOFTMAX_SETTINGS or freeze["feature_workers"] != workers:
            raise ValueError("The temporal calibration solver or worker count differs from the frozen candidate")
    train = Path(os.environ["FITE_TRAIN"])
    extension = Path(os.environ["FITE_TRAIN_EXTENSION"])
    increment = Path(os.environ["FITE_DATASET"]) / "data-release-v1" / "arena100k-outside-window.csv"
    records = json.loads((RUNTIME / "char_svd_references.json").read_bytes())
    manifest = json.loads((RUNTIME / "arena100k-outside-window.json").read_bytes())
    records["partition"] = RUNTIME / "time-assignments.npy"
    if (records["split"] != "time" or manifest["rows"] != 94_917 or file_sha256(train) != DATA_SHA256
            or file_sha256(extension) != records["extension_sha256"] or file_sha256(increment) != manifest["sha256"]):
        raise ValueError("The training-side calibration inputs differ from the frozen temporal comparison")
    scratch = max((extension.parent, Path(os.environ["FITE_WORK"])), key=lambda path: shutil.disk_usage(path).free)
    if shutil.disk_usage(scratch).free < 10 * 1024**3:
        raise OSError("At least 10 GiB of working space is required")
    started = perf_counter()
    with TemporaryDirectory(prefix="e1-task-calibration-", dir=scratch) as folder:
        report = evaluate_data_expansion(train, extension, increment, records, Path(folder),
                                         increment_rows=manifest["rows"], workers=workers,
                                         split_evaluator=partial(evaluate_calibration, streamed=streamed),
                                         calibrate=True, keep_sample_ids=True)
    report.update(job_id=os.environ["FITE_JOB_ID"], increment_sha256=manifest["sha256"],
                  elapsed_seconds=perf_counter() - started)
    if streamed:
        report["candidate_freeze_sha256"] = file_sha256(freeze_path)
    Path(os.environ["FITE_OUTPUT"]).write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
