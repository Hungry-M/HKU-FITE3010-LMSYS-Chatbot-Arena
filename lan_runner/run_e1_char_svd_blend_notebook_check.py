"""Verify a full offline blend notebook run on the public competition sample."""

from __future__ import annotations

from hashlib import sha256 as new_sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "submit_e1_char_cross_data_blend.ipynb"
FREEZE = ROOT / "ml_v1_e1_char_cross_data_blend.json"
TEST_SHA256 = "4d6a47208951532a0b6bf862a75531806270f4782afc342125fd399682d09957"
SAMPLE_SHA256 = "e57b163939f13472cb79f019436a3d980fa1fd6fc69db6177d9fcf8c7b55d4e9"


def sha256(path):
    digest = new_sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    import numpy as np
    import pandas as pd

    started = perf_counter()
    directory = Path(os.environ["FITE_TRAIN"]).parent
    extension = Path(os.environ["FITE_TRAIN_EXTENSION"])
    increment = Path(os.environ["FITE_DATASET"]) / "data-release-v1" / "arena100k-outside-window.csv"
    sample = directory / "sample_submission.csv"
    if sha256(directory / "test.csv") != TEST_SHA256 or sha256(sample) != SAMPLE_SHA256:
        raise ValueError("The public competition sample fingerprint is unexpected")
    freeze = json.loads(FREEZE.read_bytes())
    notebook = json.loads(NOTEBOOK.read_bytes())
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    work = Path(os.environ["FITE_WORK"])
    scratch = max((work, extension.parent), key=lambda path: shutil.disk_usage(path).free)
    with TemporaryDirectory(prefix="blend-notebook-", dir=work) as folder:
        settings = {"LMSYS_INPUT_DIR": str(directory), "LMSYS_EXTENSION_CSV": str(extension),
                    "LMSYS_ARENA100K_CSV": str(increment), "LMSYS_WORKING_DIR": folder,
                    "LMSYS_SCRATCH_DIR": str(scratch), "LMSYS_VERIFY_SWAP": "1"}
        namespace = {"__name__": "__main__"}
        with patch.dict(os.environ, settings):
            for cell in cells:
                exec(compile("".join(cell["source"]), f"notebook:{cell['id']}", "exec"), namespace)
        submission_path = Path(folder) / "submission.csv"
        output = pd.read_csv(submission_path)
        if "sparse_softmax_streamed" in freeze:
            submission_bytes = submission_path.read_bytes()
    expected = pd.read_csv(sample)
    if list(output.columns) != list(expected.columns) or not output["id"].equals(expected["id"]):
        raise ValueError("The output columns or ID order do not match the public sample")
    values = output.iloc[:, 1:].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-12):
        raise ValueError("The output rows must contain valid probability triples")
    metrics = namespace["RESULTS"]
    sources = freeze["training_snapshots"]
    if (namespace["FREEZE"] != freeze or metrics["training_sha256"] != [src["sha256"] for src in sources]
            or metrics["train_source_rows"] != [src["rows"] for src in sources]
            or metrics["submission_rows"] != len(expected)
            or not 0 <= metrics["max_answer_order_error"] <= 1e-12):
        raise ValueError("The notebook results do not match the frozen inputs and prediction rules")
    if freeze.get("sparse_words") and (metrics.get("sparse_words") != freeze["sparse_words"]
                                       or not 0 < metrics.get("word_vocabulary_size", 0) <= freeze["sparse_words"]["max_features"]):
        raise ValueError("Sparse word features differ from the freeze")
    if freeze.get("blocked_projection_parent") is not None and (
        metrics.get("blocked_projection_parent") != freeze["blocked_projection_parent"]
        or "260k_svd_factorize_blocked" not in metrics["stages"]
        or "260k_svd_factorize" in metrics["stages"]
        or "165k_svd_factorize" not in metrics["stages"]
    ):
        raise ValueError("The full notebook did not use the frozen projection modes")
    if freeze.get("decisive_sparse_weight") is not None and (
        metrics.get("decisive_sparse_weight") != freeze["decisive_sparse_weight"]
        or metrics.get("max_fixed_tie_probability_delta") != 0.0
    ):
        raise ValueError("The notebook changed the fixed tie probabilities or the frozen decisive weight")
    if "sparse_softmax_streamed" in freeze:
        optimizer = metrics["sparse_softmax_streamed"]
        if (optimizer["settings"] != freeze["sparse_softmax_streamed"]
                or optimizer["original_fit_rows"] != sum(src["rows"] for src in sources[:2])
                or optimizer["features"] != 3 * (metrics["vocabulary_size"] + metrics["word_vocabulary_size"])):
            raise ValueError("The full-data streamed softmax differs from the frozen configuration")
    for spec, fit in zip(freeze["parents"], metrics["parents"], strict=True):
        rows = sum(src["rows"] for src in sources[:len(spec["relative_source_weights"])])
        if (fit["name"] != spec["name"] or fit["relative_source_weights"] != spec["relative_source_weights"]
                or fit["training_rows"] != rows or fit["fit_orientations"] != 2 * rows
                or not np.isclose(fit["normalized_weight_sum"], rows)):
            raise ValueError("The notebook parent rows or training weights differ from the freeze")
    if "sparse_softmax_streamed" in freeze:
        artifact = Path(os.environ["FITE_ARTIFACTS"]) / "public-sample-submission.csv"
        artifact.write_bytes(submission_bytes)
        metrics["public_sample_submission_sha256"] = sha256(artifact)
    target_settings = directory.parent / "Compute 2.0" / "target.json"
    shutdown_configured = (json.loads(target_settings.read_bytes()).get("allow_shutdown") is True
                           if target_settings.is_file() else None)
    metrics.update(job_id=os.environ["FITE_JOB_ID"], freeze_id=freeze["freeze_id"], freeze_sha256=sha256(FREEZE),
                   notebook_sha256=sha256(NOTEBOOK), code_cells_executed=len(cells),
                   test_input="official_public_sample", columns=list(output.columns), sample_submission_checked=True,
                   elapsed_seconds=perf_counter() - started, remote_shutdown_configured=shutdown_configured)
    Path(os.environ["FITE_OUTPUT"]).write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
