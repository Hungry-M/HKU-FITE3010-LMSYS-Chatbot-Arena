from __future__ import annotations

import http.client
import json
import secrets
import subprocess
import sys
import threading
import time
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from zipfile import ZipFile

import pytest
import pandas as pd

from lan_runner import lan_ml_api as runner
from lan_runner import transfer_f0_sweep as transfer
from lan_runner.run_lgbm_length_control import length_features

ROOT = Path(__file__).resolve().parents[1]
IDENTITY = "1" * 64


def test_length_control_decodes_replies_and_signed_features_swap() -> None:
    rows = pd.DataFrame({"response_a": ['["abcd"]', None], "response_b": ['["ab"]', '[""]']})
    fit = length_features(rows)
    swapped = length_features(rows.rename(columns={"response_a": "response_b", "response_b": "response_a"}))
    assert fit.shape == (2, 8)
    assert fit.loc[0, "mean_chars"] == 3
    assert fit.loc[0, "relative_diff_chars"] == pytest.approx(1 / 3)
    assert fit.loc[1, "relative_diff_chars"] == 0
    assert fit.loc[1, "a_empty"] == fit.loc[1, "b_empty"] == 1
    for feature in ("diff_chars", "relative_diff_chars", "diff_empty"):
        assert fit[feature].equals(-swapped[feature])


def test_http_health_and_admission_only_run_one_mock_job() -> None:
    token = secrets.token_urlsafe(32)
    called = threading.Event()
    release = threading.Event()

    def mock_work():
        called.set()
        if not release.wait(5):
            raise RuntimeError("test worker timed out")
        return {"log_loss": 1.035162, "validation_rows": 15439}

    jobs = runner.Jobs({"machine_id": IDENTITY}, False, mock_work)
    with runner.ApiServer(jobs, token, port=0) as api:
        serving = threading.Thread(target=api.serve_forever)
        serving.start()

        def request(method, path, body=None, *, supplied_token=token, host=None):
            conn = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=3)
            headers = {"Content-Type": "application/json"}
            if supplied_token is not None:
                headers["Authorization"] = f"Bearer {supplied_token}"
            if host is not None:
                headers["Host"] = host
            try:
                conn.request(method, path, None if body is None else json.dumps(body), headers)
                response = conn.getresponse()
                return response.status, json.loads(response.read())
            finally:
                conn.close()

        try:
            assert api.server_address[0] == "127.0.0.1"
            assert request("GET", "/health", supplied_token=None)[0] == 401
            assert request("GET", "/health", host="outside.example")[0] == 400
            status, health = request("GET", "/health")
            assert status == 200 and health["training_enabled"] is False
            body = {
                "task": "E1_F0", "instance_id": health["instance_id"],
                "expected_machine_id": IDENTITY, "expected_commit": runner.COMMIT,
                "expected_dataset_sha256": runner.DATA_SHA256, "request_id": "2" * 32,
            }
            assert request("POST", "/jobs", body)[0] == 403
            assert not called.is_set()

            # Simulate a fresh, locally armed service instance without training.
            api.jobs = runner.Jobs({"machine_id": IDENTITY}, True, mock_work)
            assert request("POST", "/jobs", body)[0] == 409
            body["instance_id"] = request("GET", "/health")[1]["instance_id"]
            assert request("POST", "/jobs", {**body, "expected_machine_id": "3" * 64})[0] == 409
            assert request("POST", "/jobs", {**body, "expected_dataset_sha256": "4" * 64})[0] == 409
            assert request("POST", "/jobs", {**body, "command": "unapproved"})[0] == 400
            assert request("POST", "/jobs", {**body, "task": "other"})[0] == 409
            assert request("POST", "/jobs", {**body, "oversized": "z" * 3000})[0] == 413
            assert not called.is_set()
            assert request("POST", "/jobs", body)[0] == 202
            assert called.wait(1)
            assert request("POST", "/jobs", body)[0] == 200
            assert request("POST", "/jobs", {**body, "request_id": "5" * 32})[0] == 409
            release.set()
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                _, job = request("GET", f"/jobs/{body['request_id']}")
                if job["status"] == "succeeded":
                    break
                time.sleep(0.02)
            assert job["aggregate"] == {"log_loss": 1.035162, "validation_rows": 15439}
        finally:
            release.set()
            api.shutdown()
            serving.join()


def test_locally_arming_requires_hardware_dependencies_data_and_matching_id() -> None:
    good = {
        "machine_id": IDENTITY,
        "hardware_match": True, "dependencies_match": True, "dataset_match": True,
    }
    assert runner.armed(good, False, None) is False
    assert runner.armed(good, True, IDENTITY) is True
    with pytest.raises(runner.RunnerError):
        runner.armed(good, True, "3" * 64)
    for name in ("hardware_match", "dependencies_match", "dataset_match"):
        with pytest.raises(runner.RunnerError):
            runner.armed({**good, name: False}, True, IDENTITY)


def test_fixed_worker_filters_aggregate_and_never_runs_real_subprocess(tmp_path, monkeypatch) -> None:
    train = tmp_path / "local_training.csv"
    monkeypatch.setattr(runner, "verify_bundle", lambda root: None)
    monkeypatch.setattr(runner, "sha256", lambda path: "0" * 64)

    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert command[-5:-1] == ["E1", "--train-csv", str(train), "--output"]
        assert kwargs["shell"] is False
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        output = Path(command[-1])
        output.write_text(json.dumps({
            "stage": "E1", "input_sha256": runner.DATA_SHA256, "unused": "private-path-sentinel",
            "development_metrics": {
                "fold": 0, "fit_rows": 30483, "validation_rows": 15439, "feature_count": 80,
                "log_loss": runner.REFERENCE_LOSS, "accuracy": 0.47,
                "feature_seconds": 1, "fit_seconds": 2, "predict_seconds": 3,
                "row_predictions": "private-row-sentinel",
            },
        }), encoding="utf-8")

    monkeypatch.setattr(runner.subprocess, "run", fake_run)
    with pytest.raises(runner.RunnerError, match="dataset_changed"):
        runner.run_e1(tmp_path, train)
    assert calls == []
    monkeypatch.setattr(runner, "sha256", lambda path: runner.DATA_SHA256)
    result = runner.run_e1(tmp_path, train)
    assert result["reproduced_reference"]
    assert "sentinel" not in json.dumps(result)
    assert len(calls) == 1


def test_bundle_contains_locked_runtime_and_rejects_modifications(tmp_path) -> None:
    output = tmp_path / "runner.zip"
    subprocess.run(
        [sys.executable, "-B", str(ROOT / "lan_runner" / "build_bundle.py"), "--output", str(output)],
        cwd=ROOT, stdout=subprocess.PIPE, check=True,
    )
    assert output.with_suffix(".zip.sha256").read_text().split()[0] == runner.sha256(output)
    with ZipFile(output) as bundle:
        assert bundle.testzip() is None
        for name in bundle.namelist():
            assert not any(part in {".git", "data", "models", "submissions"} for part in Path(name).parts)
            assert Path(name).suffix in {".py", ".md", ".json", ".txt", ".template"}
        bundle.extractall(tmp_path / "extracted")
    extracted = tmp_path / "extracted"
    runner.verify_bundle(extracted)
    (extracted / "runtime" / "configs" / "ml_v1.json").write_text("{}")
    with pytest.raises(runner.RunnerError, match="runtime_integrity"):
        runner.verify_bundle(extracted)


@pytest.mark.parametrize("fold", [1, 2])
def test_character_ablation_package_pins_development_fold(tmp_path, fold) -> None:
    output = tmp_path / "char.zip"
    subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "lan_runner" / "build_bundle.py"),
            "--include-char-ablation", "--char-fold", str(fold), "--output", str(output),
        ],
        cwd=ROOT, capture_output=True, check=True,
    )
    with ZipFile(output) as bundle:
        assert "run_tfidf_char_ablation.py" in bundle.namelist()
        assert json.loads(bundle.read("runtime/configs/char_ablation_fold.json")) == {"fold": fold}
        bundle.extractall(tmp_path / "extracted")
    runner.verify_bundle(tmp_path / "extracted")


def test_sweep_bundle_runs_only_predeclared_changes_after_reference_check(tmp_path) -> None:
    output = tmp_path / "sweep.zip"
    subprocess.run(
        [
            sys.executable, "-B", str(ROOT / "lan_runner" / "build_bundle.py"),
            "--output", str(output), "--include-f0-sweep",
        ],
        cwd=ROOT, stdout=subprocess.PIPE, check=True,
    )
    extracted = tmp_path / "extracted"
    with ZipFile(output) as bundle:
        assert "F0-SWEEP.zh.md" in bundle.namelist()
        bundle.extractall(extracted)
    runner.verify_bundle(extracted)
    spec = spec_from_file_location("sweep", extracted / "run_lgbm_f0_sweep.py")
    sweep = module_from_spec(spec)
    spec.loader.exec_module(sweep)
    calls = []

    class Model:
        def __init__(self, *, trees, seed):
            assert (trees, seed) == (500, 42)
            self.change = {}

        def set_params(self, **change):
            self.change.update(change)
            return self

    def score(model):
        calls.append(model.change)
        return {"log_loss": runner.REFERENCE_LOSS - 0.006 * bool(model.change)}

    result = sweep.compare(Model, score, seed=42)
    assert calls == [{}, {"num_leaves": 15}, {"min_child_samples": 100}, {"reg_lambda": 5.0}]
    assert result["absolute_reference_difference"] == 0
    assert all(row["meets_confirmation_threshold"] for row in result["variants"].values())

    calls.clear()
    with pytest.raises(sweep.RunnerError, match="reference_not_reproduced"):
        sweep.compare(Model, lambda model: {"log_loss": score(model)["log_loss"] + 0.01}, seed=42)
    assert calls == [{}]


@pytest.mark.parametrize("kind", ["sweep", "length"])
def test_f0_transport_uploads_once_and_collects_only_aggregate(tmp_path, monkeypatch, kind) -> None:
    import hashlib

    preset = transfer.TASKS[kind]
    source = tmp_path / "job.zip"
    with ZipFile(source, "w") as bundle:
        bundle.writestr(preset.runner, "# synthetic fixture")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    task = transfer.FixedTask(preset.name, digest, source.stat().st_size, preset.runner)
    monkeypatch.setattr(transfer, "MACHINE", IDENTITY)

    identity = {
        "machine_id": IDENTITY, "experiment_commit": runner.COMMIT,
        "dataset_sha256": runner.DATA_SHA256, "hardware_match": True,
        "dataset_match": True, "dependencies_match": True,
    }
    metrics = {"fold": 0}
    if kind == "length":
        e1 = {"feature_count": 80, "model": {"n_estimators": 500},
              "log_loss": runner.REFERENCE_LOSS, "accuracy": 0.46}
        control = {**e1, "feature_count": 8, "log_loss": 1.06}
        metrics.update(
            fit_rows=30483, validation_rows=15439, e1=e1, length_control=control,
            e1_log_loss_improvement_over_length_control=control["log_loss"] - e1["log_loss"],
        )
    aggregate = {**identity, "task": task.name, "development_metrics": metrics}
    runs = []

    def fake_train(command, **kwargs):
        runs.append(command)
        assert kwargs["stdout"] == kwargs["stderr"] == subprocess.DEVNULL
        assert Path(command[3]).name == preset.runner
        assert ("--expected-machine-id" in command) == (kind == "sweep")
        Path(command[command.index("--output") + 1]).write_text(json.dumps(aggregate), encoding="utf-8")

    monkeypatch.setattr(transfer.subprocess, "run", fake_train)
    target_output = tmp_path / "target.json"
    jobs = transfer.FixedJob(identity, tmp_path / "synthetic.csv", target_output, task)
    token = secrets.token_urlsafe(32)
    with runner.ApiServer(jobs, token, port=0) as api:
        api.RequestHandlerClass = transfer.Receiver
        monkeypatch.setattr(transfer.api, "PORT", api.server_port)
        server = threading.Thread(target=api.serve_forever)
        server.start()
        try:
            request_id = "2" * 32
            assert transfer.receiver_health(token, task)["training_enabled"]
            other = transfer.TASKS["length" if kind == "sweep" else "sweep"]
            with pytest.raises(runner.RunnerError, match="receiver_not_ready"):
                transfer.submit(token, source, request_id, other)
            with pytest.raises(runner.RunnerError, match="bundle_hash_mismatch"):
                transfer.request(token, "POST", "/jobs", b"x" * task.zip_bytes, {
                    "Content-Type": "application/zip", "X-Request-ID": request_id,
                    "X-Instance-ID": jobs.health["instance_id"],
                })
            assert not runs
            assert transfer.submit(token, source, request_id, task)["job_id"] == request_id
            assert transfer.submit(token, source, request_id, task)["job_id"] == request_id
            with pytest.raises(runner.RunnerError, match="one_job_per_receiver"):
                transfer.submit(token, source, "3" * 32, task)
            received = tmp_path / "controller.json"
            assert transfer.collect(token, request_id, received, task)["status"] == "succeeded"
            assert received.read_text(encoding="utf-8") == target_output.read_text(encoding="utf-8")
            assert json.loads(received.read_text(encoding="utf-8")) == {**aggregate, "bundle_sha256": digest}
            assert len(runs) == 1
        finally:
            api.shutdown()
            server.join()
