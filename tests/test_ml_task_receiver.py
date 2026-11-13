from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import threading
from pathlib import Path
from zipfile import ZipFile

import pytest

from lan_runner import ml_task_receiver as receiver


@pytest.mark.skipif(shutil.which("ssh-keygen") is None, reason="OpenSSH is required")
def test_signed_manifest_updates_without_receiver_restart_and_receipt_survives_restart(
    tmp_path, monkeypatch,
) -> None:
    key = tmp_path / "controller"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(key)],
        check=True, capture_output=True,
    )
    public = key.with_suffix(".pub").read_text().split()[:2]
    monkeypatch.setattr(receiver, "ALLOWED_SIGNER", f"{receiver.SIGNER} {' '.join(public)}")
    with io.BytesIO() as memory:
        with ZipFile(memory, "w") as archive:
            archive.writestr("run_dev_example.py", "# synthetic ML worker")
        bundle = memory.getvalue()
    zip_path = tmp_path / "job.zip"
    zip_path.write_bytes(bundle)
    digest = hashlib.sha256(bundle).hexdigest()
    manifest = {
        "schema": 1, "revision": 1, "scope": "development", "machine_id": receiver.MACHINE,
        "tasks": {"ML_TEST": {
            "sha256": digest, "bytes": len(bundle), "entrypoint": "run_dev_example.py",
            "timeout_seconds": 10, "pass_machine_id": False,
        }},
    }
    manifest_path = tmp_path / "manifest.json"
    identity = {
        "machine_id": receiver.MACHINE, "experiment_commit": receiver.api.COMMIT,
        "dataset_sha256": receiver.api.DATA_SHA256, "hardware_match": True,
        "dependencies_match": True, "dataset_match": True,
    }
    real_run = subprocess.run
    calls = []

    def run(command, **kwargs):
        if command[0] == "ssh-keygen":
            return real_run(command, **kwargs)
        calls.append(command)
        assert kwargs["shell"] is False
        Path(command[-1]).write_text(json.dumps({
            **identity, "task": "ML_TEST", "development_metrics": {"rows": 1},
            "elapsed_seconds": 1, "runner_sha256": "a" * 64,
            "unused": "not part of the aggregate",
        }), encoding="utf-8")

    monkeypatch.setattr(receiver.subprocess, "run", run)
    token = "t" * 43
    state = tmp_path / "state"
    worker = receiver.Jobs(identity, tmp_path / "train.csv", state)
    with receiver.api.ApiServer(worker, token, port=0) as api:
        api.RequestHandlerClass = receiver.Receiver
        monkeypatch.setattr(receiver.api, "PORT", api.server_port)
        server = threading.Thread(target=api.serve_forever)
        server.start()
        try:
            assert receiver.health(token)["tasks"] == {}
            job_id = "a" * 32
            with pytest.raises(receiver.api.RunnerError, match="task_not_in_installed_manifest"):
                receiver.submit(token, "ML_TEST", zip_path, job_id)
            manifest_path.write_bytes(receiver.encode(manifest))
            receiver.push_manifest(token, manifest_path, key)
            envelope = json.loads(worker.manifest_path.read_bytes())
            envelope["manifest"]["revision"] += 1
            with pytest.raises(receiver.api.RunnerError, match="manifest_signature_invalid"):
                worker.set_manifest(envelope)
            receiver.submit(token, "ML_TEST", zip_path, job_id)
            receiver.submit(token, "ML_TEST", zip_path, job_id)
            output = tmp_path / "result.json"
            receiver.collect(token, job_id, "ML_TEST", digest, output)
            assert len(calls) == 1
            report = json.loads(output.read_bytes())
            assert report["aggregate"]["development_metrics"] == {"rows": 1}
            assert "unused" not in report["aggregate"]

            manifest["revision"] = 2
            manifest["tasks"] = {}
            manifest_path.write_bytes(receiver.encode(manifest))
            assert receiver.push_manifest(token, manifest_path, key)["tasks"] == {}
            manifest["revision"] = 1
            manifest_path.write_bytes(receiver.encode(manifest))
            with pytest.raises(receiver.api.RunnerError, match="request_rejected"):
                receiver.push_manifest(token, manifest_path, key)
        finally:
            api.shutdown()
            server.join()
    restarted = receiver.Jobs(identity, tmp_path / "train.csv", state)
    assert restarted.get(job_id)[1] == report
    assert restarted.health["manifest_revision"] == 2


def test_bundle_rejects_paths_outside_task_directory(tmp_path) -> None:
    with io.BytesIO() as memory:
        with ZipFile(memory, "w") as archive:
            archive.writestr("../escape.py", "# test")
            archive.writestr("run_example.py", "# test")
        payload = memory.getvalue()
    with pytest.raises(receiver.api.RunnerError, match="invalid_bundle_path"):
        receiver.install_bundle(payload, tmp_path, "run_example.py")
    assert not list(tmp_path.iterdir())
