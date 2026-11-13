"""Transfer and run one exact F0 bundle through the existing loopback SSH tunnel."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from zipfile import ZipFile

if __package__:
    from . import lan_ml_api as api
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lan_ml_api as api

@dataclass(frozen=True)
class FixedTask:
    name: str
    zip_sha256: str
    zip_bytes: int
    runner: str


TASKS = {
    "sweep": FixedTask(
        "E1_F0_SINGLE_VARIABLE_SWEEP",
        "640c4ef3dab4056793f30ff5a6c7b007965b67ed497495e1cb28679bed82b9c5",
        44667, "run_lgbm_f0_sweep.py",
    ),
    "length": FixedTask(
        "E1_F0_LENGTH_CONTROL",
        "9f37dd4567a2402407d5349a796fbc1ffce3e0468be3ef0e335b53c958b28ae8",
        44628, "run_lgbm_length_control.py",
    ),
}
DEFAULT_TASK = TASKS["sweep"]
MACHINE = "9e26916a1df4b1d7f05df00de603507f52dfbe84cf6a09e9c2c7ab42dccd5bbc"
MAX_RESPONSE_BYTES = 65_536
CONTROLLER_IP = "192.168.5.171"
TARGET_IP = "192.168.5.6"
BOOTSTRAP_PORT = 18765
BOOTSTRAP_PATH = "/fite3010/transfer_f0_sweep.py"


def check_target(health: dict) -> None:
    if (
        health.get("machine_id") != MACHINE
        or health.get("experiment_commit") != api.COMMIT
        or health.get("dataset_sha256") != api.DATA_SHA256
        or not all(health.get(key) is True for key in (
            "hardware_match", "dependencies_match", "dataset_match",
        ))
    ):
        raise api.RunnerError("target_preflight_failed")


def check_result(aggregate: dict, task: FixedTask) -> None:
    check_target(aggregate)
    if aggregate.get("task") != task.name:
        raise api.RunnerError("unexpected_fixed_f0_result")
    if task.name != TASKS["length"].name:
        return
    metrics = aggregate["development_metrics"]
    e1, length = metrics["e1"], metrics["length_control"]
    if (
        (metrics["fold"], metrics["fit_rows"], metrics["validation_rows"]) != (0, 30483, 15439)
        or (e1["feature_count"], length["feature_count"]) != (80, 8)
        or e1["model"] != length["model"]
        or not all(math.isfinite(row["log_loss"]) and row["log_loss"] >= 0
                   and 0 <= row["accuracy"] <= 1 for row in (e1, length))
        or abs(e1["log_loss"] - api.REFERENCE_LOSS) > api.LOSS_TOLERANCE
        or not math.isclose(
            metrics["e1_log_loss_improvement_over_length_control"],
            length["log_loss"] - e1["log_loss"], rel_tol=0, abs_tol=1e-12,
        )
    ):
        raise api.RunnerError("unexpected_length_control_metrics")


class FixedJob:
    def __init__(self, health: dict, train: Path, output: Path, task: FixedTask) -> None:
        self.task = task
        self.health = {
            **health, "training_enabled": True, "instance_id": uuid.uuid4().hex,
            "task": task.name, "bundle_sha256": task.zip_sha256,
        }
        self.train = train
        self.output = output
        self.job = None

    def get(self, job_id: str) -> tuple[int, dict]:
        job = self.job
        if job is not None and job["job_id"] == job_id:
            return 200, job
        return 404, {"error": "job_not_found"}

    def submit(self, job_id: str, payload: bytes) -> tuple[int, dict]:
        if len(payload) != self.task.zip_bytes or hashlib.sha256(payload).hexdigest() != self.task.zip_sha256:
            return 400, {"error": "bundle_hash_mismatch"}
        if self.job is not None:
            if self.job["job_id"] == job_id:
                return 200, self.job
            return 409, {"error": "one_job_per_receiver"}
        job = {"task": self.task.name, "job_id": job_id, "status": "running"}
        self.job = job
        threading.Thread(target=self.run, args=(job, payload), name="fixed-f0").start()
        return 202, job

    def run(self, job: dict, payload: bytes) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="fite3010-f0-") as folder:
                # The entire ZIP has already matched the exact pinned artifact.
                with ZipFile(io.BytesIO(payload)) as bundle:
                    bundle.extractall(folder)
                report_path = Path(folder) / "aggregate.json"
                command = [
                    sys.executable, "-I", "-B", str(Path(folder) / self.task.runner),
                    "--train-csv", str(self.train), "--output", str(report_path),
                ]
                if self.task.name == DEFAULT_TASK.name:
                    command.extend(["--expected-machine-id", MACHINE])
                subprocess.run(
                    command,
                    cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, check=True, timeout=900,
                )
                aggregate = json.loads(report_path.read_text(encoding="utf-8"))
            check_result(aggregate, self.task)
            aggregate["bundle_sha256"] = self.task.zip_sha256
            serialized = json.dumps(aggregate, indent=2, allow_nan=False) + "\n"
            self.output.parent.mkdir(parents=True, exist_ok=True)
            with self.output.open("x", encoding="utf-8") as stream:
                stream.write(serialized)
            self.job = {**job, "status": "succeeded", "aggregate": aggregate}
        except subprocess.TimeoutExpired:
            self.job = {**job, "status": "failed", "error": "fixed_f0_timeout"}
        except (api.RunnerError, KeyError, OSError, TypeError, ValueError, subprocess.SubprocessError):
            self.job = {**job, "status": "failed", "error": "fixed_f0_failed"}


class Receiver(api.Handler):
    def do_POST(self) -> None:
        if not self.authorized():
            return
        if self.path != "/jobs":
            self.send_json(404, {"error": "not_found"})
            return
        ids = self.headers.get_all("X-Request-ID", [])
        zip_bytes = self.server.jobs.task.zip_bytes
        if (
            len(ids) != 1 or not api.JOB_ID.fullmatch(ids[0])
            or self.headers.get_all("X-Instance-ID") != [self.server.jobs.health["instance_id"]]
            or self.headers.get_all("Content-Length") != [str(zip_bytes)]
            or self.headers.get("Transfer-Encoding")
            or self.headers.get_content_type() != "application/zip"
        ):
            self.send_json(400, {"error": "invalid_fixed_f0_request"})
            return
        try:
            payload = self.rfile.read(zip_bytes)
        except TimeoutError:
            self.send_json(408, {"error": "transfer_timeout"})
            return
        self.send_json(*self.server.jobs.submit(ids[0], payload))


def submit(token: str, bundle: Path, request_id: str, task: FixedTask = DEFAULT_TASK) -> dict:
    if not api.JOB_ID.fullmatch(request_id):
        raise api.RunnerError("invalid_job_id")
    health = receiver_health(token, task)
    with bundle.open("rb") as stream:
        payload = stream.read(task.zip_bytes + 1)
    if len(payload) != task.zip_bytes or hashlib.sha256(payload).hexdigest() != task.zip_sha256:
        raise api.RunnerError("local_bundle_hash_mismatch")
    return request(token, "POST", "/jobs", payload, {
        "Content-Type": "application/zip", "X-Request-ID": request_id,
        "X-Instance-ID": health["instance_id"],
    })


def request(token: str, method: str, path: str, body=None, extra_headers=None) -> dict:
    connection = http.client.HTTPConnection(api.ADDRESS, api.PORT, timeout=15)
    try:
        headers = {"Authorization": f"Bearer {token}", **(extra_headers or {})}
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise api.RunnerError("receiver_response_too_large")
        result = json.loads(raw)
        if response.status >= 400:
            raise api.RunnerError(f"HTTP {response.status}: {result.get('error', 'request_failed')}")
        return result
    finally:
        connection.close()


def receiver_health(token: str, task: FixedTask = DEFAULT_TASK) -> dict:
    health = request(token, "GET", "/health")
    check_target(health)
    if (
        health.get("task") != task.name or health.get("bundle_sha256") != task.zip_sha256
        or health.get("training_enabled") is not True
        or not api.JOB_ID.fullmatch(str(health.get("instance_id", "")))
    ):
        raise api.RunnerError(f"receiver_not_ready_for_{task.name}")
    return health


def collect(token: str, request_id: str, output: Path, task: FixedTask = DEFAULT_TASK) -> dict:
    if not api.JOB_ID.fullmatch(request_id):
        raise api.RunnerError("invalid_job_id")
    receiver_health(token, task)
    if output.exists():
        raise api.RunnerError("output_already_exists")
    deadline = time.monotonic() + 930
    while time.monotonic() < deadline:
        job = request(token, "GET", f"/jobs/{request_id}")
        if job["status"] == "succeeded":
            aggregate = job["aggregate"]
            check_result(aggregate, task)
            if (
                job["job_id"] != request_id or job["task"] != task.name
                or aggregate["bundle_sha256"] != task.zip_sha256
            ):
                raise api.RunnerError("unexpected_fixed_f0_result")
            serialized = json.dumps(aggregate, indent=2, allow_nan=False) + "\n"
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("x", encoding="utf-8") as stream:
                stream.write(serialized)
            return {"job_id": request_id, "status": "succeeded", "saved": str(output)}
        if job["status"] != "running":
            raise api.RunnerError(job.get("error", "unexpected_job_status"))
        time.sleep(5)
    raise api.RunnerError("polling_deadline_exceeded")


def offer_receiver() -> None:
    """Offer only this installation file to the target LAN address, once."""
    source = Path(__file__).read_bytes()
    served = False

    class Installer(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(4)
            super().setup()

        def log_message(self, *_args) -> None:
            pass

        def do_GET(self) -> None:
            nonlocal served
            if self.client_address[0] != TARGET_IP or self.path != BOOTSTRAP_PATH:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(source)))
            self.end_headers()
            self.wfile.write(source)
            served = True

    with HTTPServer((CONTROLLER_IP, BOOTSTRAP_PORT), Installer) as server:
        server.timeout = 1
        print(json.dumps({
            "url": f"http://{CONTROLLER_IP}:{BOOTSTRAP_PORT}{BOOTSTRAP_PATH}",
            "sha256": hashlib.sha256(source).hexdigest(),
        }), flush=True)
        deadline = time.monotonic() + 900
        while not served and time.monotonic() < deadline:
            server.handle_request()
    if not served:
        raise api.RunnerError("installer_offer_expired")
    print("Installer delivered.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("offer-receiver")
    serve = commands.add_parser("serve")
    serve.add_argument("--train-csv", type=Path, required=True)
    serve.add_argument("--output", type=Path, required=True)
    send = commands.add_parser("submit")
    send.add_argument("--bundle", type=Path, required=True)
    send.add_argument("--request-id", required=True)
    health = commands.add_parser("health")
    receive = commands.add_parser("collect")
    receive.add_argument("--request-id", required=True)
    receive.add_argument("--output", type=Path, required=True)
    for command in (serve, send, health, receive):
        command.add_argument("--token-file", type=Path, required=True)
        command.add_argument("--task", choices=TASKS, default="sweep")
    args = parser.parse_args()
    if args.command == "offer-receiver":
        offer_receiver()
        return
    token = api.read_token(args.token_file)
    task = TASKS[args.task]
    if args.command != "serve":
        if args.command == "health":
            result = receiver_health(token, task)
        elif args.command == "submit":
            result = submit(token, args.bundle, args.request_id, task)
        else:
            result = collect(token, args.request_id, args.output, task)
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    train = args.train_csv.resolve(strict=True)
    output = args.output.resolve()
    if output.exists():
        raise api.RunnerError("output_already_exists")
    identity = api.host_info()
    if identity["machine_id"] != MACHINE or not identity["hardware_match"]:
        raise api.RunnerError("wrong_target_machine")
    health = api.preflight(Path(__file__).resolve().parent, train)
    check_target(health)
    jobs = FixedJob(health, train, output, task)
    with api.ApiServer(jobs, token) as server:
        server.RequestHandlerClass = Receiver
        print(f"F0 {args.task} receiver ready on {api.ADDRESS}:{api.PORT}.", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (api.RunnerError, OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as error:
        sys.exit(f"LAN transfer: {error}")
