"""Loopback-only API for one fixed LMSYS E1 F0 run over an SSH tunnel."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.client
import json
import math
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ADDRESS = "127.0.0.1"
PORT = 8765
COMMIT = "9699bc6680f7c4b4d4fef2d1788e0f743238da8b"
DATA_SHA256 = "0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2"
PACKAGES = {
    "numpy": "1.26.4", "pandas": "2.2.3", "scipy": "1.15.3",
    "scikit-learn": "1.5.2", "lightgbm": "4.6.0",
}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{43,128}")
JOB_ID = re.compile(r"[0-9a-f]{32}")
MACHINE_ID = re.compile(r"[0-9a-f]{64}")
REFERENCE_LOSS = 1.035162095949214
LOSS_TOLERANCE = 1e-5
MAX_BODY_BYTES = 2048


class RunnerError(Exception):
    """A message safe to return without command, file, or data contents."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(root: Path) -> None:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["experiment_commit"] != COMMIT:
        raise RunnerError("unexpected_experiment_commit")
    runtime = root / "runtime"
    files = {p.relative_to(runtime).as_posix(): p for p in runtime.rglob("*") if p.is_file()}
    if files.keys() != manifest["runtime_sha256"].keys():
        raise RunnerError("runtime_file_list_mismatch")
    for name, path in files.items():
        if path.is_symlink() or sha256(path) != manifest["runtime_sha256"][name]:
            raise RunnerError("runtime_integrity_failed")


def nvidia_gpus() -> list[str]:
    executable = shutil.which("nvidia-smi.exe")
    if executable is None:
        return []
    try:
        completed = subprocess.run(
            [executable, "--query-gpu=name", "--format=csv,noheader"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", errors="replace", check=True, timeout=8,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in completed.stdout.splitlines() if line.strip()]


def host_info() -> dict:
    cpu = platform.processor()
    machine_id, build, workstation, gpus = None, None, False, []
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
            access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as key:
            guid = winreg.QueryValueEx(key, "MachineGuid")[0]
        if guid:
            machine_id = hashlib.sha256(f"fite3010-lan-ml-v1\0{guid}".encode()).hexdigest()
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion",
            access=winreg.KEY_READ | winreg.KEY_WOW64_64KEY,
        ) as key:
            build = int(winreg.QueryValueEx(key, "CurrentBuildNumber")[0])
        workstation = sys.getwindowsversion().product_type == 1
        gpus = nvidia_gpus()

    matched = bool(
        machine_id and workstation and build >= 22000
        and re.search(r"\bi9-13980HX\b", cpu, re.IGNORECASE)
        and any(re.search(r"\bRTX 4060 Laptop GPU\b", name, re.IGNORECASE) for name in gpus)
    )
    return {
        "machine_id": machine_id, "cpu": cpu, "gpus": gpus, "windows_build": build,
        "windows_workstation": workstation, "hardware_match": matched,
    }


def preflight(root: Path, train_csv: Path | None) -> dict:
    verify_bundle(root)
    installed = {}
    for package in PACKAGES:
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            installed[package] = None
    dataset_hash = sha256(train_csv) if train_csv is not None else None
    return {
        **host_info(), "experiment_commit": COMMIT,
        "python": platform.python_version(), "packages": installed,
        "dependencies_match": installed == PACKAGES and sys.maxsize > 2**32
        and (3, 10) <= sys.version_info[:2] <= (3, 12),
        "dataset_sha256": dataset_hash, "dataset_match": dataset_hash == DATA_SHA256,
        "expected_dataset_sha256": DATA_SHA256,
    }


def project_result(report: dict, elapsed: float) -> dict:
    metrics = report["development_metrics"]
    if (
        report["stage"] != "E1" or report["input_sha256"] != DATA_SHA256
        or metrics["fold"] != 0 or metrics["fit_rows"] != 30483
        or metrics["validation_rows"] != 15439 or metrics["feature_count"] != 80
    ):
        raise RunnerError("unexpected_experiment_result")
    result = {name: metrics[name] for name in (
        "fold", "fit_rows", "validation_rows", "feature_count",
        "log_loss", "accuracy", "feature_seconds", "fit_seconds", "predict_seconds",
    )}
    if not all(type(value) in (int, float) and math.isfinite(value) for value in result.values()):
        raise RunnerError("invalid_aggregate_metrics")
    if (
        result["log_loss"] < 0 or not 0 <= result["accuracy"] <= 1
        or any(result[name] < 0 for name in ("feature_seconds", "fit_seconds", "predict_seconds"))
    ):
        raise RunnerError("invalid_aggregate_metrics")
    difference = abs(result["log_loss"] - REFERENCE_LOSS)
    return {
        **result, "elapsed_seconds": elapsed, "reference_log_loss": REFERENCE_LOSS,
        "absolute_log_loss_difference": difference, "reference_tolerance": LOSS_TOLERANCE,
        "reproduced_reference": difference <= LOSS_TOLERANCE,
    }


def run_e1(root: Path, train_csv: Path) -> dict:
    verify_bundle(root)
    if sha256(train_csv) != DATA_SHA256:
        raise RunnerError("dataset_changed_before_training")
    runtime = root / "runtime"
    env_keys = {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LOCALAPPDATA", "USERPROFILE"}
    env = {key: value for key, value in os.environ.items() if key.upper() in env_keys}
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    with tempfile.TemporaryDirectory(prefix="fite3010-e1-") as folder:
        output = Path(folder) / "aggregate.json"
        started = time.perf_counter()
        try:
            subprocess.run(
                [
                    sys.executable, "-I", "-B", str(runtime / "scripts" / "run_ml_development.py"),
                    "E1", "--train-csv", str(train_csv), "--output", str(output),
                ],
                cwd=runtime, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, shell=False, check=True, timeout=900,
            )
        except subprocess.TimeoutExpired:
            raise RunnerError("training_timeout") from None
        except (OSError, subprocess.CalledProcessError):
            raise RunnerError("training_process_failed") from None
        report = json.loads(output.read_text(encoding="utf-8"))
        return project_result(report, time.perf_counter() - started)


class Jobs:
    """One E1 run per armed process, with idempotent request replay."""

    def __init__(self, health: dict, enabled: bool, work) -> None:
        self.health = {**health, "training_enabled": enabled, "instance_id": uuid.uuid4().hex}
        self.work = work
        self.lock = threading.Lock()
        self.job: dict | None = None

    def submit(self, request: dict) -> tuple[int, dict]:
        expected = {
            "task": "E1_F0", "instance_id": self.health["instance_id"],
            "expected_machine_id": self.health["machine_id"],
            "expected_commit": COMMIT, "expected_dataset_sha256": DATA_SHA256,
        }
        if (
            request.keys() != {*expected, "request_id"}
            or any(type(request[key]) is not str for key in request)
            or not JOB_ID.fullmatch(request["request_id"])
        ):
            return 400, {"error": "invalid_fixed_job_request"}
        if not self.health["training_enabled"]:
            return 403, {"error": "target_is_probe_only"}
        if any(request[key] != value for key, value in expected.items()):
            return 409, {"error": "machine_bundle_or_instance_mismatch"}

        with self.lock:
            request_id = request["request_id"]
            if self.job is not None:
                if self.job["job_id"] == request_id:
                    return 200, self.job.copy()
                return 409, {"error": "one_job_per_armed_instance"}
            self.job = {"job_id": request_id, "task": "E1_F0", "status": "running"}
            thread = threading.Thread(target=self._run, name="e1-f0")
            thread.start()
            return 202, self.job.copy()

    def _run(self) -> None:
        try:
            result = {"status": "succeeded", "aggregate": self.work()}
        except RunnerError as error:
            result = {"status": "failed", "error": str(error)}
        except Exception:
            result = {"status": "failed", "error": "runner_failed"}
        with self.lock:
            self.job.update(result)

    def get(self, job_id: str) -> tuple[int, dict]:
        with self.lock:
            if self.job is not None and self.job["job_id"] == job_id:
                return 200, self.job.copy()
        return 404, {"error": "job_not_found"}


class Handler(BaseHTTPRequestHandler):
    server_version = "FITE3010-LAN"
    sys_version = ""

    def setup(self) -> None:
        self.request.settimeout(4)
        super().setup()

    def log_message(self, *_args) -> None:
        pass

    def send_json(self, status: int, value: dict) -> None:
        body = json.dumps(value, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Connection", "close")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self) -> bool:
        headers = self.headers.get_all("Authorization", [])
        if self.headers.get_all("Host") != [f"{ADDRESS}:{self.server.server_port}"]:
            self.send_json(400, {"error": "invalid_host"})
        elif len(headers) != 1 or not hmac.compare_digest(
            headers[0].encode("utf-8"), self.server.authorization,
        ):
            self.send_json(401, {"error": "unauthorized"})
        else:
            return True
        return False

    def do_GET(self) -> None:
        if not self.authorized():
            return
        if self.path == "/health":
            self.send_json(200, self.server.jobs.health)
        elif self.path.startswith("/jobs/") and JOB_ID.fullmatch(self.path[6:]):
            self.send_json(*self.server.jobs.get(self.path[6:]))
        else:
            self.send_json(404, {"error": "not_found"})

    def do_POST(self) -> None:
        if not self.authorized():
            return
        if self.path != "/jobs":
            self.send_json(404, {"error": "not_found"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or self.headers.get_content_type() != "application/json":
            self.send_json(400, {"error": "expected_json_body"})
            return
        if len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,4}", lengths[0]):
            self.send_json(400, {"error": "invalid_content_length"})
            return
        length = int(lengths[0])
        if not 0 < length <= MAX_BODY_BYTES:
            self.send_json(413, {"error": "body_too_large"})
            return
        try:
            request = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, TimeoutError):
            request = None
        if not isinstance(request, dict):
            self.send_json(400, {"error": "expected_json_object"})
            return
        self.send_json(*self.server.jobs.submit(request))


class ApiServer(HTTPServer):
    def __init__(self, jobs: Jobs, token: str, port: int = PORT) -> None:
        self.jobs = jobs
        self.authorization = f"Bearer {token}".encode("ascii")
        super().__init__((ADDRESS, port), Handler)


def read_token(path: Path) -> str:
    token = path.read_text(encoding="ascii").strip()
    if not TOKEN_PATTERN.fullmatch(token):
        raise RunnerError("invalid_token_file")
    return token


def armed(probe: dict, requested: bool, expected_id: str | None) -> bool:
    if not requested:
        if expected_id is not None:
            raise RunnerError("expected_machine_id_requires_enable_e1")
        return False
    if (
        expected_id is None or not MACHINE_ID.fullmatch(expected_id)
        or probe["machine_id"] != expected_id
        or not all(probe[name] for name in ("hardware_match", "dependencies_match", "dataset_match"))
    ):
        raise RunnerError("target_preflight_or_machine_id_did_not_match")
    return True


def api_request(token: str, method: str, path: str, body: dict | None = None) -> dict:
    connection = http.client.HTTPConnection(ADDRESS, PORT, timeout=8)
    try:
        connection.request(
            method, path, None if body is None else json.dumps(body).encode("ascii"),
            {"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        result = json.loads(response.read(8192))
        if response.status >= 400:
            raise RunnerError(f"HTTP {response.status}: {result.get('error', 'request_failed')}")
        return result
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("new-token").add_argument("--output", type=Path, required=True)
    for name in ("probe", "serve"):
        command = commands.add_parser(name)
        command.add_argument("--train-csv", type=Path)
        if name == "serve":
            command.add_argument("--token-file", type=Path, required=True)
            command.add_argument("--enable-e1", action="store_true")
            command.add_argument("--expected-machine-id")
    for name in ("health", "submit", "status"):
        command = commands.add_parser(name)
        command.add_argument("--token-file", type=Path, required=True)
        if name == "submit":
            command.add_argument("--expected-machine-id", required=True)
            command.add_argument("--request-id", required=True)
        if name == "status":
            command.add_argument("--job-id", required=True)
    args = parser.parse_args()

    if args.command == "new-token":
        with args.output.open("x", encoding="ascii") as stream:
            stream.write(secrets.token_urlsafe(32) + "\n")
        return
    if args.command in ("probe", "serve"):
        train_csv = args.train_csv.resolve(strict=True) if args.train_csv is not None else None
        probe = preflight(ROOT, train_csv)
        if args.command == "probe":
            result = probe
        else:
            enabled = armed(probe, args.enable_e1, args.expected_machine_id)
            jobs = Jobs(probe, enabled, lambda: run_e1(ROOT, train_csv))
            with ApiServer(jobs, read_token(args.token_file)) as server:
                print(f"Listening on {ADDRESS}:{PORT}. E1 enabled: {enabled}.", flush=True)
                server.serve_forever()
            return
    else:
        token = read_token(args.token_file)
        if args.command == "health":
            result = api_request(token, "GET", "/health")
        elif args.command == "status":
            if not JOB_ID.fullmatch(args.job_id):
                raise RunnerError("invalid_job_id")
            result = api_request(token, "GET", f"/jobs/{args.job_id}")
        else:
            health = api_request(token, "GET", "/health")
            if (
                not MACHINE_ID.fullmatch(args.expected_machine_id)
                or not JOB_ID.fullmatch(args.request_id)
                or health["machine_id"] != args.expected_machine_id
                or health["experiment_commit"] != COMMIT
                or health["dataset_sha256"] != DATA_SHA256
                or not all(health[name] for name in ("hardware_match", "dependencies_match", "training_enabled"))
            ):
                raise RunnerError("remote_preflight_failed")
            result = api_request(token, "POST", "/jobs", {
                "task": "E1_F0", "instance_id": health["instance_id"],
                "expected_machine_id": args.expected_machine_id, "expected_commit": COMMIT,
                "expected_dataset_sha256": DATA_SHA256, "request_id": args.request_id,
            })
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RunnerError, OSError, http.client.HTTPException, ValueError, KeyError) as error:
        sys.exit(f"LAN runner: {error}")
