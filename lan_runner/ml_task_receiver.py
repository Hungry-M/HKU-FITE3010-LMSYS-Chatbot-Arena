"""Run controller-signed ML development bundles over the existing SSH tunnel."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import re
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path, PureWindowsPath
from zipfile import BadZipFile, ZipFile

if __package__:
    from . import lan_ml_api as api
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import lan_ml_api as api

MACHINE = "9e26916a1df4b1d7f05df00de603507f52dfbe84cf6a09e9c2c7ab42dccd5bbc"
SIGNER = "fite3010-controller"
NAMESPACE = "fite3010-ml-tasks"
ALLOWED_SIGNER = (
    f'{SIGNER} namespaces="{NAMESPACE}" ssh-ed25519 '
    "AAAAC3NzaC1lZDI1NTE5AAAAIBpprt6AfmvAogLD0jHJjrxK85sHYlBZasrjasMnvO9a"
)
MAX_JSON = 65_536
MAX_ZIP = 16 * 1024 * 1024
TASK_NAME = re.compile(r"[A-Z][A-Z0-9_]{1,63}")
ZIP_COMPONENT = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def encode(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def check_target(report: dict) -> None:
    if (
        report.get("machine_id") != MACHINE
        or report.get("experiment_commit") != api.COMMIT
        or report.get("dataset_sha256") != api.DATA_SHA256
        or not all(report.get(name) is True for name in (
            "hardware_match", "dependencies_match", "dataset_match",
        ))
    ):
        raise api.RunnerError("target_preflight_failed")


def check_manifest(manifest: dict) -> None:
    if (
        not isinstance(manifest, dict)
        or manifest.keys() != {"schema", "revision", "scope", "machine_id", "tasks"}
        or type(manifest["schema"]) is not int or manifest["schema"] != 1
        or type(manifest["revision"]) is not int or not 0 < manifest["revision"] < 2**53
        or manifest["scope"] != "development" or manifest["machine_id"] != MACHINE
        or not isinstance(manifest["tasks"], dict) or len(manifest["tasks"]) > 64
    ):
        raise api.RunnerError("invalid_task_manifest")
    for name, spec in manifest["tasks"].items():
        if (
            not TASK_NAME.fullmatch(name) or not isinstance(spec, dict)
            or spec.keys() != {"sha256", "bytes", "entrypoint", "timeout_seconds", "pass_machine_id"}
            or not isinstance(spec["sha256"], str) or not api.MACHINE_ID.fullmatch(spec["sha256"])
            or type(spec["bytes"]) is not int or not 0 < spec["bytes"] <= MAX_ZIP
            or not isinstance(spec["entrypoint"], str)
            or not re.fullmatch(r"run_[a-z][a-z0-9_]{0,80}\.py", spec["entrypoint"])
            or type(spec["timeout_seconds"]) is not int or not 1 <= spec["timeout_seconds"] <= 7200
            or type(spec["pass_machine_id"]) is not bool
        ):
            raise api.RunnerError("invalid_task_specification")


def verify_envelope(envelope: dict) -> dict:
    if (
        not isinstance(envelope, dict) or envelope.keys() != {"manifest", "signature"}
        or not isinstance(envelope["signature"], str) or len(envelope["signature"]) > 2048
    ):
        raise api.RunnerError("invalid_manifest_envelope")
    manifest = envelope["manifest"]
    check_manifest(manifest)
    with tempfile.TemporaryDirectory(prefix="fite3010-manifest-") as temp:
        allowed = Path(temp) / "allowed_signers"
        signature = Path(temp) / "manifest.sig"
        allowed.write_bytes(ALLOWED_SIGNER.encode("ascii") + b"\n")
        signature.write_bytes(envelope["signature"].encode("ascii"))
        result = subprocess.run(
            ["ssh-keygen", "-Y", "verify", "-f", str(allowed), "-I", SIGNER,
             "-n", NAMESPACE, "-s", str(signature)],
            input=encode(manifest), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=8, check=False,
        )
    if result.returncode:
        raise api.RunnerError("manifest_signature_invalid")
    return manifest


def install_bundle(payload: bytes, folder: Path, entrypoint: str) -> None:
    with ZipFile(io.BytesIO(payload)) as bundle:
        members = [member for member in bundle.infolist() if not member.is_dir()]
        if len(bundle.infolist()) > 512 or sum(m.file_size for m in members) > 64 * 1024 * 1024:
            raise api.RunnerError("bundle_expansion_limit")
        names = set()
        for member in members:
            parts = member.filename.split("/")
            if (
                any(not ZIP_COMPONENT.fullmatch(p) or p.endswith(".")
                    or PureWindowsPath(p).is_reserved() for p in parts)
                or stat.S_ISLNK(member.external_attr >> 16)
                or member.filename.casefold() in names
            ):
                raise api.RunnerError("invalid_bundle_path")
            names.add(member.filename.casefold())
        if entrypoint not in {member.filename for member in members}:
            raise api.RunnerError("bundle_entrypoint_missing")
        for member in members:
            output = folder.joinpath(*member.filename.split("/"))
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as stream:
                stream.write(bundle.read(member))


def save(path: Path, value: dict) -> None:
    payload = encode(value) + b"\n"
    if len(payload) > MAX_JSON:
        raise api.RunnerError("aggregate_size_limit")
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        temp.write_bytes(payload)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Jobs:
    def __init__(self, identity: dict, train: Path, state: Path) -> None:
        self.identity = identity
        self.train = train
        self.state = state
        self.state.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.state / "ml_tasks.signed.json"
        self.manifest = (
            verify_envelope(json.loads(self.manifest_path.read_bytes()))
            if self.manifest_path.exists() else None
        )
        self.instance = uuid.uuid4().hex
        self.active = None
        self.lock = threading.Lock()

    @property
    def health(self) -> dict:
        return {
            **self.identity, "service": "signed_ml_tasks_v1", "training_enabled": True,
            "instance_id": self.instance, "manifest_revision": self.manifest["revision"] if self.manifest else 0,
            "tasks": self.manifest["tasks"] if self.manifest else {},
        }

    def set_manifest(self, envelope: dict) -> dict:
        manifest = verify_envelope(envelope)
        with self.lock:
            if self.manifest and manifest["revision"] <= self.manifest["revision"]:
                if manifest != self.manifest:
                    raise api.RunnerError("manifest_revision_not_newer")
            else:
                save(self.manifest_path, envelope)
                self.manifest = manifest
        return self.health

    def get(self, job_id: str) -> tuple[int, dict]:
        with self.lock:
            return self._get(job_id)

    def _get(self, job_id: str) -> tuple[int, dict]:
        path = self.state / f"{job_id}.json"
        if not path.is_file():
            return 404, {"error": "job_not_found"}
        job = json.loads(path.read_bytes())
        if job["status"] == "running" and job_id != self.active:
            return 200, {**job, "status": "failed", "error": "receiver_interrupted"}
        return 200, job

    def submit(self, job_id: str, name: str, payload: bytes) -> tuple[int, dict]:
        digest = hashlib.sha256(payload).hexdigest()
        with self.lock:
            status, job = self._get(job_id)
            if status == 200:
                if job["task"] != name or job["bundle_sha256"] != digest:
                    return 409, {"error": "request_id_conflict"}
                return 200, job
            spec = self.health["tasks"].get(name)
            if not spec or spec["bytes"] != len(payload) or spec["sha256"] != digest:
                return 400, {"error": "bundle_not_allowed"}
            if self.active:
                return 409, {"error": "worker_busy"}
            job = {
                "task": name, "job_id": job_id, "status": "running", "bundle_sha256": digest,
                "manifest_revision": self.manifest["revision"],
            }
            save(self.state / f"{job_id}.json", job)
            self.active = job_id
            threading.Thread(target=self.run, args=(job, spec, payload), name="ml-worker").start()
            return 202, job

    def run(self, job: dict, spec: dict, payload: bytes) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="fite3010-ml-job-") as temp:
                folder = Path(temp)
                install_bundle(payload, folder, spec["entrypoint"])
                result_path = folder / "aggregate.json"
                command = [
                    sys.executable, "-I", "-B", str(folder / spec["entrypoint"]),
                    "--train-csv", str(self.train), "--output", str(result_path),
                ]
                if spec["pass_machine_id"]:
                    command.extend(["--expected-machine-id", MACHINE])
                subprocess.run(
                    command, cwd=folder, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, shell=False, check=True, timeout=spec["timeout_seconds"],
                )
                with result_path.open("rb") as stream:
                    result = stream.read(MAX_JSON + 1)
                if len(result) > MAX_JSON:
                    raise api.RunnerError("aggregate_size_limit")
                aggregate = json.loads(result)
            check_target(aggregate)
            if aggregate.get("task") != job["task"] or not isinstance(
                aggregate.get("development_metrics"), dict,
            ):
                raise api.RunnerError("invalid_development_aggregate")
            fields = ("task", "elapsed_seconds", "development_metrics", "runner_sha256")
            returned = {**self.identity, **{name: aggregate[name] for name in fields}}
            finished = {**job, "status": "succeeded", "aggregate": returned}
            if len(encode(finished)) + 1 > MAX_JSON:
                raise api.RunnerError("aggregate_size_limit")
        except subprocess.TimeoutExpired:
            finished = {**job, "status": "failed", "error": "ml_job_timeout"}
        except (api.RunnerError, KeyError, OSError, TypeError, ValueError, RuntimeError,
                subprocess.SubprocessError, BadZipFile):
            finished = {**job, "status": "failed", "error": "ml_job_failed"}
        with self.lock:
            try:
                save(self.state / f"{job['job_id']}.json", finished)
            finally:
                self.active = None


class Receiver(api.Handler):
    def do_POST(self) -> None:
        if not self.authorized():
            return
        if self.path not in ("/manifest", "/jobs"):
            self.send_json(404, {"error": "not_found"})
            return
        sizes = self.headers.get_all("Content-Length", [])
        if (
            len(sizes) != 1 or not re.fullmatch(r"[1-9][0-9]{0,7}", sizes[0])
            or self.headers.get("Transfer-Encoding")
            or self.headers.get_all("X-Instance-ID") != [self.server.jobs.instance]
        ):
            self.send_json(400, {"error": "invalid_request_headers"})
            return
        count = int(sizes[0])
        limit = MAX_JSON if self.path == "/manifest" else MAX_ZIP
        if count > limit:
            self.send_json(413, {"error": "request_too_large"})
            return
        job_id = task = None
        if self.path == "/jobs":
            ids = self.headers.get_all("X-Request-ID", [])
            tasks = self.headers.get_all("X-ML-Task", [])
            if (
                self.headers.get_content_type() != "application/zip"
                or len(ids) != 1 or not api.JOB_ID.fullmatch(ids[0])
                or len(tasks) != 1 or not TASK_NAME.fullmatch(tasks[0])
            ):
                self.send_json(400, {"error": "invalid_job_headers"})
                return
            job_id, task = ids[0], tasks[0]
        elif self.headers.get_content_type() != "application/json":
            self.send_json(400, {"error": "expected_json_body"})
            return
        try:
            body = self.rfile.read(count)
            if len(body) != count:
                raise api.RunnerError("incomplete_request")
            if self.path == "/manifest":
                self.send_json(200, self.server.jobs.set_manifest(json.loads(body)))
            else:
                self.send_json(*self.server.jobs.submit(job_id, task, body))
        except TimeoutError:
            self.send_json(408, {"error": "transfer_timeout"})
        except (api.RunnerError, ValueError, TypeError):
            self.send_json(400, {"error": "manifest_or_request_rejected"})
        except (OSError, subprocess.SubprocessError):
            self.send_json(500, {"error": "receiver_state_or_verifier_failed"})


def request(token: str, method: str, path: str, body=None, **headers) -> dict:
    conn = http.client.HTTPConnection(api.ADDRESS, api.PORT, timeout=20)
    try:
        conn.request(method, path, body, {"Authorization": f"Bearer {token}", **headers})
        response = conn.getresponse()
        raw = response.read(MAX_JSON + 1)
        if len(raw) > MAX_JSON:
            raise api.RunnerError("response_too_large")
        result = json.loads(raw)
        if response.status >= 400:
            raise api.RunnerError(f"HTTP {response.status}: {result.get('error', 'request_failed')}")
        return result
    finally:
        conn.close()


def health(token: str) -> dict:
    result = request(token, "GET", "/health")
    check_target(result)
    if (
        result.get("service") != "signed_ml_tasks_v1"
        or result.get("training_enabled") is not True
        or not api.JOB_ID.fullmatch(str(result.get("instance_id", "")))
    ):
        raise api.RunnerError("signed_ml_receiver_not_ready")
    return result


def push_manifest(token: str, manifest_path: Path, key: Path) -> dict:
    current = health(token)
    manifest = json.loads(manifest_path.read_bytes())
    check_manifest(manifest)
    signed = subprocess.run(
        ["ssh-keygen", "-Y", "sign", "-f", str(key), "-n", NAMESPACE],
        input=encode(manifest), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        check=True, timeout=15,
    )
    envelope = {"manifest": manifest, "signature": signed.stdout.decode("ascii")}
    result = request(
        token, "POST", "/manifest", encode(envelope),
        **{"Content-Type": "application/json", "X-Instance-ID": current["instance_id"]},
    )
    if result["manifest_revision"] != manifest["revision"] or result["tasks"] != manifest["tasks"]:
        raise api.RunnerError("manifest_receipt_mismatch")
    return result


def submit(token: str, task: str, bundle: Path, job_id: str) -> dict:
    if not api.JOB_ID.fullmatch(job_id):
        raise api.RunnerError("invalid_job_id")
    current = health(token)
    spec = current["tasks"].get(task)
    if not spec:
        raise api.RunnerError("task_not_in_installed_manifest")
    with bundle.open("rb") as stream:
        payload = stream.read(MAX_ZIP + 1)
    if len(payload) != spec["bytes"] or hashlib.sha256(payload).hexdigest() != spec["sha256"]:
        raise api.RunnerError("local_bundle_hash_mismatch")
    return request(
        token, "POST", "/jobs", payload,
        **{"Content-Type": "application/zip", "X-Instance-ID": current["instance_id"],
           "X-Request-ID": job_id, "X-ML-Task": task},
    )


def collect(
    token: str, job_id: str, task: str, bundle_sha256: str, output: Path, *, wait: bool = True,
) -> dict:
    if not api.JOB_ID.fullmatch(job_id) or not api.MACHINE_ID.fullmatch(bundle_sha256):
        raise api.RunnerError("invalid_job_id_or_digest")
    if output.suffix.lower() != ".json" or output.exists():
        raise api.RunnerError("output_must_be_a_new_json_file")
    health(token)
    deadline = time.monotonic() + 7230
    while time.monotonic() < deadline:
        job = request(token, "GET", f"/jobs/{job_id}")
        if (job.get("job_id"), job.get("task"), job.get("bundle_sha256")) != (
            job_id, task, bundle_sha256,
        ):
            raise api.RunnerError("job_receipt_mismatch")
        if job["status"] == "succeeded":
            aggregate = job["aggregate"]
            check_target(aggregate)
            if aggregate.get("task") != task:
                raise api.RunnerError("aggregate_task_mismatch")
            output.parent.mkdir(parents=True, exist_ok=True)
            with output.open("xb") as stream:
                stream.write(encode(job) + b"\n")
            return {"job_id": job_id, "status": "succeeded", "saved": str(output)}
        if job["status"] != "running":
            raise api.RunnerError(job.get("error", "unexpected_job_status"))
        if not wait:
            return job
        time.sleep(3)
    raise api.RunnerError("polling_deadline_exceeded")


def offer() -> None:
    """Serve the one-time receiver installation file to the target only."""
    source = Path(__file__).read_bytes()
    route = "/fite3010/ml_task_receiver.py"
    delivered = False

    class Installer(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(4)
            super().setup()

        def log_message(self, *_args) -> None:
            pass

        def do_GET(self) -> None:
            nonlocal delivered
            if self.client_address[0] != "192.168.5.6" or self.path != route:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(source)))
            self.end_headers()
            self.wfile.write(source)
            delivered = True

    with HTTPServer(("192.168.5.171", 18765), Installer) as server:
        server.timeout = 1
        print(json.dumps({
            "url": f"http://192.168.5.171:18765{route}", "sha256": hashlib.sha256(source).hexdigest(),
        }), flush=True)
        deadline = time.monotonic() + 900
        while not delivered and time.monotonic() < deadline:
            server.handle_request()
    if not delivered:
        raise api.RunnerError("installer_offer_expired")
    print("Installer delivered.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("offer-receiver")
    probe = commands.add_parser("health")
    serve = commands.add_parser("serve")
    serve.add_argument("--train-csv", required=True, type=Path)
    serve.add_argument("--state-dir", required=True, type=Path)
    publish = commands.add_parser("push-manifest")
    publish.add_argument("--manifest", required=True, type=Path)
    publish.add_argument("--signing-key", required=True, type=Path)
    send = commands.add_parser("submit")
    send.add_argument("--bundle", required=True, type=Path)
    receive = commands.add_parser("collect")
    receive.add_argument("--output", required=True, type=Path)
    receive.add_argument("--bundle-sha256", required=True)
    for cmd in (send, receive):
        cmd.add_argument("--task", required=True)
        cmd.add_argument("--request-id", required=True)
    for cmd in (probe, serve, publish, send, receive):
        cmd.add_argument("--token-file", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "offer-receiver":
        offer()
        return
    token = api.read_token(args.token_file)
    if args.command == "serve":
        if not api.host_info()["hardware_match"]:
            raise api.RunnerError("wrong_target_machine")
        train = args.train_csv.resolve(strict=True)
        identity = api.preflight(Path(__file__).resolve().parent, train)
        check_target(identity)
        jobs = Jobs(identity, train, args.state_dir.resolve())
        with api.ApiServer(jobs, token) as server:
            server.RequestHandlerClass = Receiver
            print(f"ML task receiver ready on {api.ADDRESS}:{api.PORT}.", flush=True)
            server.serve_forever()
        return
    if args.command == "health":
        result = health(token)
    elif args.command == "push-manifest":
        result = push_manifest(token, args.manifest, args.signing_key)
    elif args.command == "submit":
        result = submit(token, args.task, args.bundle, args.request_id)
    else:
        result = collect(token, args.request_id, args.task, args.bundle_sha256, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (api.RunnerError, OSError, ValueError, KeyError, TypeError,
            http.client.HTTPException, subprocess.SubprocessError) as error:
        sys.exit(f"ML task receiver: {error}")
