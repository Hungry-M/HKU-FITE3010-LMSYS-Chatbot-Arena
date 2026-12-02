"""Open the project's LAN SSH tunnel and run signed ML receiver commands."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from . import ml_task_receiver as receiver
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import ml_task_receiver as receiver


SOURCE_IP = "192.168.5.171"
TARGET_IP = "192.168.5.6"
TARGET_PORT = 22222
TARGET_USER = "fite3010tunnel"
CONNECT_TIMEOUT = 6
SSH_DIR = Path(os.environ.get("TEMP") or tempfile.gettempdir()) / "FITE3010-lan-e1-controller"
MANIFEST = Path(__file__).resolve().with_name("ml_tasks.json")


def check_connection() -> dict:
    with socket.create_connection(
        (TARGET_IP, TARGET_PORT), timeout=CONNECT_TIMEOUT, source_address=(SOURCE_IP, 0),
    ) as connection:
        return {"source": connection.getsockname()[0], "target": f"{TARGET_IP}:{TARGET_PORT}",
                "tcp": "connected"}


def ssh_arguments(key: Path, known_hosts: Path) -> list[str]:
    loopback = f"{receiver.api.ADDRESS}:{receiver.api.PORT}"
    return [
        "ssh.exe", "-F", "none", "-4", "-N", "-T",
        "-b", SOURCE_IP, "-p", str(TARGET_PORT), "-i", str(key),
        "-o", f'UserKnownHostsFile="{known_hosts.as_posix()}"',
        "-o", "GlobalKnownHostsFile=none",
        "-o", "StrictHostKeyChecking=yes", "-o", "HostKeyAlgorithms=ssh-ed25519",
        "-o", "UpdateHostKeys=no", "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
        "-o", "PreferredAuthentications=publickey", "-o", "ForwardAgent=no",
        "-o", "ExitOnForwardFailure=yes", "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
        "-o", "ServerAliveInterval=30", "-L", f"{loopback}:{loopback}",
        f"{TARGET_USER}@{TARGET_IP}",
    ]


def owns_listener(pid: int) -> bool:
    """Verify the listener belongs to our SSH child before sending the API token."""
    endpoint = f"{receiver.api.ADDRESS}:{receiver.api.PORT}"
    rows = subprocess.check_output(["netstat.exe", "-ano", "-p", "TCP"], timeout=3)
    for row in rows.splitlines():
        fields = row.split()
        if (
            len(fields) == 5
            and fields[:3] == [b"TCP", endpoint.encode("ascii"), b"0.0.0.0:0"]
            and fields[-1] == str(pid).encode("ascii")
        ):
            return True
    return False


@contextmanager
def tunnel(key: Path, known_hosts: Path):
    for path in (key, known_hosts):
        if not path.is_file():
            raise FileNotFoundError(f"missing SSH credential file: {path}")
    with tempfile.TemporaryFile() as ssh_errors, subprocess.Popen(
        ssh_arguments(key, known_hosts), stdin=subprocess.DEVNULL, stderr=ssh_errors,
    ) as ssh:
        try:
            deadline = time.monotonic() + CONNECT_TIMEOUT + 4
            while time.monotonic() < deadline and ssh.poll() is None:
                if owns_listener(ssh.pid) and ssh.poll() is None:
                    yield
                    return
                time.sleep(0.2)
            ssh_errors.seek(0)
            detail = ssh_errors.read(4096).decode("utf-8", errors="replace").strip()
            raise receiver.api.RunnerError(detail or "SSH exited or did not open the loopback listener")
        finally:
            if ssh.poll() is None:
                ssh.terminate()
                try:
                    ssh.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    ssh.kill()
                    ssh.wait()


def bundle_digest(path: Path) -> str:
    with path.open("rb") as stream:
        payload = stream.read(receiver.MAX_ZIP + 1)
    if len(payload) > receiver.MAX_ZIP:
        raise receiver.api.RunnerError("bundle_size_limit")
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--identity-file", type=Path, default=SSH_DIR / "controller_ed25519")
    parser.add_argument("--known-hosts", type=Path,
                        default=SSH_DIR / "target_192.168.5.6_22222_known_hosts")
    parser.add_argument("--token-file", type=Path, default=SSH_DIR / "api.token")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="test the LAN TCP connection without SSH credentials")
    commands.add_parser("health", help="verify the receiver through SSH")
    publish = commands.add_parser("publish", help="sign and publish a task manifest")
    publish.add_argument("--manifest", type=Path, default=MANIFEST)
    submit = commands.add_parser("submit", help="submit a signed task and return its receipt")
    run = commands.add_parser("run", help="submit a signed task and collect its result")
    for command in (submit, run):
        command.add_argument("--bundle", type=Path, required=True)
    collect = commands.add_parser("collect", help="collect an existing job by request ID")
    collect.add_argument("--no-wait", action="store_true", help="return the current status if still running")
    digest_source = collect.add_mutually_exclusive_group(required=True)
    digest_source.add_argument("--bundle", type=Path)
    digest_source.add_argument("--bundle-sha256")
    for command in (run, collect):
        command.add_argument("--output", type=Path, required=True)
    for command in (submit, run, collect):
        command.add_argument("--task", required=True)
        command.add_argument("--request-id", required=command is collect)
    args = parser.parse_args()

    try:
        if args.command == "check":
            result = check_connection()
        else:
            needs_result = args.command in {"run", "collect"}
            if needs_result and (args.output.suffix.lower() != ".json" or args.output.exists()):
                raise receiver.api.RunnerError("output_must_be_a_new_json_file")
            token = receiver.api.read_token(args.token_file)
            key = args.identity_file.resolve()
            with tunnel(key, args.known_hosts.resolve()):
                if args.command == "health":
                    result = receiver.health(token)
                elif args.command == "publish":
                    result = receiver.push_manifest(token, args.manifest, key)
                elif args.command == "collect":
                    digest = bundle_digest(args.bundle) if args.bundle else args.bundle_sha256
                    result = receiver.collect(
                        token, args.request_id, args.task, digest, args.output, wait=not args.no_wait,
                    )
                else:
                    job_id = args.request_id or uuid.uuid4().hex
                    print(f"request_id={job_id}", file=sys.stderr, flush=True)
                    result = receiver.submit(token, args.task, args.bundle, job_id)
                    if args.command == "run":
                        result = receiver.collect(
                            token, job_id, args.task, result["bundle_sha256"], args.output,
                        )
    except (OSError, subprocess.SubprocessError, receiver.api.RunnerError, ValueError) as exc:
        print(f"{args.command}: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
