"""Build the data-free signed task input for the weighted offline notebook check."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lan_runner.lan_ml_api import COMMIT
from lan_runner.ml_task_receiver import check_manifest
from lan_runner.run_e1_char_svd_weighted_notebook_check import TASK

ENTRYPOINT = "run_e1_char_svd_weighted_notebook_check.py"
FILES = ("configs/ml_v1_m4.json", "configs/ml_v1_e1_char_weighted.json",
         "notebooks/submit_e1_arena140k_char_svd_weighted.ipynb")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--revision", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.base_manifest.read_bytes())
    check_manifest(manifest)
    if args.revision <= manifest["revision"] or args.output.exists() or args.manifest.exists():
        parser.error("choose a new revision and new output paths")
    runtime = {name: (ROOT / name).read_bytes() for name in FILES}
    runtime_sha256 = {name: sha256(contents).hexdigest() for name, contents in runtime.items()}
    internal = {"experiment_commit": COMMIT, "runtime_sha256": runtime_sha256}
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as bundle:
        for name, contents in runtime.items():
            bundle.writestr(f"runtime/{name}", contents)
        for name in ("lan_ml_api.py", ENTRYPOINT):
            bundle.write(ROOT / "lan_runner" / name, name)
        bundle.writestr("manifest.json", json.dumps(internal))
    manifest["revision"] = args.revision
    manifest["tasks"][TASK] = {
        "sha256": sha256(args.output.read_bytes()).hexdigest(), "bytes": args.output.stat().st_size,
        "entrypoint": ENTRYPOINT, "timeout_seconds": 7200, "pass_machine_id": True,
    }
    check_manifest(manifest)
    with args.manifest.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["tasks"][TASK]))


if __name__ == "__main__":
    main()
