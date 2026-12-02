"""Ship the experiment and time assignments through the signed task receiver."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from lan_runner.lan_ml_api import COMMIT
from lan_runner.ml_task_receiver import check_manifest
from lan_runner.run_e1_char_svd import TASK
from scripts.compare_e1_char_svd import prepare_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arena-dir", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--revision", type=int, required=True)
    parser.add_argument("--fold", type=int, choices=(0, 1, 2), action="append", help="Repeat for selected folds; default all")
    parser.add_argument("--profile-workers", action="store_true", help="Build the independent-worker benchmark instead")
    args = parser.parse_args()
    if args.output.exists() or args.manifest.exists():
        parser.error("choose new output paths")

    with TemporaryDirectory() as temp:
        assignments = Path(temp) / "time-assignments.npy"
        records = prepare_evaluation(args.arena_dir, args.prepared, assignments)
        del records["partition"]
        if args.fold:
            records["folds"] = [record for record in records["folds"] if record["fold"] in args.fold]
        runtime = {
            "time-assignments.npy": assignments.read_bytes(),
            "char_svd_references.json": json.dumps(records).encode("ascii"),
        }
    sources = [
        *sorted((ROOT / "src/arena").glob("*.py")),
        *(ROOT / "scripts" / name for name in (
            "compare_e1_char_svd.py", "compare_arena140k_time.py", "prepare_arena_releases.py",
            "prepare_data.py", "run_ml_development.py", "train_lgbm_baseline.py", "arena_char_workers.py",
        )),
        ROOT / "lan_runner/run_tfidf_char_ablation.py", ROOT / "lan_runner/lan_ml_api.py",
        ROOT / "configs/ml_v1.json",
    ]
    runtime.update({path.relative_to(ROOT).as_posix(): path.read_bytes() for path in sources})
    internal = {"experiment_commit": COMMIT, "runtime_sha256": {
        name: hashlib.sha256(body).hexdigest() for name, body in runtime.items()
    }}
    entrypoint = "run_e1_char_worker_profile.py" if args.profile_workers else "run_e1_char_svd.py"
    task = "E1_CHAR_WORKER_PROFILE" if args.profile_workers else TASK
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as bundle:
        for name, data in runtime.items():
            bundle.writestr(f"runtime/{name}", data)
        bundle.write(ROOT / "lan_runner/lan_ml_api.py", "lan_ml_api.py")
        bundle.write(ROOT / "lan_runner" / entrypoint, entrypoint)
        bundle.writestr("manifest.json", json.dumps(internal))

    manifest = json.loads((ROOT / "lan_runner/ml_tasks.json").read_bytes())
    if args.revision <= manifest["revision"]:
        parser.error("the new revision must exceed the base manifest")
    manifest["revision"] = args.revision
    manifest["tasks"][task] = {"sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                               "bytes": args.output.stat().st_size, "entrypoint": entrypoint,
                               "timeout_seconds": 7200, "pass_machine_id": True}
    check_manifest(manifest)
    with args.manifest.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print(json.dumps(manifest["tasks"][task], indent=2))


if __name__ == "__main__":
    main()
