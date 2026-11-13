"""Build a data-free Windows runner ZIP from the fixed E1 Git revision."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from lan_ml_api import COMMIT, sha256

SERVICE = Path(__file__).resolve().parent
RUNTIME_PATHS = (
    "src/arena", "configs/ml_v1.json", "scripts/run_ml_development.py",
    "scripts/train_lgbm_baseline.py", "scripts/prepare_data.py",
)
SERVICE_FILES = (
    "lan_ml_api.py", "requirements-e1.txt", "START-HERE.zh.md",
    "TARGET-AGENT.zh.md", "sshd_config.template",
)


def build(
    output: Path, *, include_f0_sweep: bool = False, include_length_control: bool = False,
    include_char_ablation: bool = False, char_fold: int = 0,
) -> str:
    if char_fold not in (0, 1, 2) or (char_fold and not include_char_ablation):
        raise ValueError("a character ablation fold requires --include-char-ablation")
    snapshot = subprocess.run(
        ["git", "archive", "--format=zip", COMMIT, *RUNTIME_PATHS],
        cwd=SERVICE.parent, check=True, stdout=subprocess.PIPE,
    ).stdout
    with ZipFile(io.BytesIO(snapshot)) as source:
        runtime = {item.filename: source.read(item) for item in source.infolist() if not item.is_dir()}
    if include_char_ablation:
        runtime["configs/char_ablation_fold.json"] = (json.dumps({"fold": char_fold}) + "\n").encode("ascii")
    manifest = {
        "experiment_commit": COMMIT,
        "runtime_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in runtime.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as bundle:
        def write(name: str, data: bytes) -> None:
            bundle.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)

        extra = ("run_lgbm_f0_sweep.py", "F0-SWEEP.zh.md") if include_f0_sweep else ()
        if include_length_control:
            extra += ("run_lgbm_length_control.py", "F0-LENGTH.zh.md")
        if include_char_ablation:
            extra += ("run_tfidf_char_ablation.py",)
        for name in (*SERVICE_FILES, *extra):
            write(name, (SERVICE / name).read_bytes())
        for name, data in runtime.items():
            write(f"runtime/{name}", data)
        write("manifest.json", (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))
    digest = sha256(output)
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{digest}  {output.name}\n", encoding="ascii",
    )
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-f0-sweep", action="store_true")
    parser.add_argument("--include-length-control", action="store_true")
    parser.add_argument("--include-char-ablation", action="store_true")
    parser.add_argument("--char-fold", type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    print(build(
        args.output, include_f0_sweep=args.include_f0_sweep,
        include_length_control=args.include_length_control,
        include_char_ablation=args.include_char_ablation,
        char_fold=args.char_fold,
    ))
