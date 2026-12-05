"""Package the locked ReAct comparison into a private Kaggle dual-T4 notebook."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

from build_agent_kaggle_notebook import ROOT, SETUP as AGENT_SETUP

SHARED_SETUP = AGENT_SETUP.partition('runner = [')[0].replace(
    'if not 1 <= len(devices) <= 2', 'if len(devices) != 2'
).replace("qwen-agent", "react-f0").replace("policy-lock.json", "lock.json").replace(
    '"scikit-learn==1.5.2"', '"scikit-learn==1.5.2", "lightgbm==4.6.0"'
)

WORKERS = '''
runner = [sys.executable, str(work / "scripts/run_react_f0.py")]
common = ["--train", str(train), "--out", str(out), "--adapter", str(adapter),
          "--snapshot", str(model)]

def invoke(stage, *options):
    subprocess.run(runner + [stage] + common + list(options), env=env, check=True)

def run_shards(stage):
    children = [subprocess.Popen(
        runner + [stage] + common + ["--shards", "2", "--shard", str(i)],
        env={**env, "CUDA_VISIBLE_DEVICES": str(i)},
    ) for i in range(2)]
    try:
        codes = [child.wait() for child in children]
        if any(codes):
            raise RuntimeError(f"GPU workers returned {codes}. Preserve the SQLite checkpoints.")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait()

invoke("smoke")
'''

COMPLETE = '''
run_shards("first")
run_shards("review")
invoke("reference")
invoke("summarize", "--shards", "2")
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "artifacts/react-f0")
    args = parser.parse_args()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted((ROOT / "src/arena").glob("*.py")):
            bundle.write(path, path.relative_to(ROOT).as_posix())
        for name in ("run_react_f0.py", "run_ml_development.py", "train_lgbm_baseline.py", "prepare_data.py"):
            bundle.write(ROOT / "scripts" / name, "scripts/" + name)
        bundle.write(ROOT / "configs/ml_v1.json", "configs/ml_v1.json")
        bundle.write(ROOT / "configs/qwen_r_adapter.json", "qwen-r/adapter_config.json")
        bundle.write(args.work / "lock.json", "progress/lock.json")
    setup = f"BUNDLE = {base64.b64encode(archive.getvalue()).decode('ascii')!r}\n" + SHARED_SETUP + WORKERS
    cells = []
    for name, source in (("check-and-smoke", setup), ("complete-comparison", COMPLETE)):
        compile(source, f"{name}.py", "exec")
        cells.append({"cell_type": "code", "id": name, "execution_count": None,
                      "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)})
    default_metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": default_metadata}
    path = args.work / "react-f0-dual-t4.ipynb"
    path.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
