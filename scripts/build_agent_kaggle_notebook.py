"""Bundle the frozen preference-agent confirmation for a private Kaggle T4 run."""

import argparse
import base64
import io
import json
from pathlib import Path
import zipfile

from build_qwen_cross_notebook import MODULES, ROOT

SETUP = '''import base64, hashlib, io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

import torch

devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
if not 1 <= len(devices) <= 2 or not all("T4" in name for name in devices):
    raise RuntimeError(f"Select a dedicated Kaggle T4 session. Found {devices}.")
print("CUDA:", devices, flush=True)

work = Path("/kaggle/working/qwen-agent")
temp = Path("/kaggle/temp/qwen-agent")
temp.mkdir(parents=True, exist_ok=True)
out = work / "progress"
out.mkdir(parents=True, exist_ok=True)
inputs = Path("/kaggle/input")
prior = list(inputs.rglob("qwen-agent/progress"))
if not any(out.iterdir()) and len(prior) == 1:
    shutil.copytree(prior[0], out, dirs_exist_ok=True)
elif not any(out.iterdir()) and len(prior) > 1:
    raise RuntimeError("Attach only one prior confirmation output")

bundle = zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE)))
for name in bundle.namelist():
    if name != "progress/policy-lock.json" or not (work / name).exists():
        bundle.extract(name, work)
    elif (work / name).read_bytes() != bundle.read(name):
        raise RuntimeError("Mounted results use a different evaluation lock")

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

digests = {
    "train.csv": "0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2",
    "adapter_model.safetensors": "4acfef26afeb0007521b6c834b4dca27b4df6347a69fceca048c34132d93d264",
}
adapter = work / "qwen-r"
staged = next(iter(inputs.rglob("qwen-r-inputs.zip")), None)
def mounted(name, target, archive_name):
    for path in (target, *inputs.rglob(name)):
        if path.is_file() and digest(path) == digests[name]:
            return path
    if staged is not None:
        with zipfile.ZipFile(staged) as z, z.open(archive_name) as source, target.open("wb") as handle:
            shutil.copyfileobj(source, handle)
        if digest(target) == digests[name]:
            return target
    raise RuntimeError(f"Attach the private Qwen R experiment input dataset for {name}")

train = mounted("train.csv", temp / "train.csv", "train.csv")
weight = mounted("adapter_model.safetensors", adapter / "adapter_model.safetensors",
                 "qwen-r/adapter_model.safetensors")
if weight.parent != adapter:
    shutil.copy2(weight, adapter / weight.name)
print("Training CSV and adapter verified.", flush=True)

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.9.0", "bitsandbytes==0.49.2", "peft==0.19.1", "accelerate==1.13.0",
                "numpy==1.26.4", "pandas==2.2.3", "scipy==1.15.3", "scikit-learn==1.5.2"], check=True)
env = {**os.environ, "PYTHONPATH": str(work/"src"), "HF_HOME": str(temp/"hf-cache")}
download = """from huggingface_hub import snapshot_download
from arena.qwen_r_model import MODEL_ID, MODEL_REVISION, SNAPSHOT_SHA256
import sys
snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=list(SNAPSHOT_SHA256), local_dir=sys.argv[1])
"""
model = temp / "qwen-base"
subprocess.run([sys.executable, "-c", download, str(model)], env=env, check=True)
runner = [sys.executable, str(work / "scripts/run_qwen_r_review.py")]
common = ["--train", str(train), "--history", str(work/"historical_f0_ids.csv"),
          "--router-dir", str(work/"topic"), "--output", str(out)]
model_args = ["--adapter", str(adapter), "--snapshot", str(model)]

def run_segment(limit):
    if len(devices) == 1:
        subprocess.run(runner + ["run"] + common + model_args + ["--limit", str(limit)], env=env, check=True)
        return
    children = [subprocess.Popen(runner + ["run"] + common + model_args +
                                 ["--limit", str(limit), "--shard", str(i)],
                                 env={**env, "CUDA_VISIBLE_DEVICES": str(i)}) for i in range(2)]
    try:
        codes = [child.wait() for child in children]
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
                child.wait()
    if any(codes):
        raise RuntimeError(f"GPU workers exited with {codes}. Keep their SQLite checkpoints.")

run_segment(16 if len(devices) == 2 else 32)
'''

COMPLETE = '''run_segment(512 if len(devices) == 2 else 1024)
if len(devices) == 2:
    subprocess.run(runner + ["finalize"] + common, env=env, check=True)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / "artifacts/qwen-routing")
    args = parser.parse_args()
    work = args.work
    receipt = json.loads((work / "topic-v2/selection.json").read_text(encoding="utf-8"))
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for module in (*MODULES, "calibration", "preference_agent", "qwen_r_review"):
            name = f"src/arena/{module}.py"
            z.write(ROOT / name, name)
        for name in ("ml_v1.json", "qwen_r_prompt_routing.json", "preference_agent.json"):
            z.write(ROOT / "configs" / name, "configs/" + name)
        z.write(ROOT / "scripts/run_qwen_r_review.py", "scripts/run_qwen_r_review.py")
        z.write(ROOT / "configs/qwen_r_adapter.json", "qwen-r/adapter_config.json")
        z.write(work / "history/qwen-f0-review-1024-ids.csv", "historical_f0_ids.csv")
        z.write(work / "review-confirm/policy-lock.json", "progress/policy-lock.json")
        z.write(work / "topic-v2/selection.json", "topic/selection.json")
        if receipt["selected"] is not None:
            for name in ("audit.json", "candidate.joblib"):
                z.write(work / "topic-v2" / name, "topic/" + name)
    setup = f"BUNDLE = {base64.b64encode(archive.getvalue()).decode('ascii')!r}\n" + SETUP
    cells = [
        {"cell_type": "code", "id": name, "execution_count": None, "metadata": {},
         "outputs": [], "source": source.splitlines(keepends=True)}
        for name, source in (("check-and-smoke", setup), ("complete-cohort", COMPLETE))
    ]
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}}
    output = work / "review-confirm/preference-agent-confirm.ipynb"
    output.write_text(json.dumps(notebook, indent=1) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
