"""Build the private dual-T4 experiment notebook and its pasteable Kaggle cell."""

import base64
import io
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "data", "splits", "development", "metrics", "llm_f0", "qwen_prompt_router",
           "qwen_r_model", "qwen_prompt_experiment", "qwen_strategy", "qwen_cross_eval", "qwen_reread")
SETUP = '''import base64, getpass, hashlib, io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
from urllib.parse import urlsplit
import requests

work = Path("/kaggle/working/qwen-pilot")
temp = Path("/kaggle/temp/qwen-pilot")
work.mkdir(parents=True, exist_ok=True)
temp.mkdir(parents=True, exist_ok=True)
inputs = Path("/kaggle/input")
bundle = zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE)))
bundle.extractall(work)
out = work / "progress"
out.mkdir(exist_ok=True)
adapter = work / "qwen-r"

def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

def fetch(url, target, expected):
    part = target.with_suffix(".part")
    with requests.get(url, stream=True, timeout=(20, 180)) as response:
        if response.status_code != 200:
            raise RuntimeError(f"File download failed with HTTP {response.status_code}")
        with part.open("wb") as stream:
            for block in response.iter_content(4*1024*1024):
                stream.write(block)
    if digest(part) != expected:
        raise ValueError(f"Download checksum mismatch for {target.name}")
    part.replace(target)

import torch
devices = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print("CUDA devices:", devices, flush=True)
if len(devices) != 2 or not all("T4" in name for name in devices):
    raise RuntimeError("Expected two T4 GPUs")

restores = list(inputs.rglob("qwen-pilot/progress"))
if not any(out.iterdir()) and restores:
    if len(restores) != 1:
        raise ValueError("Attach a single prior experiment output")
    shutil.copytree(restores[0], out, dirs_exist_ok=True)
weight = adapter/"adapter_model.safetensors"
expected = "4acfef26afeb0007521b6c834b4dca27b4df6347a69fceca048c34132d93d264"
if not weight.exists():
    local = next((f for f in inputs.rglob(weight.name) if digest(f)==expected), None)
    if local:
        shutil.copy2(local, weight)
    else:
        # This is a temporary download for one authorized file, never an account token.
        url = getpass.getpass("Paste the expiring GitHub Release asset URL for the frozen adapter: ").strip()
        if urlsplit(url).hostname != "release-assets.githubusercontent.com":
            raise ValueError("Expected the GitHub Release single-asset download URL")
        try:
            fetch(url, weight, expected)
        finally:
            del url
if digest(weight) != expected:
    raise ValueError("Adapter checksum mismatch")
print("R adapter verified", flush=True)
train_sha = "0692154aaf20fc6649090c3f49b6b5dd1e693a765ecb5f0856ae0da5946f5be2"
train = next((f for f in inputs.rglob("train.csv") if digest(f)==train_sha), temp/"train.csv")
if not train.exists():
    fetch("https://huggingface.co/datasets/UssCuriosity/fite3010-lmsys-training-data/resolve/"
          "f4007b7680870839aa568f19c6eb589e5604e6aa/arena-human-preference-55k/train.csv", train, train_sha)
if digest(train) != train_sha:
    raise ValueError("Competition CSV checksum mismatch")
print("Competition CSV verified", flush=True)
subprocess.run([sys.executable,"-m","pip","install","-q","transformers==5.9.0","bitsandbytes==0.49.2",
                "peft==0.19.1","accelerate==1.13.0","numpy==1.26.4","pandas==2.2.3",
                "scipy==1.15.3","scikit-learn==1.5.2"], check=True)
env = {**os.environ,"PYTHONPATH":str(work/"src"), "HF_HOME":str(temp/"hf-cache")}
download = """from huggingface_hub import snapshot_download
from arena.qwen_r_model import MODEL_ID, MODEL_REVISION, SNAPSHOT_SHA256
import sys
snapshot_download(MODEL_ID,revision=MODEL_REVISION,allow_patterns=list(SNAPSHOT_SHA256),local_dir=sys.argv[1])
"""
model = temp/"qwen-base"
subprocess.run([sys.executable,"-c",download,str(model)],env=env,check=True)
stage = next((s for s in ("smoke", "screen") if not (out/(s+".json")).exists()), None)
history = sorted(inputs.rglob("historical_f0_ids.csv"))
if len(history) > 1:
    raise ValueError("Attach only one historical_f0_ids.csv")
if stage is None:
    screen = json.loads((out/"screen.json").read_text(encoding="utf-8"))
    confirm_pending = not (out/"confirm.json").exists()
    can_confirm = history or (out/"confirm-lock.json").exists() or screen["selected_fixed"] == "original"
    reread_pending = (screen["routing_decision"] == "run_reread_pilot" and not (out/"reread-results.json").exists())
    if confirm_pending and can_confirm:
        stage = "confirm"
    elif reread_pending:
        stage = "reread"
    elif confirm_pending:
        stage = "confirm"  # The runner records the missing historical IDs.
common = ["--adapter-dir", str(adapter), "--model-snapshot", str(model), "--output", str(out), "--resume"]
if stage == "reread":
    runner = [sys.executable, "-m", "arena.qwen_reread"]
    if not (out/"reread-design.json").exists():
        subprocess.run(runner + ["prepare", "--train-csv", str(train)] + common, env=env, check=True)
    subprocess.run(runner + ["run"] + common, env=env, check=True)
elif stage:
    limit = 512
    journal = out/"strategy-checkpoints.jsonl"
    if journal.exists():
        entries = journal.read_text(encoding="utf-8").splitlines()
        for text in reversed(entries):
            record = json.loads(text)
            if "recommended_next_limit" in record["evidence"]:
                limit = record["evidence"]["recommended_next_limit"]
                break
    cmd = [sys.executable, "-m", "arena.qwen_cross_eval", stage, "--train-csv", str(train),
           "--max-items", str(limit)] + common
    if stage == "confirm" and history:
        cmd.extend(["--history-ids", str(history[0])])
    subprocess.run(cmd,env=env,check=True)
print("Persistent experiment files:", [p.name for p in out.iterdir()], flush=True)
'''


def main():
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        # Fix archive metadata so a clean checkout reproduces the notebook.
        def add(source, member):
            entry = zipfile.ZipInfo(member)
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            z.writestr(entry, (ROOT / source).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)

        for name in MODULES:
            rel = f"src/arena/{name}.py"
            add(rel, rel)
        for name in ("ml_v1.json","qwen_r_prompt_routing.json","qwen_r_screen_topics.csv"):
            add("configs/" + name, "configs/" + name)
        add("configs/qwen_r_adapter.json", "qwen-r/adapter_config.json")
    payload = base64.b64encode(archive.getvalue()).decode("ascii")
    cell = "BUNDLE = " + repr(payload) + "\n" + SETUP
    notebook = {"nbformat":4,"nbformat_minor":5,
                "metadata":{"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}},
                "cells":[{"id":"qwen-cross-eval","cell_type":"code","execution_count":None,
                          "metadata":{},"outputs":[],"source":cell.splitlines(keepends=True)}]}
    (ROOT/"notebooks/qwen_r_cross_t4.ipynb").write_text(json.dumps(notebook,indent=1)+"\n",encoding="utf-8",newline="\n")
    path = ROOT/"artifacts/qwen-routing/kaggle-cell.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(cell,encoding="utf-8")


if __name__ == "__main__":
    main()
