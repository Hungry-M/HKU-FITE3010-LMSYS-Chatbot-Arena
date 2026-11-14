"""Generate the portable Gemma 4 E4B smoke notebook from repository source."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/train_gemma4_e4b_qlora_smoke.ipynb"
SOURCES = (
    "configs/ml_v1.json",
    "src/arena/__init__.py",
    "src/arena/data.py",
    "src/arena/splits.py",
    "src/arena/development.py",
    "src/arena/metrics.py",
    "src/arena/llm_f0.py",
    "src/arena/gemma4_qlora.py",
    "src/arena/gemma4_smoke_cli.py",
)

INTRO = """# Gemma 4 E4B QLoRA · F0 short run

This notebook follows the [shared notebook standard](README.md#llm-fine-tuning-notebook-standard).
The default run is one optimizer update over 16 F0 training rows and an evaluation
of 16 F0 validation rows. The sample score checks the pipeline.

### Kaggle

1. Import this notebook as a private Kaggle Notebook. Attach **LMSYS – Chatbot Arena
   Human Preference Predictions** using **Add Input** and enable Internet for the
   Python environment, dependencies, and pinned Hugging Face snapshots.
2. When ready to use GPU time, select **GPU T4 x2**, set `RUN_GPU_SMOKE = True`,
   and run all cells. The default uses GPU 0 in FP16. Set \`GPU_COUNT = 2\`
   to use both cards via single-node NCCL DDP. To audit F0 with the CPU
   accelerator, set `RUN_CPU_AUDIT = True` with the GPU switch still off.
3. The notebook prepares an isolated Python 3.12 environment with PyTorch
   2.10.0 + CUDA 12.6. Model caches and the environment stay in Kaggle scratch
   storage. The adapter, classification head, and aggregate receipt are written
   to a fresh directory under `/kaggle/working`. Set `FITE3010_SOURCE_COMMIT`
   to the upload's Git commit if you want that ID included in the receipt.
   The embedded source SHA-256 is always recorded.

### HKU GPU Farm

Use the same notebook with a Python 3.12 kernel. Install the versions in the
configuration cell into your own environment and use a CUDA-enabled PyTorch
2.10.0 wheel compatible with the allocated node's driver. Set
`LMSYS_TRAIN_CSV` to the original 55k CSV. The default FP16 setting is useful
for a direct repeat of Kaggle. Set `FITE3010_COMPUTE_DTYPE=bf16` explicitly for
a BF16 run on a supported card. Set `FITE3010_GEMMA_SNAPSHOT` and
`FITE3010_QWEN_SNAPSHOT` if using locally prepared snapshots of the pinned
revisions (Gemma weights and tokenizer, Qwen tokenizer). Outside Kaggle you
can set `FITE3010_REPO_ROOT` to enable the local CSV default and include the
matching checkout commit in the receipt.

For DDP, start the notebook within one allocation with two visible GPUs on
the same node. Single-card and DDP runs use the same sampled rows and seed.
With microbatch 1, single-card runs accumulate 16 steps and DDP accumulates
8 per card, keeping the effective batch at 16. The receipt distinguishes
training throughput and per-card peaks from loading and checkpoint checks.
For throughput comparisons, use the same compute dtype, checkpoint, and
update count on both runs. One update is primarily a correctness check.

Before comparing full F0 scores, confirm the Qwen revision and use
`arena.llm_f0.PreferenceEncoder` on both sides so they retain the same
source text. This notebook checks model reload at the end of a short run.
Its adapter alone does not contain the optimizer, scheduler, or random
state required to resume training exactly.

Regenerate the embedded source with
`python scripts/build_gemma4_smoke_notebook.py` after source changes.
"""

SETTINGS = """import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

RUN_CPU_AUDIT = False
RUN_GPU_SMOKE = False
GPU_COUNT = 1

IS_KAGGLE = Path("/kaggle/input").is_dir() and Path("/kaggle/working").is_dir()
REPO_ROOT = Path(os.environ.get("FITE3010_REPO_ROOT", Path.cwd())).expanduser().resolve()
if "FITE3010_REPO_ROOT" not in os.environ and not (REPO_ROOT / "pyproject.toml").is_file():
    REPO_ROOT = REPO_ROOT.parent

PACKAGES = {
    "torch": "2.10.0",
    "transformers": "5.9.0",
    "peft": "0.19.1",
    "bitsandbytes": "0.49.2",
    "accelerate": "1.13.0",
    "numpy": "1.26.4",
    "pandas": "2.2.3",
    "scipy": "1.15.3",
    "scikit-learn": "1.5.2",
}
SETTINGS = {
    "model_id": "google/gemma-4-E4B-it",
    "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    "comparison_model_id": "Qwen/Qwen3.5-9B",
    "comparison_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "compute_dtype": "fp16" if IS_KAGGLE else os.environ.get("FITE3010_COMPUTE_DTYPE", "fp16"),
    "gemma_snapshot": os.environ.get("FITE3010_GEMMA_SNAPSHOT"),
    "qwen_snapshot": os.environ.get("FITE3010_QWEN_SNAPSHOT"),
    "attention": "sdpa",
    "padding_side": "right",
    "head": "score",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "max_tokens": 1024,
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "warmup_fraction": 0.05,
    "effective_batch_size": 16,
    "microbatch_size": 1,
    "seed": 42,
    "smoke_updates": 1,
    "smoke_validation_rows": 16,
    "padding_atol": 0.01,
    "reload_atol": 0.001,
}
"""

RUN = '''def locate_train_csv(kaggle_input=None):
    if explicit := os.environ.get("LMSYS_TRAIN_CSV"):
        candidates = [Path(explicit).expanduser()]
    elif directory := os.environ.get("LMSYS_INPUT_DIR"):
        candidates = [Path(directory).expanduser() / "train.csv"]
    elif kaggle_input is not None:
        candidates = [
            kaggle_input / "competitions/lmsys-chatbot-arena/train.csv",
            kaggle_input / "lmsys-chatbot-arena/train.csv",
        ]
    else:
        candidates = [REPO_ROOT / "data/raw/train.csv"]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "Attach the LMSYS competition input or set LMSYS_TRAIN_CSV to the original 55k train.csv"
    )


def prepare_kaggle_python(scratch, environment, include_gpu):
    # Use a separate Python to keep the locked F0 dependencies independent
    # of the Kaggle kernel (including kernels that run Python 3.13).
    uv = shutil.which("uv")
    if uv is None:
        prefix = scratch / "uv-bootstrap"
        uv = str(prefix / "bin/uv")
        if not Path(uv).is_file():
            subprocess.run([
                sys.executable, "-m", "pip", "install", "--prefix", str(prefix), "uv==0.8.22",
            ], check=True, env=environment)
    venv = scratch / "py312"
    python = venv / "bin/python"
    if not python.is_file():
        subprocess.run([uv, "venv", "--python", "3.12", str(venv)], check=True, env=environment)
    install = [uv, "pip", "install", "--python", str(python), "--only-binary", ":all:"]
    if include_gpu:
        subprocess.run([
            *install, "--index-url", "https://download.pytorch.org/whl/cu126",
            f"torch=={PACKAGES['torch']}+cu126",
        ], check=True, env=environment)
    names = ("numpy", "pandas", "scipy", "scikit-learn")
    if include_gpu:
        names += ("transformers", "peft", "bitsandbytes", "accelerate")
    subprocess.run([
        *install, "packaging", *(f"{name}=={PACKAGES[name]}" for name in names),
    ], check=True, env=environment)
    return str(python)


def execute_notebook():
    if RUN_GPU_SMOKE and GPU_COUNT not in (1, 2):
        raise ValueError("Set GPU_COUNT to 1 or 2")
    kaggle_input = Path("/kaggle/input") if IS_KAGGLE else None
    train = locate_train_csv(kaggle_input)
    # Use an isolated copy of the embedded source, including on Farm.
    # The hash excludes paths, credentials, and data.
    source_hash = hashlib.sha256(json.dumps(SOURCE_FILES, sort_keys=True).encode("utf-8")).hexdigest()
    scratch_root = Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() and IS_KAGGLE else Path(tempfile.gettempdir())
    scratch = scratch_root / "fite3010-gemma4"
    scratch.mkdir(parents=True, exist_ok=True)
    source = scratch / ("src-" + source_hash[:16])
    for relative_path, content in SOURCE_FILES.items():
        target = source / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\\n")

    output_root = Path("/kaggle/working") if IS_KAGGLE else REPO_ROOT / "data/processed"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = Path(os.environ.get(
        "FITE3010_SMOKE_OUTPUT", output_root / f"gemma4-e4b-qlora-smoke-{run_id}",
    )).expanduser().resolve()
    if RUN_GPU_SMOKE and output.exists():
        raise FileExistsError(f"Choose a new FITE3010_SMOKE_OUTPUT directory: {output}")

    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = str(source / "src")
    if not RUN_GPU_SMOKE:
        child_env["CUDA_VISIBLE_DEVICES"] = ""
    if IS_KAGGLE:
        child_env["HF_HOME"] = str(scratch / "hf-cache")
        child_env["UV_CACHE_DIR"] = str(scratch / "uv-cache")
        child_env["UV_PYTHON_INSTALL_DIR"] = str(scratch / "uv-python")
        python = prepare_kaggle_python(scratch, child_env, RUN_GPU_SMOKE)
    else:
        python = sys.executable

    commit = os.environ.get("FITE3010_SOURCE_COMMIT")
    if not commit and (REPO_ROOT / ".git").exists() and shutil.which("git"):
        if all((REPO_ROOT / path).is_file() and (REPO_ROOT / path).read_text(encoding="utf-8") == text
               for path, text in SOURCE_FILES.items()):
            command = ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]
            result = subprocess.run(command, capture_output=True, text=True)
            commit = result.stdout.strip() if result.returncode == 0 else None
    data = {
        "run_gpu": RUN_GPU_SMOKE,
        "gpu_count": GPU_COUNT if RUN_GPU_SMOKE else 1,
        "packages": PACKAGES,
        "settings": SETTINGS,
        "train_csv": str(train),
        "split_config": str(source / "configs/ml_v1.json"),
        "output": str(output),
        "provenance": {"commit": commit, "source_sha256": source_hash,
                       "platform": "kaggle" if IS_KAGGLE else "linux_checkout"},
    }
    launch_smoke(python, data, source, child_env, scratch)
    if RUN_GPU_SMOKE:
        print(f"Receipt: {output / 'receipt.json'}")


def launch_smoke(python, data, source, environment, scratch):
    command = [python, "-B", "-m", "arena.gemma4_smoke_cli"]
    if data["gpu_count"] == 1:
        subprocess.run(command, input=json.dumps(data), text=True, cwd=source, env=environment, check=True)
        return
    with tempfile.TemporaryDirectory(prefix="ddp-", dir=scratch) as launch_dir:
        payload = Path(launch_dir) / "settings.json"
        payload.write_text(json.dumps(data), encoding="utf-8")
        subprocess.run([
            python, "-B", "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
            "--nproc-per-node=2", "--max-restarts=0", "--module", "arena.gemma4_smoke_cli", str(payload),
        ], cwd=source, env=environment, check=True)


if RUN_CPU_AUDIT or RUN_GPU_SMOKE:
    execute_notebook()
else:
    print("CPU audit and GPU short run are disabled. Enable the requested check in the configuration cell.")
'''


def cell(kind: str, cell_id: str, source: str) -> dict:
    result = {
        "cell_type": kind,
        "id": cell_id,
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


def build_notebook() -> dict:
    embedded = ["# Generated from the files listed below. Regenerate after editing them.\n", "SOURCE_FILES = {\n"]
    for path in SOURCES:
        embedded.append(f"    {path!r}: (\n")
        embedded.extend(f"        {line!r}\n" for line in (ROOT / path).read_text(encoding="utf-8").splitlines(keepends=True))
        embedded.append("    ),\n")
    embedded.append("}\n")
    source_cell = cell("code", "embedded-sources", "".join(embedded))
    source_cell["metadata"] = {"jupyter": {"source_hidden": True}}
    return {
        "cells": [cell("markdown", "introduction", INTRO), cell("code", "settings", SETTINGS),
                  source_cell, cell("code", "run", RUN)],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    NOTEBOOK.write_text(json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
