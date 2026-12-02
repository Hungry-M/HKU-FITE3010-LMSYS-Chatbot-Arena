"""Build the portable Qwen 9B Distill Notebook from shared F0 sources."""

from __future__ import annotations

import ast
import json

from build_gemma4_smoke_notebook import ROOT, RUN, SETTINGS, SOURCES, cell

NOTEBOOK = ROOT / "notebooks/train_qwen_9b_distill_f0.ipynb"
EMBEDDED = SOURCES + (
    "src/arena/gemma4_f0.py",
    "src/arena/gemma4_f0_plan.py",
    "src/arena/gemma4_f0_checkpoint.py",
    "src/arena/gemma4_f0_cli.py",
    "src/arena/qwen_f0_model.py",
    "src/arena/qwen_f0_cli.py",
)

INTRO = """# Qwen3.8-9B-Distill · F0 QLoRA 对照

以 Empero 的 [Qwen3.8-9B-Distill](https://huggingface.co/empero-ai/Qwen3.8-9B-Distill)
作为固定起点，revision 为 `0934f3d2327ff2df2197495278c4c46ae5a56bd9`。
checkpoint 采用 Qwen3.5 架构。加载文本塔和三分类头，按 A 赢、B 赢、平局输出概率。

## 固定对照条件

| 项目 | 首轮设置 |
| --- | --- |
| 数据 | 原版 55k CSV，锁定 F0 的 30,483 条训练、15,439 条验证，排除最终留出集 |
| 输入 | 同一个 Gemma/Qwen 双 tokenizer 截断器，1,024 tokens 上限，保留相同原文片段 |
| 样本顺序 | seed 42，训练 A/B 随机交换 50%，交换胜者标签，平局保持原样 |
| QLoRA | NF4 双量化，FP16，rank 16，alpha 32，dropout 0.05 |
| 优化 | AdamW、LR 1e-4、weight decay 0.01、前 5% warmup 后线性衰减、1 epoch |
| Batch | microbatch 1，有效 batch 16。单卡累积 16 次，双卡每卡累积 8 次 |
| 评分 | 原始 A/B 顺序的 F0 Log Loss，Gemma 原始 A/B 参考值 0.93454789 |

Qwen 的 DeltaNet 层使用打包的输入 QKV 和输出投影，因此额外适配
`in_proj_qkv`、`out_proj`。回执会记录具体模块数量、依赖和实际 kernel 路径。
交换平均是独立的推理实验。先交原始 A/B 分数，需要比较交换平均时再对两个模型同样处理。

## 运行顺序

1. **CPU 审计。** `MODE = "audit"` 是默认值。Kaggle 导入为私有 Notebook，
   挂载 **LMSYS – Chatbot Arena Human Preference Predictions** 比赛输入，
   打开 Internet 给依赖和固定模型使用。运行所有单元。
2. **GPU 短跑。** 设置 `MODE = "smoke"`、`SMOKE_UPDATES = 1`、`GPU_COUNT = 1`。
   在 Kaggle 选择 GPU T4 x2，单卡模式用 GPU 0。核对一次更新是否改动 LoRA 和
   分类头，重载的最大概率差是否在 0.001 内，以及显存和行吞吐。需要双卡时
   用 `GPU_COUNT = 2` 再验收。DDP 每卡各放一份模型，显存按每张卡判断。
   一步通过后可设 `SMOKE_UPDATES = 8` 复测吞吐，按全量行数和测速估算预算。
3. **完整 F0。** 短跑通过并测到可接受的耗时后，设置 `MODE = "train"`，
   使用新的持久化输出目录。完整一轮计划 1,906 步，输出
   `result/receipt.json`、`result/adapter` 和可续跑的 `latest.pt`。
   只分享汇总回执。短跑分数只用于验证管线。

## HKU GPU Farm

在 Slurm 分配的计算节点运行。在自己的 Python 3.12 环境装配置单元列出的依赖，
PyTorch 使用节点驱动支持的 CUDA build。设 `LMSYS_TRAIN_CSV` 为原版 CSV 的路径，
输出放在持久目录。可用 `FITE3010_QWEN_SNAPSHOT` 和 `FITE3010_GEMMA_SNAPSHOT`
指向已准备的固定 revision。后者只需 tokenizer。双卡需同一节点的一个 Slurm 分配。

如果有可用的 24 GB RTX 3090，优先做一次单卡 FP16 短跑，再测双卡吞吐。
按账号可见分区申请 Slurm 资源。若 `q-3090` 可用，可以先申请短时单卡。

```bash
srun -p q-3090 --gres=gpu:1 --time=00:45:00 --pty bash
nvidia-smi
```

可选的 Qwen fast kernels 取决于卡型和环境。模板记录实际路径。
更换 kernel、精度或截断长度时，把该结果单列并用新目录开始。
Farm 和 Kaggle 可以用同一分数口径，吞吐按各自硬件报告。正式长跑用
获准分区的 Slurm 批处理。见 [HKU GPU Farm 官方指南](https://www.cs.hku.hk/research/major-facilities?id=24&view=category)。

## 分段

`MAX_UPDATES_THIS_RUN` 限制当前分段的步数，默认每 25 步保存一次。
同一环境、卡数与配置下，用 `RESUME = True` 和原 `OUTPUT_DIR` 继续。
Kaggle 开新会话可挂载前次成功运行的输出，用 `PREVIOUS_CHECKPOINT` 指向其中的
`latest.pt` 并指定可写输出目录。可在翻开最终留出集前完成所有 F0 对照。
"""

CONFIG = """import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

MODE = "audit"             # audit, smoke, train
GPU_COUNT = 1
SMOKE_UPDATES = 1
OUTPUT_DIR = ""             # GPU output. Empty chooses a fresh path.
MAX_UPDATES_THIS_RUN = None # train only. None runs the remaining epoch.
RESUME = False
PREVIOUS_CHECKPOINT = ""   # Optional mounted latest.pt for a new writable output.
"""

EXECUTE = '''def launch():
    if MODE not in ("audit", "smoke", "train") or GPU_COUNT not in (1, 2):
        raise ValueError("Choose audit, smoke, or train and one or two GPUs")
    if RESUME and (MODE != "train" or not OUTPUT_DIR):
        raise ValueError("Resume needs train mode and an explicit OUTPUT_DIR")
    if PREVIOUS_CHECKPOINT and not RESUME:
        raise ValueError("PREVIOUS_CHECKPOINT requires RESUME")
    if MAX_UPDATES_THIS_RUN is not None and MODE != "train":
        raise ValueError("MAX_UPDATES_THIS_RUN requires train mode")

    kaggle_input = Path("/kaggle/input")
    is_kaggle = kaggle_input.is_dir() and Path("/kaggle/working").is_dir()
    data = locate_train_csv(kaggle_input if is_kaggle else None)
    scratch = Path(tempfile.mkdtemp(prefix="fite3010-qwen-f0-"))
    source = scratch / "checkout"
    for relative, content in SOURCE_FILES.items():
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(source / "src")
    gpu = MODE != "audit"
    if not gpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    if is_kaggle:
        cache = (Path("/kaggle/temp") if Path("/kaggle/temp").is_dir() else Path(tempfile.gettempdir())) / "fite3010-qwen-cache"
        cache.mkdir(parents=True, exist_ok=True)
        env.update(HF_HOME=str(cache / "hf"), UV_CACHE_DIR=str(cache / "uv"), UV_PYTHON_INSTALL_DIR=str(cache / "python"))
        python = prepare_kaggle_python(cache, env, include_gpu=gpu)
    else:
        python = sys.executable

    command = [python, "-B", "-m"]
    if gpu and GPU_COUNT == 2:
        command += ["torch.distributed.run", "--standalone", "--nnodes=1",
                    "--nproc-per-node=2", "--max-restarts=0", "--module"]
    command += ["arena.qwen_f0_cli", MODE, "--train-csv", str(data), "--gpus", str(GPU_COUNT)]
    if gpu:
        output_root = Path("/kaggle/working") if is_kaggle else Path.cwd()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output = Path(OUTPUT_DIR or output_root / f"qwen-f0-{MODE}-{timestamp}").expanduser().resolve()
        if PREVIOUS_CHECKPOINT:
            output.mkdir(parents=True, exist_ok=True)
            latest = output / "latest.pt"
            if latest.exists():
                raise FileExistsError("OUTPUT_DIR already contains latest.pt. Resume it directly.")
            shutil.copyfile(Path(PREVIOUS_CHECKPOINT).expanduser(), latest)
        command += ["--output", str(output)]
        print(f"Qwen output: {output}", flush=True)
    if MODE == "smoke":
        command += ["--smoke-updates", str(SMOKE_UPDATES)]
    if MAX_UPDATES_THIS_RUN is not None:
        command += ["--max-updates-this-run", str(MAX_UPDATES_THIS_RUN)]
    if RESUME:
        command.append("--resume")
    subprocess.run(command, cwd=source, env=env, check=True)


launch()
'''


def build_notebook():
    statement = next(
        node for node in ast.parse(SETTINGS).body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "PACKAGES" for target in node.targets)
    )
    packages = {**ast.literal_eval(statement.value), "tokenizers": "0.22.2", "safetensors": "0.8.0"}
    config = CONFIG + f"REPO_ROOT = Path.cwd()\nPACKAGES = {packages!r}\n"
    utility, separator, _ = RUN.partition("\n\ndef execute_notebook():")
    if not separator:
        raise ValueError("Gemma notebook's setup block changed")
    base = 'names += ("transformers", "peft", "bitsandbytes", "accelerate")'
    if base not in utility:
        raise ValueError("Gemma notebook's pinned dependency block changed")
    utility = utility.replace(base, base[:-1] + ', "tokenizers", "safetensors")')
    source = {
        path: (ROOT / path).read_text(encoding="utf-8")
        for path in EMBEDDED
    }
    embedded = cell("code", "embedded-sources", "SOURCE_FILES = "+repr(source)+"\n")
    embedded["metadata"] = {"jupyter": {"source_hidden": True}}
    return {
        "cells": [cell("markdown", "intro", INTRO), cell("code", "settings", config),
                  embedded, cell("code", "run", utility+"\n\n"+EXECUTE)],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    NOTEBOOK.write_text(
        json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n",
    )
