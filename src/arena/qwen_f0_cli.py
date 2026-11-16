"""Audit, smoke-test, or train the locked F0 Qwen preference classifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from arena.data import LABEL_COLUMNS
from arena.gemma4_f0_cli import PACKAGES, ROOT, SETTINGS, SPLIT, _positive_int, _source_sha256
from arena.gemma4_f0_plan import F0Epoch, check_train_csv
from arena.gemma4_smoke_cli import _check_versions, _load_tokenizer
from arena.llm_f0 import F0_CSV_SHA256, PreferenceEncoder, load_f0

PREFIX = "qwen_9b_distill_qlora"
QWEN_SETTINGS = {
    **SETTINGS,
    "model_id": "empero-ai/Qwen3.8-9B-Distill",
    "revision": "0934f3d2327ff2df2197495278c4c46ae5a56bd9",
    "comparison_model_id": SETTINGS["model_id"],
    "comparison_revision": SETTINGS["revision"],
    "target_modules": [*SETTINGS["target_modules"], "in_proj_qkv", "out_proj"],
    "compute_dtype": "fp16",
}
QWEN_PACKAGES = {**PACKAGES, "tokenizers": "0.22.2", "safetensors": "0.8.0"}


def _optional_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _source_hash():
    source = Path(__file__)
    digest = hashlib.sha256(bytes.fromhex(_source_sha256()))
    for path in (source, source.with_name("qwen_f0_model.py")):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _rank(parser, gpus):
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if (not 0 <= rank < gpus or int(os.environ.get("WORLD_SIZE", "1")) != gpus
            or int(os.environ.get("RANK", "-1" if gpus == 2 else "0")) != rank):
        parser.error("Launch exactly one worker per GPU on the same Linux node")
    return rank


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "smoke", "train"))
    parser.add_argument("--train-csv", type=Path, default=os.environ.get("LMSYS_TRAIN_CSV", ROOT / "data/raw/train.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    parser.add_argument("--smoke-updates", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--checkpoint-every", type=_positive_int, default=25)
    parser.add_argument("--max-updates-this-run", type=_positive_int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.mode != "audit" and args.output is None:
        parser.error("CUDA runs require --output")
    if args.mode != "train" and (args.resume or args.max_updates_this_run is not None):
        parser.error("--resume and --max-updates-this-run work in train mode")

    rank = 0 if args.mode == "audit" else _rank(parser, args.gpus)
    check_train_csv(args.train_csv)
    training, validation = load_f0(args.train_csv, SPLIT)
    epoch = F0Epoch(len(training), SETTINGS["effective_batch_size"], SETTINGS["seed"])
    plan = {
        "fold": 0,
        "validation_inference": "original_ab",
        "training_csv_sha256": F0_CSV_SHA256,
        "split_sha256": hashlib.sha256(SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "source_sha256": _source_hash(),
        "f0_training_rows": len(training),
        "f0_validation_rows": len(validation),
        "training_rows_sha256": epoch.order_sha256,
        "optimizer_updates_planned": epoch.updates,
        "probability_columns": list(LABEL_COLUMNS),
        "training_gpu_count": args.gpus,
    }
    if rank == 0:
        print(json.dumps({"mode": args.mode, **plan}, indent=2), flush=True)
    if args.mode == "audit":
        return

    _check_versions(QWEN_PACKAGES)
    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5

    from arena.gemma4_f0 import run_f0
    from arena.gemma4_qlora import run_smoke
    from arena.qwen_f0_model import load_qwen_base

    if torch.cuda.device_count() < args.gpus:
        raise RuntimeError(f"Expected {args.gpus} visible CUDA GPU(s)")
    if args.gpus == 2 and not dist.is_nccl_available():
        raise RuntimeError("Two GPUs require an NCCL-enabled PyTorch build")
    settings = {
        **QWEN_SETTINGS,
        "qwen_fast_path": bool(modeling_qwen3_5.is_fast_path_available),
        "flash_linear_attention_version": _optional_version("flash-linear-attention"),
        "fla_core_version": _optional_version("fla-core"),
        "causal_conv1d_version": _optional_version("causal-conv1d"),
    }
    for name in ("qwen", "gemma"):
        path = os.environ.get(f"FITE3010_{name.upper()}_SNAPSHOT")
        settings[f"{name}_snapshot"] = str(Path(path).expanduser().resolve(strict=True)) if path else None
    qwen = _load_tokenizer(AutoTokenizer, settings, "qwen_snapshot", "model_id", "revision")
    gemma = _load_tokenizer(AutoTokenizer, settings, "gemma_snapshot", "comparison_model_id", "comparison_revision")
    qwen.padding_side = settings["padding_side"]
    encoder = PreferenceEncoder(qwen, gemma, max_tokens=settings["max_tokens"])
    output = args.output.expanduser().resolve()
    try:
        if args.mode == "smoke":
            settings.update(smoke_updates=args.smoke_updates, smoke_validation_rows=16, padding_atol=.01, reload_atol=.001)
            receipt = run_smoke(
                training, validation, encoder, settings, output, provenance={"source_sha256": plan["source_sha256"]},
                local_rank=rank, world_size=args.gpus, model_loader=load_qwen_base, run_prefix=PREFIX,
            )
            if receipt is not None:
                print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)
        else:
            run_f0(
                training, validation, epoch, settings, plan, output, rank=rank, world_size=args.gpus,
                resume=args.resume, checkpoint_every=args.checkpoint_every,
                max_updates_this_run=args.max_updates_this_run, encoder=encoder,
                model_loader=load_qwen_base, run_prefix=PREFIX,
            )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
