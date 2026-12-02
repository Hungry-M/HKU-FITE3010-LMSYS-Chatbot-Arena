"""Audit or explicitly launch one full Gemma 4 E4B QLoRA F0 epoch."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from arena.data import LABEL_COLUMNS
from arena.gemma4_f0_plan import F0Epoch, check_train_csv
from arena.llm_f0 import F0_CSV_SHA256, load_f0

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "configs/ml_v1.json"
PACKAGES = {
    "torch": "2.10.0", "transformers": "5.9.0", "peft": "0.19.1",
    "bitsandbytes": "0.49.2", "accelerate": "1.13.0", "numpy": "1.26.4",
    "pandas": "2.2.3", "scipy": "1.15.3", "scikit-learn": "1.5.2",
}
SETTINGS = {
    "model_id": "google/gemma-4-E4B-it",
    "revision": "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
    "comparison_model_id": "Qwen/Qwen3.5-9B",
    "comparison_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "attention": "sdpa",
    "padding_side": "right",
    "max_tokens": 1024,
    "head": "score",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "rank": 16,
    "alpha": 32,
    "dropout": 0.05,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "warmup_fraction": 0.05,
    "effective_batch_size": 16,
    "microbatch_size": 1,
    "seed": 42,
}


def _positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def _source_sha256() -> str:
    digest = hashlib.sha256()
    source = ROOT / "src/arena"
    for name in (
        "data", "splits", "development", "metrics", "llm_f0", "gemma4_qlora",
        "gemma4_smoke_cli", "gemma4_f0_plan", "gemma4_f0_checkpoint", "gemma4_f0", "gemma4_f0_cli",
    ):
        digest.update(name.encode())
        digest.update((source / (name + ".py")).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="enable CUDA training (default: CPU audit only)")
    parser.add_argument("--train-csv", type=Path, default=os.environ.get("LMSYS_TRAIN_CSV", ROOT / "data/raw/train.csv"))
    parser.add_argument("--output", type=Path, help="persistent run directory for checkpoints and final metrics")
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--checkpoint-every", type=_positive_int, default=25)
    parser.add_argument("--max-updates-this-run", type=_positive_int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.train and not args.output:
        parser.error("--train requires --output")
    if not args.train and (args.resume or args.max_updates_this_run is not None):
        parser.error("--resume and --max-updates-this-run require --train")

    rank = 0
    if args.train and args.gpus == 2:
        rank = int(os.environ.get("LOCAL_RANK", "-1"))
        if (rank not in (0, 1) or os.environ.get("WORLD_SIZE") != "2"
                or os.environ.get("RANK") != str(rank)):
            parser.error("--gpus 2 requires two torchrun processes on one node")
    if args.train and args.gpus == 1 and os.environ.get("WORLD_SIZE", "1") != "1":
        parser.error("Use a single Python process for --gpus 1")

    check_train_csv(args.train_csv)
    training, validation = load_f0(args.train_csv, SPLIT)
    epoch = F0Epoch(len(training), SETTINGS["effective_batch_size"], SETTINGS["seed"])
    plan = {
        "training_csv_sha256": F0_CSV_SHA256,
        "split_sha256": hashlib.sha256(SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "source_sha256": _source_sha256(),
        "f0_training_rows": len(training),
        "f0_validation_rows": len(validation),
        "training_rows_sha256": epoch.order_sha256,
        "optimizer_updates_planned": epoch.updates,
        "probability_columns": list(LABEL_COLUMNS),
        "training_gpu_count": args.gpus,
        "final_update_rows_per_rank": [
            len(epoch.batch(epoch.updates - 1, worker, args.gpus)[0]) for worker in range(args.gpus)
        ],
    }
    if rank == 0:
        print(json.dumps({"mode": "train" if args.train else "cpu_audit", **plan}, indent=2), flush=True)
    if not args.train:
        return

    from arena.gemma4_smoke_cli import _check_versions

    _check_versions(PACKAGES)
    from arena.gemma4_f0 import run_f0

    settings = {**SETTINGS, "compute_dtype": args.dtype}
    for name in ("gemma", "qwen"):
        path = os.environ.get(f"FITE3010_{name.upper()}_SNAPSHOT")
        settings[f"{name}_snapshot"] = str(Path(path).expanduser().resolve(strict=True)) if path else None
    run_f0(
        training, validation, epoch, settings, plan, args.output.expanduser().resolve(),
        rank=rank, world_size=args.gpus, resume=args.resume, checkpoint_every=args.checkpoint_every,
        max_updates_this_run=args.max_updates_this_run,
    )


if __name__ == "__main__":
    main()
