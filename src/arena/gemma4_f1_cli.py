"""Audit or train the locked Gemma F1 fold with swap-averaged validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.gemma4_f0_cli import PACKAGES, ROOT, SETTINGS, SPLIT, _positive_int, _source_sha256
from arena.gemma4_f0_plan import F0Epoch, check_train_csv
from arena.llm_f0 import F0_CSV_SHA256, load_f1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="run CUDA training (default: CPU audit)")
    parser.add_argument("--train-csv", type=Path, default=os.environ.get("LMSYS_TRAIN_CSV", ROOT / "data/raw/train.csv"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gpus", type=int, choices=(1, 2), default=2)
    parser.add_argument("--checkpoint-every", type=_positive_int, default=25)
    parser.add_argument("--max-updates-this-run", type=_positive_int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.train and args.output is None:
        parser.error("--train requires --output")
    if not args.train and (args.resume or args.max_updates_this_run is not None):
        parser.error("--resume and --max-updates-this-run require --train")

    rank = 0
    if args.train:
        rank = int(os.environ.get("LOCAL_RANK", "0"))
        if (not 0 <= rank < args.gpus or int(os.environ.get("WORLD_SIZE", "1")) != args.gpus
                or int(os.environ.get("RANK", "-1" if args.gpus == 2 else "0")) != rank):
            parser.error("Launch exactly one worker per GPU on the same node")

    check_train_csv(args.train_csv)
    training, validation = load_f1(args.train_csv, SPLIT)
    epoch = F0Epoch(len(training), SETTINGS["effective_batch_size"], SETTINGS["seed"])
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    plan = {
        "fold": 1,
        "validation_inference": "swap_average",
        "training_csv_sha256": F0_CSV_SHA256,
        "split_sha256": hashlib.sha256(SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "source_sha256": hashlib.sha256(bytes.fromhex(_source_sha256()) + source).hexdigest(),
        "f1_training_rows": len(training),
        "f1_validation_rows": len(validation),
        "training_rows_sha256": epoch.order_sha256,
        "training_ids_sha256": hashlib.sha256(training[ID_COLUMN].to_numpy(dtype="<i8")[epoch.order].tobytes()).hexdigest(),
        "validation_ids_sha256": hashlib.sha256(validation[ID_COLUMN].to_numpy(dtype="<i8").tobytes()).hexdigest(),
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

    settings = {**SETTINGS, "compute_dtype": "fp16"}
    for name in ("gemma", "qwen"):
        snapshot = os.environ.get(f"FITE3010_{name.upper()}_SNAPSHOT")
        settings[f"{name}_snapshot"] = str(Path(snapshot).expanduser().resolve(strict=True)) if snapshot else None
    run_f0(
        training, validation, epoch, settings, plan, args.output.expanduser().resolve(),
        rank=rank, world_size=args.gpus, resume=args.resume, checkpoint_every=args.checkpoint_every,
        max_updates_this_run=args.max_updates_this_run, swap_average=True,
    )


if __name__ == "__main__":
    main()
