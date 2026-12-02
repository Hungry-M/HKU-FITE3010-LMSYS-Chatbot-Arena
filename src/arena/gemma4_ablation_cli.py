"""Run a frozen development fold for a one-variable Gemma experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.gemma4_f0_cli import PACKAGES, SETTINGS, SPLIT, _positive_int, _source_sha256
from arena.gemma4_f0_plan import F0Epoch, check_train_csv
from arena.llm_f0 import F0_CSV_SHA256, _load_development_fold

VARIANTS = {"ctx2048": {"max_tokens": 2048}, "seed43": {"seed": 43}}
COUNTS = ((30_483, 15_439), (30_577, 15_345), (30_784, 15_138))


def build_plan(train_csv, fold, variant, settings):
    check_train_csv(train_csv)
    training, validation = _load_development_fold(train_csv, SPLIT, COUNTS[fold], fold=fold)
    epoch = F0Epoch(len(training), settings["effective_batch_size"], settings["seed"])
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    plan = {
        "fold": fold,
        "experiment": variant,
        "validation_inference": "swap_average",
        "training_csv_sha256": F0_CSV_SHA256,
        "split_sha256": hashlib.sha256(SPLIT.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "source_sha256": hashlib.sha256(bytes.fromhex(_source_sha256()) + source).hexdigest(),
        f"f{fold}_training_rows": len(training),
        f"f{fold}_validation_rows": len(validation),
        "training_rows_sha256": epoch.order_sha256,
        "training_ids_sha256": hashlib.sha256(
            training[ID_COLUMN].to_numpy(dtype="<i8")[epoch.order].tobytes()
        ).hexdigest(),
        "validation_ids_sha256": hashlib.sha256(validation[ID_COLUMN].to_numpy(dtype="<i8").tobytes()).hexdigest(),
        "optimizer_updates_planned": epoch.updates,
        "probability_columns": list(LABEL_COLUMNS),
        "training_gpu_count": 2,
        "final_update_rows_per_rank": [len(epoch.batch(epoch.updates - 1, rank, 2)[0]) for rank in range(2)],
    }
    return training, validation, epoch, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--fold", required=True, type=int, choices=range(len(COUNTS)))
    parser.add_argument("--train-csv", required=True, type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-every", type=_positive_int, default=25)
    parser.add_argument("--max-updates-this-run", type=_positive_int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.train and args.output is None:
        parser.error("--train requires --output")
    if not args.train and (args.resume or args.max_updates_this_run is not None):
        parser.error("--resume and --max-updates-this-run require --train")

    settings = {
        **SETTINGS, **VARIANTS[args.variant], "compute_dtype": "fp16",
        "gemma_snapshot": None, "qwen_snapshot": None,
    }
    training, validation, epoch, plan = build_plan(args.train_csv, args.fold, args.variant, settings)
    rank = int(os.environ["LOCAL_RANK"]) if args.train else 0
    if rank == 0:
        print(json.dumps({"mode": "train" if args.train else "cpu_audit", **plan}, indent=2), flush=True)
    if not args.train:
        return
    if rank not in (0, 1) or os.environ.get("WORLD_SIZE") != "2" or os.environ.get("RANK") != str(rank):
        parser.error("Launch two workers on one node using torchrun")

    from arena.gemma4_f0 import run_f0
    from arena.gemma4_smoke_cli import _check_versions

    _check_versions({**PACKAGES, "safetensors": "0.8.0", "tokenizers": "0.22.2"})
    run_f0(
        training, validation, epoch, settings, plan, args.output.resolve(), rank=rank, world_size=2,
        resume=args.resume, checkpoint_every=args.checkpoint_every,
        max_updates_this_run=args.max_updates_this_run, swap_average=True,
    )


if __name__ == "__main__":
    main()
