"""Continue the pinned Qwen R checkpoint with hard labels or blended targets."""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from peft import PeftModel
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
from arena.gemma4_f0 import _train_batch
from arena.gemma4_f0_plan import learning_rate
from arena.gemma4_qlora import _parameter_groups
from arena.llm_f0 import PreferenceEncoder
from arena.qwen_f0_cli import QWEN_SETTINGS
from arena.qwen_f0_model import load_qwen_base
from qwen_batch_worker import probability_table, record_mode, run_forward
from qwen_order_policy import primary_order


TARGETS = ("target_a", "target_b", "target_tie")
SEED = 42
BATCH = 16
TRAIN_TOKENS = 1024
EVAL_TOKENS = 1536
SPEC = {"learning_rate": 1e-5, "weight_decay": .01, "warmup_fraction": .05, "initial_loss_scale": 1.0}


def evaluate(model, rows, encoder, device, output, rank, *, single_only=False):
    first = np.array([primary_order(x) for x in rows.id])
    groups = {}
    modes = [("primary", first)]
    if not single_only:
        modes.append(("complement", 1 - first))
    for mode, orders in modes:
        packed = [(i, order, encoder.encode(*value, 0, swap=bool(order)))
                  for i, (value, order) in enumerate(zip(rows.loc[:, PROMPT_COLUMNS].itertuples(index=False, name=None),
                                                       orders, strict=True))]
        packed.sort(key=lambda entry: len(entry[2].input_ids), reverse=True)
        values, receipt = run_forward("near8192", model, packed, len(rows), encoder.tokenizer.pad_token_id, device)
        chosen = values[np.arange(len(rows)), orders]
        flipped = orders == 1
        chosen[flipped] = chosen[flipped][:, [1, 0, 2]]
        table = probability_table(chosen, rows.id.to_numpy())
        table["primary_order"] = first
        table.to_csv(output / f"{mode}-rank{rank}.csv", index=False)
        record_mode(mode, receipt, rank)
        groups[mode] = receipt
    return groups


def training_batches(n_rows, epochs, rank):
    order_rng = np.random.default_rng(SEED)
    swap_rng = np.random.default_rng(SEED + 1)
    for _ in range(epochs):
        permutation = order_rng.permutation(n_rows)
        swaps = swap_rng.integers(0, 2, size=n_rows)
        for start in range(0, n_rows, BATCH):
            indices = permutation[start:start + BATCH][rank::2]
            yield zip(indices, swaps[indices], strict=True)


def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    if rank not in (0, 1) or int(os.environ["WORLD_SIZE"]) != 2:
        raise RuntimeError("Expected two GPUs with one worker each")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if args.gpu_name not in torch.cuda.get_device_name(device) or torch.__version__ != "2.10.0+cu126":
        raise RuntimeError("Unexpected GPU runtime")
    dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        started = perf_counter()
        train = pd.read_csv(args.train, dtype={"id": str}, float_precision="round_trip")
        valid = pd.read_csv(args.test, dtype={"id": str}, usecols=["id", *PROMPT_COLUMNS])
        if (len(train) != args.train_rows or len(train) % BATCH or len(valid) != args.eval_rows
                or not train.id.is_unique or not valid.id.is_unique or len(set(train.id) & set(valid.id))):
            raise RuntimeError("Unexpected training or evaluation IDs")
        labels = train.label.to_numpy(dtype=np.int64)
        targets = train.loc[:, TARGETS].to_numpy(dtype=np.float32)
        if ((labels < 0) | (labels > 2)).any() or not np.isfinite(targets).all() or (
                targets < 0).any() or not np.allclose(targets.sum(1), 1.0, atol=1e-6):
            raise RuntimeError("Invalid supervision")
        settings = {**QWEN_SETTINGS, "qwen_snapshot": str(args.qwen)}
        meta = json.loads((args.adapter / "adapter_config.json").read_bytes())
        if (meta["base_model_name_or_path"], meta["revision"]) != (settings["model_id"], settings["revision"]):
            raise RuntimeError("Unexpected starting Qwen R adapter")
        qwen = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
        gemma = AutoTokenizer.from_pretrained(args.gemma, local_files_only=True)
        torch.manual_seed(SEED)
        classifier = load_qwen_base(settings, device, torch.float16, gradient_checkpointing=True)
        model = PeftModel.from_pretrained(classifier, args.adapter, is_trainable=True)
        active = _parameter_groups(model)
        parameters = [parameter for category in active.values() for parameter in category]
        with torch.no_grad():
            for parameter in parameters:
                dist.broadcast(parameter, src=0)
        ddp = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False, init_sync=False)
        optimizer = torch.optim.AdamW(parameters, lr=SPEC["learning_rate"], weight_decay=SPEC["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", init_scale=SPEC["initial_loss_scale"])
        torch.cuda.manual_seed(SEED + rank)
        train_encoder = PreferenceEncoder(qwen, gemma, TRAIN_TOKENS)
        inputs = list(train.loc[:, PROMPT_COLUMNS].itertuples(index=False, name=None))
        updates = len(train) * args.epochs // BATCH
        losses = []
        dist.barrier()
        training_started = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        ddp.train()
        for step, batch in enumerate(training_batches(len(train), args.epochs, rank)):
            rows = []
            for index, swap in batch:
                swapped = bool(swap)
                row = train_encoder.encode(*inputs[index], int(labels[index]), swap=swapped)
                target = targets[index, [1, 0, 2]] if swapped else targets[index]
                rows.append((row, target))
            optimizer.param_groups[0]["lr"] = learning_rate(step, updates, SPEC["learning_rate"], SPEC["warmup_fraction"])
            loss = _train_batch(ddp, optimizer, scaler, parameters, rows, BATCH, qwen.pad_token_id,
                                device, torch.float16, 2, soft_weight=args.soft_weight)
            losses.append(loss.item())
            if rank == 0 and (step == 0 or (step + 1) % 32 == 0):
                print(json.dumps({"arm": args.arm, "updates": step + 1, "elapsed": perf_counter() - training_started,
                                  "loss": losses[-1] / len(rows)}), flush=True)
        torch.cuda.synchronize(device)
        trained = perf_counter()
        training_peak = torch.cuda.max_memory_reserved(device)
        del ddp, optimizer
        model.zero_grad(set_to_none=True)
        model.eval()
        if rank == 0:
            model.save_pretrained(args.work / "adapter", safe_serialization=True, save_embedding_layers=False)
        dist.barrier()
        encoder = PreferenceEncoder(qwen, gemma, EVAL_TOKENS)
        measurements = evaluate(model, valid.iloc[rank::2], encoder, device, args.work, rank, single_only=args.single_only)
        receipt = {"arm": args.arm, "rank": rank, "soft_weight": args.soft_weight, "rows": len(train),
                   "epochs": args.epochs, "training_examples": len(train) * args.epochs, "batch_size": BATCH,
                   "updates": len(losses), "load_seconds": training_started - started, "training_seconds": trained - training_started,
                   "evaluation_rows": len(valid.iloc[rank::2]), "training_peak_reserved_bytes": training_peak,
                   "mean_local_loss": sum(losses) / (len(train) * args.epochs / 2), "settings": SPEC,
                   "seeds": {"torch": SEED, "order": SEED, "swap": SEED + 1},
                   "trainable": {key: sum(item.numel() for item in value) for key, value in active.items()},
                   "evaluation": measurements}
        (args.work / f"rank{rank}.json").write_text(json.dumps(receipt), encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "test", "qwen", "gemma", "adapter", "work"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--eval-rows", type=int, required=True)
    parser.add_argument("--train-rows", type=int, default=4096, choices=(4096, 8192))
    parser.add_argument("--epochs", type=int, default=1, choices=(1, 2))
    parser.add_argument("--single-only", action="store_true")
    parser.add_argument("--gpu-name", default="T4")
    parser.add_argument("--arm", choices=("soft", "hard"), required=True)
    parser.add_argument("--soft-weight", type=float, choices=(0.0, 0.5), required=True)
    main(parser.parse_args())
