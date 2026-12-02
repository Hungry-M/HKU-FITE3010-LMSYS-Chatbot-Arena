"""Reload a Gemma F0 adapter and emit ID-aligned probabilities for either answer order."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.gemma4_f0_cli import PACKAGES, SETTINGS, SPLIT
from arena.gemma4_f0_plan import check_train_csv
from arena.llm_f0 import PreferenceEncoder, load_f0, score_f0_rows


def predict_shard(validation, adapter, work, order):
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoTokenizer

    from arena.gemma4_qlora import _encode_rows, _load_base, _predict
    from arena.gemma4_smoke_cli import _check_versions, _load_tokenizer

    _check_versions(PACKAGES)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world not in (1, 2) or not 0 <= rank < world or int(os.environ.get("RANK", "0")) != rank:
        raise ValueError("Use one worker or two workers on the same node")
    if torch.cuda.device_count() < world:
        raise RuntimeError("Expected a CUDA device for each F0 inference worker")
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    settings = {
        **SETTINGS, "gemma_snapshot": os.environ.get("FITE3010_GEMMA_SNAPSHOT"),
        "qwen_snapshot": os.environ.get("FITE3010_QWEN_SNAPSHOT"),
    }
    gemma = _load_tokenizer(AutoTokenizer, settings, "gemma_snapshot", "model_id", "revision")
    qwen = _load_tokenizer(AutoTokenizer, settings, "qwen_snapshot", "comparison_model_id", "comparison_revision")
    gemma.padding_side = settings["padding_side"]
    encoder = PreferenceEncoder(gemma, qwen, max_tokens=settings["max_tokens"])
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as checkpoint:
        keys = checkpoint.keys()
        if not any(".score." in key for key in keys) or not any(".lora_" in key for key in keys):
            raise ValueError("Expected both a saved classification head and LoRA weights")
    classifier = _load_base(settings, device, torch.float16, gradient_checkpointing=False)
    if gemma.pad_token_id is None or classifier.config.pad_token_id != gemma.pad_token_id:
        raise ValueError("Gemma tokenizer and model padding IDs must agree")
    model = PeftModel.from_pretrained(classifier, adapter, is_trainable=False)
    model.eval()
    torch.cuda.synchronize(device)
    started = perf_counter()
    shard = validation.iloc[rank::world]
    values = np.empty((len(shard), len(LABEL_COLUMNS)), dtype=np.float32)
    for start in range(0, len(shard), 128):
        frame = shard.iloc[start:start + 128]
        swaps = np.full(len(frame), order == "ba", dtype=bool)
        rows = _encode_rows(frame, encoder, swaps)
        values[start:start + len(frame)] = _predict(
            model, rows, gemma.pad_token_id, device, batch_size=1,
        ).numpy()
        if (start + len(frame)) % 1024 == 0 or start + len(frame) == len(shard):
            print(f"F0 {order.upper()} rank {rank}: {start + len(frame)}/{len(shard)} rows", flush=True)
    output = pd.DataFrame(values, columns=LABEL_COLUMNS)
    output.insert(0, ID_COLUMN, shard[ID_COLUMN].to_numpy())
    output.to_csv(work / f"{order}-rank-{rank}.csv", index=False)
    print(json.dumps({"order": order, "rank": rank, "rows": len(shard),
                      "gpu": torch.cuda.get_device_name(rank), "seconds": perf_counter() - started}), flush=True)


def collect_shards(validation, work, order, workers, output):
    frames = [pd.read_csv(work / f"{order}-rank-{rank}.csv") for rank in range(workers)]
    predictions = pd.concat(frames, ignore_index=True)
    scoring = predictions
    if order == "ba":
        first, second, _ = LABEL_COLUMNS
        scoring = predictions.copy()
        scoring[[first, second]] = predictions[[second, first]].to_numpy()
    loss = score_f0_rows(validation, scoring)
    # Persist B/A in its native order for auditing. The comparison swaps it back.
    predictions.set_index(ID_COLUMN).loc[validation[ID_COLUMN]].reset_index().to_csv(output, index=False)
    print(json.dumps({"order": order, "validation_rows": len(validation), "aligned_log_loss": loss}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("predict", "collect"))
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--order", choices=("ab", "ba"), required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.action == "predict" and args.adapter is None:
        parser.error("predict requires --adapter")
    if args.action == "collect" and args.output is None:
        parser.error("collect requires --output")
    check_train_csv(args.train_csv)
    _, validation = load_f0(args.train_csv, SPLIT)
    if args.action == "predict":
        args.work_dir.mkdir(parents=True, exist_ok=True)
        predict_shard(validation, args.adapter, args.work_dir, args.order)
    else:
        collect_shards(validation, args.work_dir, args.order, args.workers, args.output)


if __name__ == "__main__":
    main()
