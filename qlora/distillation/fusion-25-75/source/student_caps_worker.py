"""Compare complete double-order student inference at fixed context caps."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from time import perf_counter

import pandas as pd
from peft import PeftModel
import torch
import torch.distributed as dist
from transformers import AutoTokenizer

from arena.data import PROMPT_COLUMNS
from arena.gemma4_f0_plan import average_answer_orders
from arena.gemma4_qlora import _predict
from arena.llm_f0 import PreferenceEncoder
from arena.qwen_f0_cli import QWEN_SETTINGS
from arena.qwen_f0_model import load_qwen_base
from qwen_batch_worker import probability_table, record_mode, run_forward


def run(args, rank, device):
    started = perf_counter()
    frame = pd.read_csv(args.test, dtype=str, keep_default_na=False, usecols=["id", *PROMPT_COLUMNS])
    if len(frame) != args.rows or not frame.id.is_unique:
        raise ValueError("Unexpected student evaluation panel")
    rows = frame.iloc[rank::2]
    qwen = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
    gemma = AutoTokenizer.from_pretrained(args.gemma, local_files_only=True)
    model = PeftModel.from_pretrained(
        load_qwen_base({**QWEN_SETTINGS, "qwen_snapshot": str(args.qwen)}, device, torch.float16, gradient_checkpointing=False),
        args.adapter, is_trainable=False).eval()
    torch.cuda.synchronize(device)
    loaded = perf_counter()
    stats = {"rank": rank, "rows": len(rows), "load_seconds": loaded - started, "modes": {}}
    baseline = args.caps[0]
    original = None
    for limit in args.caps:
        key = f"cap{limit}"
        begin = perf_counter()
        encoder = PreferenceEncoder(qwen, gemma, limit)
        sequences = [[encoder.encode(*row, 0, swap=swap) for swap in (False, True)]
                     for row in rows.loc[:, PROMPT_COLUMNS].itertuples(index=False, name=None)]
        ordered = sorted(((i, flip, packed) for i, pair in enumerate(sequences) for flip, packed in enumerate(pair)),
                         key=lambda entry: len(entry[2].input_ids), reverse=True)
        encoded = perf_counter()
        if limit == baseline:
            original = sequences
            _predict(model, [ordered[-1][2]], qwen.pad_token_id, device, batch_size=1)
            torch.cuda.synchronize(device)
        probs, report = run_forward("near12288", model, ordered, len(rows), qwen.pad_token_id, device)
        result = probability_table(average_answer_orders(probs[:, 0], probs[:, 1]), rows.id.to_numpy())
        result["input_tokens"] = [sum(len(packed.input_ids) for packed in pair) for pair in sequences]
        if limit != baseline:
            result["changed"] = [any(x.input_ids != y.input_ids for x, y in zip(reference, candidate, strict=True))
                                 for reference, candidate in zip(original, sequences, strict=True)]
        output = result.drop(columns="input_tokens") if len(args.caps) == 1 else result
        output.to_csv(args.work / f"{key}-rank{rank}.csv", index=False)
        stats["modes"][key] = {**report, "encode_seconds": encoded - begin,
                               "input_tokens": int(result["input_tokens"].sum())}
        record_mode(key, report, rank)
    (args.work / f"rank{rank}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("test", "work", "adapter", "qwen", "gemma"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--gpu-name", default="RTX 3090")
    parser.add_argument("--caps", type=int, nargs="+", default=(1536, 1280))
    args = parser.parse_args()
    if any(cap <= 0 for cap in args.caps) or list(args.caps) != sorted(set(args.caps), reverse=True):
        parser.error("--caps needs distinct positive token limits in descending order")
    rank = int(os.environ["LOCAL_RANK"])
    if rank not in (0, 1) or int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("Expected two local workers")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if args.gpu_name not in torch.cuda.get_device_name(device) or torch.__version__ != "2.10.0+cu126":
        raise ValueError("Unexpected device or Torch runtime")
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        run(args, rank, device)
    finally:
        dist.destroy_process_group()
