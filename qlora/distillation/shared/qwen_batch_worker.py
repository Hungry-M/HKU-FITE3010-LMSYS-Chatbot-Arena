"""Benchmark arithmetic-preserving Qwen R batch schedules on two Tesla T4 workers."""

import argparse
from collections import defaultdict
from datetime import timedelta
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from peft import PeftModel
from transformers import AutoTokenizer

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
from arena.gemma4_f0_plan import average_answer_orders
from arena.gemma4_qlora import _predict
from arena.llm_f0 import PreferenceEncoder
from arena.qwen_f0_cli import QWEN_SETTINGS
from arena.qwen_f0_model import load_qwen_base
from qwen_batch_schedule import MODES, groups
from qwen_order_policy import primary_order, select_second


def run_forward(mode, model, ordered, row_count, pad_id, device, *, deadline=None, priority=None):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    profile = defaultdict(lambda: [0, 0.0])
    probabilities = np.full((row_count, 2, 3), np.nan, dtype=np.float32)
    oom_retries = 0
    padded_tokens = 0

    def predict(group):
        nonlocal oom_retries, padded_tokens
        packed = [entry[2] for entry in group]
        start = perf_counter()
        try:
            result = _predict(model, packed, pad_id, device, batch_size=len(group)).numpy()
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise
        else:
            elapsed = perf_counter() - start
            width = max(len(row.input_ids) for row in packed)
            shape = f"{((width + 127) // 128) * 128}x{len(group)}"
            profile[shape][0] += 1
            profile[shape][1] += elapsed
            padded_tokens += width * len(group)
            for (row, order, _), value in zip(group, result, strict=True):
                probabilities[row, order] = value
            return
        oom_retries += 1
        torch.cuda.empty_cache()
        split = len(group) // 2
        predict(group[:split])
        predict(group[split:])

    torch.cuda.synchronize(device)
    dist.barrier()
    t0 = perf_counter()
    batches = groups(ordered, mode)
    if priority is not None:
        batches = sorted(batches, key=lambda group: min(priority[i] for i, _, _ in group))
    for group in batches:
        if deadline is not None and perf_counter() >= deadline:
            break
        predict(group)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - t0
    peak = torch.cuda.max_memory_reserved(device)
    dist.barrier()
    finished = int(np.isfinite(probabilities).all(axis=2).sum())
    report = {"rows": row_count, "sequences": len(ordered), "finished_sequences": finished,
              "cut_short": finished < len(ordered), "forward_wall_seconds": elapsed, "peak_reserved_bytes": peak,
              "padded_tokens": padded_tokens, "oom_retries": oom_retries,
              "batches": sum(v[0] for v in profile.values()), "batch_count_and_seconds_by_shape": profile}
    return probabilities, report


def probability_table(values, ids):
    normalized = values.astype(np.float64)
    if not np.isfinite(normalized).all() or (normalized < 0).any() or not np.allclose(normalized.sum(1), 1, atol=1e-6):
        raise ValueError("Invalid Qwen probabilities")
    normalized /= normalized.sum(1, keepdims=True)
    output = pd.DataFrame(normalized, columns=LABEL_COLUMNS)
    output.insert(0, "id", ids)
    return output


def record_mode(mode, report, rank):
    elapsed = report["forward_wall_seconds"]
    print(json.dumps({"rank": rank, "mode": mode, "seconds": elapsed, "batches": report["batches"],
                      "peak_reserved_bytes": report["peak_reserved_bytes"], "oom_retries": report["oom_retries"]}), flush=True)


def run_mode(mode, model, ordered, rows, pad_id, device, work, rank):
    probabilities, report = run_forward(mode, model, ordered, len(rows), pad_id, device)
    blended = average_answer_orders(probabilities[:, 0], probabilities[:, 1])
    probability_table(blended, rows.id.to_numpy()).to_csv(work / f"{mode}-rank{rank}.csv", index=False)
    record_mode(mode, report, rank)
    return report


def run_orders(model, ordered, rows, pad_id, device, args, rank, stats):
    n = len(rows)
    original_ids = rows.id.to_numpy()
    first = np.array([primary_order(sample_id) for sample_id in original_ids])
    other = 1 - first
    packed_first = [entry for entry in ordered if entry[1] == first[entry[0]]]
    packed_other = [entry for entry in ordered if entry[1] == other[entry[0]]]
    lengths = np.zeros(n, dtype=np.int64)
    for index, _, row in packed_other:
        lengths[index] = len(row.input_ids)

    def run(stage, packed, orders, mask, *, deadline=None, priority=None):
        values, report = run_forward(args.schedule, model, packed, n, pad_id, device, deadline=deadline, priority=priority)
        indices = np.flatnonzero(mask)
        chosen = values[indices, orders[indices]].copy()
        if deadline is not None:
            finished = np.isfinite(chosen).all(axis=1)
            indices, chosen = indices[finished], chosen[finished]
        flipped = orders[indices] == 1
        chosen[flipped] = chosen[flipped][:, [1, 0, 2]]
        table = probability_table(chosen, original_ids[indices])
        table["primary_order"] = first[indices]
        table["complement_tokens"] = lengths[indices]
        table.to_csv(args.work / f"{stage}-rank{rank}.csv", index=False)
        stats["modes"][stage] = report
        (args.work / f"rank{rank}.json").write_text(json.dumps(stats), encoding="utf-8")
        record_mode(stage, report, rank)
        return table.loc[:, LABEL_COLUMNS].to_numpy()

    all_rows = np.ones(n, dtype=bool)
    if args.complement_only:
        run("complement", packed_other, other, all_rows)
        return
    p0 = run("primary", packed_first, first, all_rows)
    if args.budgets is None:
        run("complement", packed_other, other, all_rows)
    deadline = args.second_deadline
    top_two = np.partition(p0, -2, axis=1)[:, -2:]
    priority = top_two[:, 1] - top_two[:, 0] if deadline is not None else None
    for budget in args.budgets if args.budgets is not None else (10,):
        if budget == 0:
            continue
        selected = select_second(p0, lengths, budget / 100)
        run(f"select{budget}", [entry for entry in packed_other if selected[entry[0]]], other, selected,
            deadline=deadline, priority=priority)


def main(args):
    rank = int(os.environ["LOCAL_RANK"])
    if rank not in (0, 1) or int(os.environ["WORLD_SIZE"]) != 2:
        raise ValueError("Expected two local workers")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if args.gpu_name not in torch.cuda.get_device_name(device) or torch.__version__ != "2.10.0+cu126":
        raise ValueError("Unexpected device or Torch runtime")
    dist.init_process_group("gloo", timeout=timedelta(minutes=30))
    try:
        t0 = perf_counter()
        test = pd.read_csv(args.test, dtype={"id": str}, usecols=["id", *PROMPT_COLUMNS])
        if len(test) != args.rows or not test.id.is_unique:
            raise ValueError("Unexpected Qwen evaluation row count or duplicate IDs")
        rows = test.iloc[rank::2]
        settings = {**QWEN_SETTINGS, "qwen_snapshot": str(args.qwen)}
        meta = json.loads((args.adapter / "adapter_config.json").read_bytes())
        if (meta["base_model_name_or_path"], meta["revision"]) != (settings["model_id"], settings["revision"]):
            raise ValueError("Qwen adapter is mismatched with the pinned base")
        qwen = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
        gemma = AutoTokenizer.from_pretrained(args.gemma, local_files_only=True)
        encoder = PreferenceEncoder(qwen, gemma, 1536)
        model = PeftModel.from_pretrained(load_qwen_base(settings, device, torch.float16, gradient_checkpointing=False),
                                          args.adapter, is_trainable=False).eval()
        torch.cuda.synchronize(device)
        loaded = perf_counter()
        ordered = []
        primary_only = args.order_policy and args.budgets == [0]
        for index, row in enumerate(rows.loc[:, PROMPT_COLUMNS].itertuples(index=False, name=None)):
            if primary_only:
                order = primary_order(rows.id.iloc[index])
                orders = (1 - order if args.complement_only else order,)
            else:
                orders = (0, 1)
            for order in orders:
                pack = encoder.encode(*row, 0, swap=bool(order))
                ordered.append((index, order, pack))
        ordered.sort(key=lambda entry: len(entry[2].input_ids), reverse=True)
        encoded = perf_counter()
        _predict(model, [ordered[-1][2]], qwen.pad_token_id, device, batch_size=1)
        torch.cuda.synchronize(device)
        print(f"Rank {rank} ready, load {loaded-t0:.1f}s encode {encoded-loaded:.1f}s", flush=True)
        stats = {"rank": rank, "gpu": torch.cuda.get_device_name(device),
                 "load_seconds": loaded - t0, "encode_seconds": encoded - loaded,
                 "input_tokens": sum(len(x[2].input_ids) for x in ordered), "modes": {}}
        if args.order_policy:
            run_orders(model, ordered, rows, qwen.pad_token_id, device, args, rank, stats)
        else:
            for mode in args.double_schedules or MODES:
                stats["modes"][mode] = run_mode(mode, model, ordered, rows, qwen.pad_token_id, device, args.work, rank)
                (args.work / f"rank{rank}.json").write_text(json.dumps(stats), encoding="utf-8")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("test", "qwen", "gemma", "adapter", "work"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--order-policy", action="store_true")
    parser.add_argument("--complement-only", action="store_true")
    parser.add_argument("--gpu-name", default="T4")
    parser.add_argument("--schedule", choices=("near8192", "near12288"), default="near8192")
    parser.add_argument("--double-schedules", nargs="+", choices=(*MODES, "near12288"))
    parser.add_argument("--budgets", nargs="+", type=int, choices=range(101))
    parser.add_argument("--second-deadline", type=float)
    parser.add_argument("--rows", default=1024, type=int)
    args = parser.parse_args()
    if args.complement_only and (not args.order_policy or args.budgets != [0]):
        parser.error("--complement-only requires --order-policy --budgets 0")
    if args.double_schedules and args.order_policy:
        parser.error("--double-schedules runs complete A/B averages")
    main(args)
