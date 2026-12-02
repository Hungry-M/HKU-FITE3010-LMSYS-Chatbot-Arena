"""Score one shard of the locked 27B teacher rows with dynamic PTQ batches."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from competition_worker import LABEL_COLUMNS, checkpoints, entries
from probe_worker import choose_backends, device_for_rank, load_frozen, pack, score_pass


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main(args):
    start = perf_counter()
    lock = json.loads((args.work / "pilot-lock.json").read_bytes())
    teacher = lock["teacher"]
    if (teacher["tokens"], teacher["orders"]) != (1536, "ab_ba_mean"):
        raise ValueError("The frozen scorer requires the 1536-token double-order teacher")
    source = args.work / "teacher-input.csv"
    if digest(source) != lock["files"][source.name]:
        raise ValueError("Teacher input differs from the pilot lock")
    csv.field_size_limit(100_000_000)
    with source.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != lock["train_rows"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Unexpected teacher sample count or duplicate IDs")
    rows = rows[args.rank::2]

    device = device_for_rank(args.rank, gpu_name="RTX 3090")
    model, encoder, pad_id, loaded = load_frozen(args.work, args.base, device)
    if pad_id is None:
        raise ValueError("The frozen teacher tokenizer has no pad token")
    out = args.work / f"teacher-rank{args.rank}.csv"
    pending = out.with_suffix(".csv.pending")
    reports = []
    max_batch, token_budget = 8, 8192
    with pending.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", *LABEL_COLUMNS))
        for block in checkpoints(iter(rows), size=192):
            t0 = perf_counter()
            records, requested = entries(encoder, block, double=True)
            encode_seconds = perf_counter() - t0
            if not reports:
                wide = max(pack(records, batched=True, max_sequences=max_batch, token_budget=token_budget),
                           key=lambda group: len(group) * max(len(x[2]) for x in group))
                backend, gating = choose_backends(model, wide[-1][2], [item[2] for item in wide], device, pad_id)
                print(f"rank {args.rank}: {backend}/{gating}, model loaded in {loaded:.2f}s", flush=True)
            with torch.inference_mode():
                probabilities, metrics = score_pass(model, records, device, pad_id, True, max_batch, token_budget)
            for sample_id, orders in requested.items():
                p = np.mean([probabilities[sample_id, order] for order in orders], axis=0, dtype=np.float64)
                if not np.isfinite(p).all() or (p < 0).any() or abs(p.sum() - 1.) > 1e-6:
                    raise ValueError("Invalid double-order teacher probabilities")
                writer.writerow((sample_id, *p))
            reports.append({**metrics, "encode_seconds": encode_seconds, "rows": len(block)})
            stream.flush()
            print(json.dumps({"rank": args.rank, "completed": sum(row["rows"] for row in reports),
                              "total": len(rows), "forward_seconds": metrics["wall_seconds"],
                              "peak_reserved_bytes": metrics["peak_reserved_bytes"], "oom_splits": metrics["oom_splits"]}),
                  flush=True)
    pending.replace(out)
    receipt = {"rank": args.rank, "teacher": teacher, "input_sha256": lock["files"][source.name], "rows": len(rows),
               "predictions_sha256": digest(out), "max_batch": max_batch, "token_budget": token_budget,
               "projection_backend": backend, "gated_delta_backend": gating, "load_seconds": loaded,
               "wall_seconds": perf_counter() - start, "blocks": reports}
    (args.work / f"teacher-rank{args.rank}.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank", type=int, choices=(0, 1), required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    main(parser.parse_args())
