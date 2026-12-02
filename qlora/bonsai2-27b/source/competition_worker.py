"""Apply a single frozen order policy to one competition test shard."""

import argparse
import csv
from hashlib import sha256
from itertools import islice
from pathlib import Path

import torch

from probe_worker import choose_backends, device_for_rank, load_frozen, pack, score_pass


LABEL_COLUMNS = ("winner_model_a", "winner_model_b", "winner_tie")


def checkpoints(rows, size=384):
    while block := list(islice(rows, size)):
        yield block


def entries(encoder, rows, double):
    records = []
    expected = {}
    for row in rows:
        ident = row["id"]
        leg = sha256(ident.encode()).digest()[0] & 1
        orders = (leg, leg ^ 1) if double else (leg,)
        expected[ident] = orders
        for order in orders:
            encoded = encoder.encode(row["prompt"], row["response_a"], row["response_b"], 0, swap=bool(order))
            records.append((ident, order, encoded.input_ids))
    return records, expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("mode", choices=("primary", "batched_primary", "serial_double", "batched_double"))
    parser.add_argument("work", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("test", type=Path)
    parser.add_argument("--wide-batch", action="store_true")
    args = parser.parse_args()
    device = device_for_rank(args.rank)
    model, encoder, pad_id, _ = load_frozen(args.work, args.base, device)
    if pad_id is None:
        raise ValueError("The frozen Bonsai tokenizer has no pad token")
    double = args.mode.endswith("double")
    batched = args.mode.startswith("batched")
    max_batch, token_budget = (8, 8192) if args.wide_batch else (4, 6144)
    validated = False
    out = args.work / f"predictions-{args.rank}.csv"
    with args.test.open(encoding="utf-8", newline="") as source, out.open("w", encoding="utf-8", newline="") as target:
        rows = islice(csv.DictReader(source), args.rank, None, 2)
        writer = csv.writer(target)
        writer.writerow(("id", *LABEL_COLUMNS))
        for block in checkpoints(rows):
            records, ordered = entries(encoder, block, double)
            if not validated:
                group = max(pack(records, batched=batched, max_sequences=max_batch, token_budget=token_budget),
                            key=lambda items: len(items) * max(len(x[2]) for x in items))
                projection, gating = choose_backends(model, group[-1][2], [r[2] for r in group], device, pad_id)
                print(f"rank {args.rank}: {projection}/{gating}", flush=True)
                validated = True
            with torch.inference_mode():
                predictions, _ = score_pass(model, records, device, pad_id, batched, max_batch, token_budget)
            for ident, orders in ordered.items():
                p = sum(predictions[ident, leg].astype("float64") for leg in orders) / len(orders)
                writer.writerow((ident, *p.tolist()))


if __name__ == "__main__":
    main()
