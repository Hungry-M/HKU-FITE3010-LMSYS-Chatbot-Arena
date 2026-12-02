"""Run the native Bonsai rank on the frozen 192-row single-order panel."""

from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import gguf
import numpy as np
from transformers import AutoTokenizer

from arena.llm_f0 import PreferenceEncoder


MAX_BATCH = 8
TOKEN_BUDGET = 8192


def shard(root, rank):
    counts = Counter()
    rows = []
    for line in (root / "probe.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        key = row["split"], row["bucket"]
        if counts[key] < 24:
            rows.append(row)
            counts[key] += 1
    if len(rows) != 192 or len({x["id"] for x in rows}) != 192:
        raise ValueError("Native benchmark panel differs from the frozen 192 rows")
    return rows[rank::2]


def groups(records):
    block = []
    for row in sorted(records, key=lambda r: (len(r["tokens"]), r["id"])):
        width = len(row["tokens"])
        if block and (len(block) == MAX_BATCH or (len(block) + 1) * width > TOKEN_BUDGET
                      or width - len(block[0]["tokens"]) > 96):
            yield block
            block = []
        block.append(row)
    if block:
        yield block


def classify(worker, rows):
    payload = [str(len(rows))]
    for row in rows:
        tokens = row["tokens"]
        payload.append(f"{len(tokens)} " + " ".join(map(str, tokens)))
    worker.stdin.write("\n".join(payload) + "\n")
    worker.stdin.flush()
    header = worker.stdout.readline().split()
    if len(header) != 3 or header[:2] != ["BATCH", str(len(rows))]:
        raise RuntimeError(f"Native classifier stopped while scoring {len(rows)} rows")
    result = {}
    for row in rows:
        p = np.fromstring(worker.stdout.readline(), sep=" ")
        if p.shape != (3,) or not np.isfinite(p).all() or (p <= 0).any() or abs(p.sum() - 1) > 1e-6:
            raise RuntimeError("Invalid probabilities from native classifier")
        result[row["id"]] = p[[1, 0, 2]] if row["order"] else p
    return result, float(header[2])


def smoke(worker, rows, reference, rank):
    probes = []
    for split in ("official_eval", "external_eval"):
        ordered = sorted((row for row in rows if row["split"] == split), key=lambda row: len(row["tokens"]))
        probes.extend((ordered[0], ordered[-1]))
    serial = {}
    for row in probes:
        p, _ = classify(worker, [row])
        serial.update(p)
    together, _ = classify(worker, probes)
    notes = []
    for row in probes:
        ident = row["id"]
        expected = np.array(reference[ident])
        notes.append({"id": ident, "tokens": len(row["tokens"]), "baseline": expected.tolist(),
                      "native": serial[ident].tolist(), "native_batch": together[ident].tolist(),
                      "max_abs_probability_delta": float(np.max(np.abs(serial[ident] - expected))),
                      "batch_delta": float(np.max(np.abs(serial[ident] - together[ident])))})
    print(json.dumps({"rank": rank, "native_smoke": notes}), flush=True)
    return notes


def main(rank, root, base, program, backend):
    reference = json.loads((root / "native-reference.json").read_bytes())
    start = perf_counter()
    tokenizer, qwen, gemma = (AutoTokenizer.from_pretrained(root / "tokenizers" / name, local_files_only=True)
                             for name in ("bonsai", "qwen", "gemma"))
    fields = gguf.GGUFReader(base).fields
    tokenizer.bos_token_id = (int(fields["tokenizer.ggml.bos_token_id"].contents())
                              if fields["tokenizer.ggml.add_bos_token"].contents() else None)
    encoder = PreferenceEncoder(tokenizer, qwen, 1536)
    encoder.tokenizers = (tokenizer, qwen, gemma)
    rows = shard(root, rank)
    input_setup = perf_counter() - start
    start = perf_counter()
    for row in rows:
        digest = hashlib.sha256(row["id"].encode()).digest()
        row["order"] = digest[0] & 1
        encoded = encoder.encode(row["prompt"], row["response_a"], row["response_b"], 0, swap=bool(row["order"]))
        row["tokens"] = encoded.input_ids
    encoded = perf_counter() - start
    token_sha256 = hashlib.sha256(json.dumps([(row["id"], row["order"], row["tokens"]) for row in rows],
                                            separators=(",", ":")).encode()).hexdigest()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if len(visible) != 2:
        raise ValueError(f"Expected two assigned CUDA devices, got {len(visible)}")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": visible[rank]}
    worker = subprocess.Popen([program, base, root / "bonsai-r16.gguf", root / "classification-head.bin", backend,
                               os.environ.get("NATIVE_UBATCH", "512")],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
    result, timings = {}, {}
    try:
        ready = worker.stdout.readline().split()
        if len(ready) != 2 or ready[0] != "READY":
            raise RuntimeError("Native classifier did not load its CUDA model and LoRA")
        notes = smoke(worker, rows, reference, rank)
        (root / f"native-smoke-{rank}.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
        if max(n["max_abs_probability_delta"] for n in notes) > .035 or max(n["batch_delta"] for n in notes) > .015:
            raise RuntimeError("Native classifier failed the initial probability parity check")
        for split in ("official_eval", "external_eval"):
            subset = [row for row in rows if row["split"] == split]
            start = perf_counter()
            forward, count = 0., 0
            for group in groups(subset):
                values, secs = classify(worker, group)
                result.update(values)
                forward += secs
                count += 1
            timings[split] = {"rows": len(subset), "seconds": perf_counter() - start,
                              "forward_seconds": forward, "tokens": sum(len(row["tokens"]) for row in subset),
                              "batches": count}
            print(json.dumps({"rank": rank, "split": split, **timings[split]}), flush=True)
        worker.stdin.write("0\n")
        worker.stdin.flush()
        worker.wait(timeout=25)
        if worker.returncode:
            raise RuntimeError(f"Native worker exited {worker.returncode}")
    finally:
        if worker.poll() is None:
            worker.terminate()
            worker.wait(timeout=20)

    with (root / f"native-predictions-{rank}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("id", "order", "tokens", "p_A", "p_B", "p_tie"))
        for row in rows:
            writer.writerow((row["id"], row["order"], len(row["tokens"]), *result[row["id"]]))
    report = {"rank": rank, "rows": len(rows), "token_sha256": token_sha256, "input_setup_seconds": input_setup,
              "encode_seconds": encoded, "load_seconds": float(ready[1]),
              "timings": timings}
    (root / f"native-rank-{rank}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(int(sys.argv[1]), *map(Path, sys.argv[2:]))
