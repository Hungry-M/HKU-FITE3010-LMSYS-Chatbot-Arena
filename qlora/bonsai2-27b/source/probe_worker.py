"""Run the locked Bonsai adapter on one T4 and audit right-padded batching."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from transformers import AutoTokenizer
import transformers
import triton

from arena.llm_f0 import PreferenceEncoder
import packed_model
from packed_model import BonsaiPreference


CUDA_DECODE = r'''
#include <cuda_fp16.h>
extern "C" __global__ void expand(unsigned long long raw_arg, unsigned long long rows_arg,
  unsigned long long out_arg, long long size, int width, int gather, int half_out) {
  const auto raw = reinterpret_cast<const unsigned char*>(raw_arg);
  const auto rows = reinterpret_cast<const long long*>(rows_arg);
  const long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= size) return;
  const long long row = gather ? rows[i / width] : i / width;
  const long long pos = row * width + i % width;
  const long long base = (pos / 128) * 28;
  const int n = pos % 128;
  const int byte = n < 80 ? n % 16 : n < 120 ? 16+(n-80)%8 : 24+(n-120)%2;
  const int digit = n < 80 ? n/16 : n < 120 ? (n-80)/8 : (n-120)/2;
  const int powers[5] = {1, 3, 9, 27, 81};
  const int val = (((raw[base+byte]*powers[digit]) & 255)*3 >> 8)-1;
  const unsigned short bits = raw[base+26] | (raw[base+27] << 8);
  const float decoded = val * __half2float(__ushort_as_half(bits));
  if (half_out) reinterpret_cast<__half*>(out_arg)[i] = __float2half_rn(decoded);
  else reinterpret_cast<float*>(out_arg)[i] = decoded;
}
'''


def fallback_decoder():
    import cupy

    kernel = cupy.RawKernel(CUDA_DECODE, "expand")

    def decode(raw, width, count, dtype, indices=None):
        if dtype not in (torch.float16, torch.float32):
            raise ValueError("PTQ cuCUDA decoder requires FP16 or FP32")
        rows = indices.contiguous() if indices is not None else None
        out = torch.empty((count, width), dtype=dtype, device=raw.device)
        with cupy.cuda.ExternalStream(torch.cuda.current_stream(raw.device).cuda_stream, device_id=raw.device.index):
            size = out.numel()
            kernel(((size + 255) // 256,), (256,),
                   (np.uint64(raw.data_ptr()), np.uint64(rows.data_ptr() if rows is not None else 0),
                    np.uint64(out.data_ptr()), np.int64(size), np.int32(width), np.int32(rows is not None),
                    np.int32(dtype == torch.float16)))
        return out

    return decode


def pack(records, *, batched, max_sequences=4, token_budget=6144):
    if not batched:
        for entry in records:
            yield [entry]
        return
    current = []
    for entry in sorted(records, key=lambda item: (len(item[2]), item[0], item[1])):
        width = len(entry[2])
        if current and (len(current) == max_sequences or width - len(current[0][2]) > 96
                        or (len(current) + 1) * width > token_budget):
            yield current
            current = []
        current.append(entry)
    if current:
        yield current


def batched_logits(model, sequences, device, pad_id):
    # Padding is on the right, outside every retained token's causal context.
    lengths = [len(seq) for seq in sequences]
    width = max(lengths)
    ids = torch.tensor([seq + [pad_id] * (width - len(seq)) for seq in sequences], device=device, dtype=torch.long)
    last = torch.tensor([length - 1 for length in lengths], device=device)
    positions = torch.arange(width, device=device).unsqueeze(0)
    x = model.text.embed_tokens(ids)
    pos_emb = model.text.rotary_emb(x, positions)
    for layer in model.text.layers:
        x = layer(x, pos_emb)
    x = x[torch.arange(len(sequences), device=device), last]
    return model.head(model.text.norm(x).float())


def score_pass(model, records, device, pad_id, batched, max_sequences=4, token_budget=6144):
    measured = {}
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    batches = tokens = padded_tokens = oom_splits = 0

    def forward(group):
        nonlocal batches, tokens, padded_tokens, oom_splits
        sequences = [tokens_ for _, _, tokens_ in group]
        try:
            logits = (batched_logits(model, sequences, device, pad_id) if batched else
                      model(torch.tensor(sequences, device=device, dtype=torch.long)))
        except torch.OutOfMemoryError:
            if len(group) == 1:
                raise
            logits = None
        if logits is None:
            mid = len(group) // 2
            oom_splits += 1
            torch.cuda.empty_cache()
            forward(group[:mid])
            forward(group[mid:])
            return
        probabilities = logits.softmax(-1).cpu().numpy()
        for (ident, order, _), probs in zip(group, probabilities, strict=True):
            measured[(ident, order)] = probs if order == 0 else probs[[1, 0, 2]]
        tokens += sum(map(len, sequences))
        padded_tokens += len(group) * max(map(len, sequences))
        batches += 1

    for group in pack(records, batched=batched, max_sequences=max_sequences, token_budget=token_budget):
        forward(group)
    wall = perf_counter() - start
    return measured, {"sequences": len(records), "batches": batches, "tokens": tokens,
                      "padded_tokens": padded_tokens, "wall_seconds": wall, "oom_splits": oom_splits,
                      "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated(device)}


def choose_backends(model, control, wide, device, pad_id):
    projection_impl = "triton"
    try:
        model.verify_projections()
    except Exception as exc:
        print("Triton PTQ probe failed; checking CUDA parity:", type(exc).__name__, str(exc)[:300], flush=True)
        packed_model.decode = fallback_decoder()
        model.verify_projections()
        projection_impl = "cuda-nvrtc"

    layers = [layer.linear_attn for layer in model.text.layers if hasattr(layer, "linear_attn")]
    torch_impl = layers[0].chunk_gated_delta_rule

    @torch.inference_mode()
    def warm():
        model(torch.tensor([control], dtype=torch.long, device=device)).cpu()
        batched_logits(model, wide, device, pad_id).cpu()

    rule = "fla"
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        for layer in layers:
            layer.chunk_gated_delta_rule = chunk_gated_delta_rule
        warm()
    except Exception as exc:
        print("FLA probe failed; checking PyTorch GDN:", type(exc).__name__, str(exc)[:300], flush=True)
        for layer in layers:
            layer.chunk_gated_delta_rule = torch_impl
        torch.cuda.empty_cache()
        warm()
        rule = "pytorch"
    torch.cuda.synchronize(device)
    return projection_impl, rule


def device_for_rank(rank, gpu_name="T4"):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    if torch.cuda.device_count() != 2 or gpu_name not in torch.cuda.get_device_name(rank):
        raise RuntimeError(f"This benchmark requires two {gpu_name} GPUs")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    return device


def load_frozen(root, base, device):
    start = perf_counter()
    model_dir = root / "tokenizers/bonsai"
    model = BonsaiPreference(base, model_dir / "config.json", device)
    trainable = model.trainable()
    weights = torch.load(root / "adapter.pt", weights_only=True, map_location="cpu")
    if set(trainable) != set(weights):
        raise ValueError("Adapter parameter names differ from the Farm model")
    with torch.no_grad():
        for key, param in trainable.items():
            param.copy_(weights[key])
    loaded = perf_counter() - start
    del weights
    model.eval().requires_grad_(False)
    tokenizer, qwen, gemma = (AutoTokenizer.from_pretrained(root / "tokenizers" / name, local_files_only=True)
                             for name in ("bonsai", "qwen", "gemma"))
    tokenizer.bos_token_id = model.bos
    encoder = PreferenceEncoder(tokenizer, qwen, 1536)
    encoder.tokenizers = (tokenizer, qwen, gemma)
    return model, encoder, tokenizer.pad_token_id, loaded


def timing_cases(rows):
    counts = Counter()
    for row in rows:
        key = row["split"], row["bucket"]
        if counts[key] < 24:
            counts[key] += 1
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank", type=int, choices=(0, 1))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--fast-only", action="store_true")
    parser.add_argument("--max-batch", type=int, choices=(4, 8), default=4)
    parser.add_argument("--token-budget", type=int, choices=(6144, 8192), default=6144)
    parser.add_argument("--gpu-name", default="T4")
    args = parser.parse_args()
    root = args.work
    device = device_for_rank(args.rank, args.gpu_name)
    model, encoder, pad_id, loaded = load_frozen(root, args.base, device)
    with (root / "probe.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(row) for row in f]
        cases = (list(timing_cases(rows)) if args.fast_only else rows)[args.rank::2]
    start = perf_counter()
    one, other = [], []
    for case in cases:
        ident = case["id"]
        order = sha256(ident.encode()).digest()[0] & 1
        for collection, leg in ((one, order), (other, order ^ 1)):
            input_ids = encoder.encode(case["prompt"], case["response_a"], case["response_b"], 0, swap=bool(leg)).input_ids
            collection.append((ident, leg, input_ids))
    encoded = perf_counter() - start
    start = perf_counter()
    batched_singles = list(pack(one, batched=True))
    wide = max(batched_singles, key=lambda group: len(group) * max(len(row[2]) for row in group))
    if pad_id is None:
        raise ValueError("The frozen Bonsai tokenizer has no pad token")
    projection, gated_rule = choose_backends(model, wide[-1][2], [row[2] for row in wide], device, pad_id)
    warmup = perf_counter() - start
    print(f"rank {args.rank}: {projection}, {gated_rule}; loading {loaded:.1f}s, encoding {encoded:.1f}s, warm-up {warmup:.1f}s", flush=True)
    with torch.inference_mode():
        results, timings = {}, {}
        for source in ("official_eval", "external_eval"):
            ids = {r["id"] for r in cases if r["split"] == source}
            primary, complement = ([e for e in group if e[0] in ids] for group in (one, other))
            plans = (("batched_primary", primary, True), ("batched_double", primary + complement, True))
            if not args.fast_only:
                plans = (("primary", primary, False), ("complement", complement, False)) + plans
            for mode, entries, use_batch in plans:
                values, stat = score_pass(model, entries, device, pad_id, use_batch, args.max_batch, args.token_budget)
                results.setdefault(mode, {}).update(values)
                timings.setdefault(source, {})[mode] = stat
                print(f"rank {args.rank} {source} {mode}: {len(entries)} forwards in {stat['wall_seconds']:.2f}s", flush=True)

    orders = {ident: order for ident, order, _ in one}
    mode_keys = (("primary", 0), ("complement", 1), ("batched_primary", 0), ("batched_double", 0), ("batched_double", 1))
    mode_keys = [item for item in mode_keys if item[0] in results]
    columns = ("id", "order", *(f"{mode}_{leg}_{name}" for mode, leg in mode_keys for name in ("A", "B", "tie")))
    with (root / f"predictions-{args.rank}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for case in cases:
            ident = case["id"]
            order = orders[ident]
            row = [value for mode, leg in mode_keys for value in results[mode][(ident, order ^ leg)]]
            writer.writerow([ident, order, *row])
    stats = {"rank": args.rank, "rows": len(cases), "gpu": torch.cuda.get_device_name(device),
             "max_batch": args.max_batch, "token_budget": args.token_budget,
             "projection_backend": projection, "gated_delta_backend": gated_rule, "load_seconds": loaded,
             "encode_seconds": encoded, "warmup_seconds": warmup,
             "versions": {"torch": torch.__version__, "triton": triton.__version__, "transformers": transformers.__version__},
             "timings": timings}
    (root / f"rank-{args.rank}.json").write_text(json.dumps(stats), encoding="utf-8")


if __name__ == "__main__":
    main()
