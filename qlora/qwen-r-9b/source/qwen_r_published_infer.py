"""Score the mounted competition test set offline with the trained F0 adapter."""

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from transformers import AutoTokenizer

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS
from arena.gemma4_qlora import _predict
from arena.gemma4_f0_plan import average_answer_orders
from arena.llm_f0 import PackedPreference, PreferenceEncoder
from arena.qwen_f0_cli import QWEN_SETTINGS
from arena.qwen_f0_model import load_qwen_base


def score_shard(args):
    test = pd.read_csv(args.test, usecols=["id", *PROMPT_COLUMNS], dtype={"id": "string"})
    if test.empty or test["id"].isna().any() or test["id"].duplicated().any():
        raise ValueError("Competition test IDs must be unique and nonempty")
    rows = test.iloc[args.shard::2]
    settings = {**QWEN_SETTINGS, "qwen_snapshot": str(args.qwen)}
    qwen_tokenizer = AutoTokenizer.from_pretrained(args.qwen, local_files_only=True)
    gemma_tokenizer = AutoTokenizer.from_pretrained(args.gemma, local_files_only=True)
    encoder = PreferenceEncoder(qwen_tokenizer, gemma_tokenizer, 1536)
    metadata = json.loads((args.adapter / "adapter_config.json").read_text())
    if (metadata.get("base_model_name_or_path"), metadata.get("revision")) != (settings["model_id"], settings["revision"]):
        raise ValueError("F0 adapter is not compatible with the pinned base")
    device = torch.device("cuda", 0)
    print(f"Shard {args.shard}: {len(rows)} rows on {torch.cuda.get_device_name(device)}", flush=True)
    backbone = load_qwen_base(settings, device, torch.float16, gradient_checkpointing=False)
    model = PeftModel.from_pretrained(backbone, args.adapter, is_trainable=False).eval()

    # Match lengths exactly so batching adds no padding, then restore test row order.
    probs = np.full((len(rows), 2, 3), np.nan, dtype=np.float32)
    buckets = collections.defaultdict(list)
    for index, row in enumerate(rows.itertuples(index=False)):
        inputs = (row.prompt, row.response_a, row.response_b, 0)
        for order in (0, 1):
            item = encoder.encode(*inputs, swap=bool(order))
            tokens = np.asarray(item.input_ids, dtype=np.int32)
            buckets[len(tokens)].append((index, order, tokens))
    print(f"Shard {args.shard}: tokenized {len(rows)} rows", flush=True)

    def predict(group):
        packed = [PackedPreference(ids.tolist(), 0, False, 0) for _, _, ids in group]
        try:
            output = _predict(model, packed, qwen_tokenizer.pad_token_id, device, batch_size=len(group))
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise
        else:
            for (index, order, _), row in zip(group, output.numpy(), strict=True):
                probs[index, order] = row
            return
        torch.cuda.empty_cache()
        mid = len(group) // 2
        predict(group[:mid])
        predict(group[mid:])

    completed = 0
    for size, bucket in sorted(buckets.items(), reverse=True):
        batch = min(8, max(1, 4096 // size))
        for start in range(0, len(bucket), batch):
            predict(bucket[start:start + batch])
        previous = completed
        completed += len(bucket)
        if previous // 2000 < completed // 2000:
            print(f"Shard {args.shard}: {completed}/{2*len(rows)} predictions", flush=True)
    final = average_answer_orders(probs[:, 0], probs[:, 1])
    if not np.isfinite(final).all() or np.any(final < 0) or not np.allclose(final.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid prediction probabilities")
    result = pd.DataFrame(final, columns=LABEL_COLUMNS)
    result.insert(0, "id", rows["id"].to_numpy())
    result.to_csv(args.output, index=False)
    print(f"Shard {args.shard}: wrote {len(rows)} rows", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("test", "qwen", "gemma", "adapter", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--shard", required=True, choices=(0, 1), type=int)
    score_shard(parser.parse_args())
