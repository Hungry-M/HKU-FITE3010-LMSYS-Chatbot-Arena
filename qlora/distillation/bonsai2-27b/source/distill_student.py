"""Evaluate Qwen R or continue its adapter on one frozen Bonsai pilot arm."""

import argparse
from contextlib import nullcontext
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from peft import PeftModel
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer

from arena.gemma4_f0_plan import learning_rate
from arena.gemma4_qlora import _collate, _parameter_groups, _predict
from arena.llm_f0 import PreferenceEncoder
from arena.qwen_f0_cli import QWEN_SETTINGS
from arena.qwen_f0_model import load_qwen_base
from qwen_batch_schedule import groups


TEXT = ["prompt", "response_a", "response_b"]
TARGETS = ["target_a", "target_b", "target_tie"]
CLASSES = ("winner_model_a", "winner_model_b", "winner_tie")


def checked(path, expected):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Input hash mismatch: {path.name}")
    return path


def checked_adapter(path, plan, hashes):
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        checked(path / name, hashes[name])
    metadata = json.loads((path / "adapter_config.json").read_bytes())
    actual = (metadata["base_model_name_or_path"], metadata["revision"], metadata["r"],
              metadata["lora_alpha"], metadata["lora_dropout"])
    expected = (plan["model"], plan["revision"], plan["lora_r"], plan["lora_alpha"], plan["lora_dropout"])
    if actual != expected or metadata["modules_to_save"] != ["score"]:
        raise ValueError("Starting Qwen R architecture or classification head differs from the lock")


def train_batch(model, optimizer, scaler, batch, device, pad, world):
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for idx, (row, target) in enumerate(batch):
            context = model.no_sync() if world == 2 and idx + 1 < len(batch) else nullcontext()
            with context:
                with torch.autocast("cuda", dtype=torch.float16):
                    ids, mask, _ = _collate([row], pad, device)
                    probs = torch.tensor(target, dtype=torch.float32, device=device).unsqueeze(0)
                    logits = model(input_ids=ids, attention_mask=mask).float()
                    loss = F.cross_entropy(logits, probs)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite student loss")
                total += loss.detach()
                scaler.scale(loss / len(batch)).backward()
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            return float(total)
    raise RuntimeError("FP16 gradient overflow persisted for eight attempts")


@torch.inference_mode()
def evaluate(model, validation, tokenizer, gemma, device, output, acceptance):
    budget = acceptance["tokens"]
    schedule = acceptance["schedule"]
    encoder = PreferenceEncoder(tokenizer, gemma, budget)
    start = perf_counter()
    rows = list(validation.itertuples(index=False))
    ordered = [(index, swap, encoder.encode(row.prompt, row.response_a, row.response_b, 0, swap=bool(swap)))
               for index, row in enumerate(rows) for swap in (0, 1)]
    ordered.sort(key=lambda item: (-len(item[2].input_ids), item[0], item[1]))
    primary = [sha256(row.id.encode()).digest()[0] & 1 for row in rows]
    predictions = np.full((len(rows), 2, len(CLASSES)), np.nan, dtype=np.float32)
    encode_seconds = perf_counter() - start
    batches = oom_retries = 0

    def predict(group):
        nonlocal batches, oom_retries
        packed = [item[2] for item in group]
        try:
            result = _predict(model, packed, tokenizer.pad_token_id, device, batch_size=len(group)).numpy()
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise
        else:
            batches += 1
            for (index, swap, _), p in zip(group, result, strict=True):
                predictions[index, swap] = p[[1, 0, 2]] if swap else p
            return
        oom_retries += 1
        torch.cuda.empty_cache()
        mid = len(group) // 2
        predict(group[:mid])
        predict(group[mid:])

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    for group in groups(ordered, schedule):
        predict(group)
    torch.cuda.synchronize(device)
    forward_seconds = perf_counter() - start
    if not np.isfinite(predictions).all() or not np.allclose(predictions.sum(axis=2), 1., atol=1e-6, rtol=0):
        raise ValueError("Incomplete or invalid student evaluation probabilities")
    votes = [[row.id, *prob[order], *prob.mean(axis=0, dtype=np.float64)]
             for row, prob, order in zip(rows, predictions, primary, strict=True)]
    columns = ["id", *(f"primary_{label}" for label in CLASSES), *CLASSES]
    pd.DataFrame(votes, columns=columns).to_csv(output, index=False)
    return {"rows": len(rows), "schedule": schedule, "batches": batches, "oom_retries": oom_retries,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "encode_seconds": encode_seconds, "forward_seconds": forward_seconds}


def read_training(args, lock, validation):
    targets = json.loads((args.inputs / "targets-receipt.json").read_bytes())
    if (targets["teacher"], targets["sample_files"], targets["arms"]) != (
        lock["teacher"], lock["files"], lock["student"]["arms"]
    ):
        raise ValueError("Teacher target provenance differs")
    filename = f"{args.arm}-training.csv"
    raw = checked(args.inputs / filename, targets["outputs"][filename])
    rows = pd.read_csv(raw, dtype={"id": str}, float_precision="round_trip")
    if len(rows) != lock["train_rows"] or not rows.id.is_unique or set(rows.id) & set(validation.id):
        raise ValueError("Student training split coverage differs from the lock")
    y = rows.loc[:, TARGETS].to_numpy(dtype=np.float32)
    if not np.isfinite(y).all() or (y < 0.).any() or not np.allclose(y.sum(axis=1), 1., atol=1e-6, rtol=0):
        raise ValueError("Invalid target distributions")
    return rows, y


def train_arm(student, rows, y, plan, tokenizer, gemma, device, rank, world, arm):
    groups = _parameter_groups(student)
    params = [item for group in groups.values() for item in group]
    if world == 2:
        # The frozen NF4 base already loads identically on both cards.
        with torch.no_grad():
            for parameter in params:
                dist.broadcast(parameter, src=0)
        model = DistributedDataParallel(student, device_ids=[rank], broadcast_buffers=False, init_sync=False)
    else:
        model = student
    optimizer = torch.optim.AdamW(params, lr=plan["lr"], weight_decay=plan["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1.)
    torch.cuda.manual_seed(plan["seed"] + rank)
    rng = np.random.default_rng(plan["seed"])
    order = rng.permutation(len(rows))
    swapped = rng.integers(0, 2, len(rows), dtype=np.int8)
    encoder = PreferenceEncoder(tokenizer, gemma, plan["arms"][arm].get("training_tokens", plan["training_tokens"]))
    examples = list(rows[TEXT].itertuples(index=False, name=None))
    bsz = plan["effective_batch"]
    steps = plan["steps_per_arm"]
    if steps * bsz != len(rows):
        raise ValueError("The pilot requires a complete matching epoch")
    model.train()
    start_train = perf_counter()
    for step in range(steps):
        indexes = order[step * bsz:(step + 1) * bsz][rank::world]
        inputs = [(encoder.encode(*examples[idx], int(rows.label.iloc[idx]), swap=bool(swapped[idx])),
                   y[idx, [1, 0, 2]] if swapped[idx] else y[idx]) for idx in indexes]
        optimizer.param_groups[0]["lr"] = learning_rate(step, steps, plan["lr"], plan["warmup_fraction"])
        loss = train_batch(model, optimizer, scaler, inputs, device, tokenizer.pad_token_id, world)
        if rank == 0 and (step == 0 or (step + 1) % 32 == 0):
            print(json.dumps({"arm": arm, "step": step + 1, "loss": loss / len(inputs)}), flush=True)
    torch.cuda.synchronize(device)
    return perf_counter() - start_train


def main(args):
    lock = json.loads((args.inputs / "pilot-lock.json").read_bytes())
    plan = lock["student"]
    archived = plan.get("evaluation_adapters", {})
    if args.arm not in ("baseline", *plan["arms"], *archived):
        raise ValueError("Unknown student arm in the frozen plan")
    adapter_hashes = archived[args.arm]["files"] if args.arm in archived else plan["initial_adapter"]
    checked_adapter(args.adapter, plan, adapter_hashes)
    rows_file = "teacher-input.csv" if args.score_training else "validation.csv"
    expected_rows = lock["train_rows"] if args.score_training else lock["validation_rows"]
    if args.score_training and args.arm != plan.get("training_anchor"):
        raise ValueError("Only the frozen anchor may score the training set")
    validation_path = checked(args.inputs / rows_file, lock["files"][rows_file])
    validation = pd.read_csv(validation_path, dtype={"id": str}, usecols=["id", *TEXT])
    if len(validation) != expected_rows or not validation.id.is_unique:
        raise ValueError("Student scoring split coverage differs from the lock")
    training = read_training(args, lock, validation) if args.arm in plan["arms"] and not args.score_training else None
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world not in (1, 2) or not 0 <= rank < world:
        raise ValueError("Run one worker per GPU on one node")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world == 2:
        dist.init_process_group("nccl")
    try:
        start = perf_counter()
        if (plan["model"], plan["revision"]) != (QWEN_SETTINGS["model_id"], QWEN_SETTINGS["revision"]):
            raise ValueError("Student base differs from the published Qwen R loader")
        settings = {**QWEN_SETTINGS, "qwen_snapshot": str(args.snapshot.resolve())}
        tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
        gemma = AutoTokenizer.from_pretrained(args.gemma_tokenizer, local_files_only=True)
        if tokenizer.pad_token_id is None:
            raise ValueError("Missing student pad token")
        torch.manual_seed(plan["seed"])
        classifier = load_qwen_base(settings, device, torch.float16, gradient_checkpointing=training is not None)
        student = PeftModel.from_pretrained(classifier, args.adapter, is_trainable=training is not None)
        args.output.mkdir(parents=True, exist_ok=True)
        timing = 0.
        if training is not None:
            timing = train_arm(student, *training, plan, tokenizer, gemma, device, rank, world, args.arm)
            if rank == 0:
                student.save_pretrained(args.output / "adapter", safe_serialization=True, save_embedding_layers=False)
        student.eval()
        acceptance = plan["acceptance"]
        evaluation = evaluate(student, validation.iloc[rank::world], tokenizer, gemma, device,
                              args.output / f"predictions-{acceptance['tokens']}-{rank}.csv", acceptance)
        result = {"arm": args.arm, "rank": rank, "world_size": world, "student": plan, "teacher": lock["teacher"],
                  "training_rows": len(training[0]) if training is not None else 0, "scored_input": rows_file,
                  "updates": plan["steps_per_arm"] if training is not None else 0, "training_seconds": timing,
                  "evaluation": evaluation,
                  "end_to_end_seconds": perf_counter() - start}
        (args.output / f"rank-{rank}-receipt.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        if world == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "snapshot", "adapter", "gemma-tokenizer", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--score-training", action="store_true")
    main(parser.parse_args())
