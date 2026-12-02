"""Run the locked full F0 epoch with the Gemma QLoRA classifier."""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import nullcontext
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoTokenizer

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.gemma4_f0_checkpoint import read_checkpoint, restore_checkpoint, write_checkpoint
from arena.gemma4_f0_plan import average_answer_orders, ddp_batch, learning_rate, run_lock, score_validation_shards
from arena.gemma4_qlora import _attach_lora, _collate, _encode_rows, _load_base, _parameter_groups, _predict
from arena.gemma4_smoke_cli import _load_tokenizer
from arena.llm_f0 import PreferenceEncoder


def _train_batch(
    model, optimizer, scaler, parameters, rows, global_count, pad_id, device, dtype, world_size, *,
    contributes=True,
):
    """DDP averages gradients. Weight by the global row count, including the uneven tail."""
    weight = world_size / global_count if contributes else 0.0
    for _ in range(8):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for index, row in enumerate(rows):
            ids, mask, labels = _collate([row], pad_id, device)
            sync = model.no_sync() if world_size > 1 and index + 1 < len(rows) else nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=dtype):
                    logits = model(input_ids=ids, attention_mask=mask)
                    loss = nn.functional.cross_entropy(logits.float(), labels)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite training loss")
                if contributes:
                    loss_sum += loss.detach()
                scaler.scale(loss * weight).backward()
        if not scaler.is_enabled():
            torch.nn.utils.get_total_norm(
                [parameter.grad for parameter in parameters if parameter.grad is not None],
                error_if_nonfinite=True,
            )
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            return loss_sum
    raise RuntimeError("FP16 gradients still overflowed after eight attempts at the same update")


def _save_checkpoint(path, manifest, progress, trainable, optimizer, scaler, device, rank, world_size):
    # The row permutation and swap flags use their own fixed-seed NumPy generators.
    # CPU and local CUDA RNGs cover PyTorch operations such as adapter dropout.
    state = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)}
    rngs = [state]
    if world_size > 1:
        rngs = [None] * world_size
        dist.all_gather_object(rngs, state)
    if rank == 0:
        write_checkpoint(
            path, manifest=manifest, progress=progress, trainable=trainable,
            optimizer=optimizer, scaler=scaler, rng_by_rank=rngs,
        )
        print(f"Checkpoint saved at update {progress['updates']}", flush=True)
    if world_size > 1:
        dist.barrier()


def _validate(model, validation, encoder, pad_id, device, rank, world_size, *, swap_average=False):
    """Score original-order or swap-averaged predictions on the locked validation IDs."""
    shard = validation.iloc[rank::world_size]
    chunks = []
    for start in range(0, len(shard), 128):
        frame = shard.iloc[start:start + 128]
        rows = _encode_rows(frame, encoder, np.zeros(len(frame), dtype=bool))
        ab = _predict(model, rows, pad_id, device, batch_size=1)
        if swap_average:
            rows = _encode_rows(frame, encoder, np.ones(len(frame), dtype=bool))
            ba = _predict(model, rows, pad_id, device, batch_size=1)
            ab = torch.from_numpy(average_answer_orders(ab.numpy(), ba.numpy()))
            if (start + len(frame)) % 1024 == 0 or start + len(frame) == len(shard):
                print(f"Swap validation rank {rank}: {start + len(frame)}/{len(shard)} rows", flush=True)
        chunks.append(ab)
    local = torch.cat(chunks)
    workers = [local]
    if world_size > 1:
        width = (len(validation) + world_size - 1) // world_size
        padded = local.new_zeros((width, len(LABEL_COLUMNS)), device=device)
        padded[:len(local)] = local
        workers = [torch.empty_like(padded) for _ in range(world_size)]
        dist.all_gather(workers, padded)
    if rank != 0:
        return None, None
    shards = [
        batch[:len(validation.iloc[worker::world_size])].cpu().numpy()
        for worker, batch in enumerate(workers)
    ]
    return score_validation_shards(validation, shards), shards


def _write_result(output, model, receipt, predictions=None):
    # Make the final adapter and receipt visible as a pair. A failed export leaves
    # the last optimizer checkpoint available so resume can rerun validation.
    with tempfile.TemporaryDirectory(dir=output, prefix=".result-") as stage:
        ready = Path(stage) / "result"
        ready.mkdir()
        model.save_pretrained(ready / "adapter", safe_serialization=True, save_embedding_layers=False)
        if predictions is not None:
            predictions.to_csv(ready / "validation.csv", index=False)
        (ready / "receipt.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        os.replace(ready, output / "result")


def _run(
    training, validation, epoch, settings, plan, output, *,
    rank, world_size, resume, checkpoint_every, max_updates_this_run, swap_average=False,
    model_loader=_load_base, encoder=None, run_prefix="gemma4_e4b_qlora",
    export_validation_predictions=False,
):
    device = torch.device("cuda", rank)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[settings["compute_dtype"]]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Select FP16 on a GPU without native BF16")
    packages = {name: version(name) for name in (
        "torch", "transformers", "peft", "bitsandbytes", "accelerate", "numpy", "pandas",
        "scipy", "scikit-learn", "safetensors", "tokenizers",
    )}
    manifest = {"settings": settings, "plan": plan, "packages": packages, "cuda": torch.version.cuda}
    checkpoint = output / "latest.pt"
    result = output / "result" / "receipt.json"
    if checkpoint.exists() != resume:
        raise ValueError("Use --resume with an existing latest.pt, or choose a fresh output directory")
    state = read_checkpoint(checkpoint, manifest) if resume else None
    if result.exists():
        if state is None or state["progress"]["updates"] != epoch.updates:
            raise RuntimeError("Final result has no matching complete training checkpoint")
        if rank == 0:
            print(result.read_text(encoding="utf-8"), flush=True)
        return

    if encoder is None:
        tokenizer = _load_tokenizer(AutoTokenizer, settings, "gemma_snapshot", "model_id", "revision")
        comparison = _load_tokenizer(AutoTokenizer, settings, "qwen_snapshot", "comparison_model_id", "comparison_revision")
        tokenizer.padding_side = settings["padding_side"]
        encoder = PreferenceEncoder(tokenizer, comparison, max_tokens=settings["max_tokens"])
    pad_id = encoder.tokenizer.pad_token_id
    if pad_id is None:
        raise RuntimeError("The Gemma tokenizer must provide a padding token")

    torch.manual_seed(settings["seed"])
    classifier = model_loader(settings, device, dtype, gradient_checkpointing=True)
    if classifier.config.pad_token_id != pad_id:
        raise RuntimeError("Gemma model and tokenizer padding IDs disagree")
    model, target_counts = _attach_lora(classifier, settings)
    del classifier
    groups = _parameter_groups(model)
    parameters = [parameter for group in groups.values() for parameter in group]
    trainable = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    optimizer = torch.optim.AdamW(
        parameters, lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=dtype == torch.float16)
    training_model = model
    if world_size > 1:
        with torch.no_grad():
            # The frozen NF4 backbone is loaded identically on both devices.
            for parameter in parameters:
                dist.broadcast(parameter, src=0)
        training_model = DistributedDataParallel(
            model, device_ids=[rank], broadcast_buffers=False, init_sync=False,
        )
    torch.cuda.manual_seed(settings["seed"] + rank)
    progress = {"updates": 0, "rows": 0, "loss_sum": 0.0, "training_seconds": 0.0}
    if state is not None:
        restore_checkpoint(state, trainable=trainable, optimizer=optimizer, scaler=scaler)
        progress = state["progress"]
        rng = state["rng_by_rank"][rank]
        torch.set_rng_state(rng["cpu"])
        torch.cuda.set_rng_state(rng["cuda"], device=device)
        del state
    start = progress["updates"]
    end = epoch.updates if max_updates_this_run is None else min(epoch.updates, start + max_updates_this_run)
    training_model.train()
    for step in range(start, end):
        started = perf_counter()
        indices, global_count, contributes = ddp_batch(epoch, step, rank, world_size)
        rows = _encode_rows(training.iloc[indices], encoder, epoch.swaps[indices])
        optimizer.param_groups[0]["lr"] = learning_rate(
            step, epoch.updates, settings["learning_rate"], settings["warmup_fraction"],
        )
        loss = _train_batch(
            training_model, optimizer, scaler, parameters, rows, global_count, pad_id, device, dtype, world_size,
            contributes=contributes,
        )
        if world_size > 1:
            dist.all_reduce(loss)
        progress["loss_sum"] += loss.item()
        progress["training_seconds"] += perf_counter() - started
        progress["updates"] = step + 1
        progress["rows"] += global_count
        if (step + 1) % checkpoint_every == 0 or step + 1 == end:
            _save_checkpoint(checkpoint, manifest, progress, trainable, optimizer, scaler, device, rank, world_size)
    if end < epoch.updates:
        return

    del training_model
    validation_started = perf_counter()
    if rank == 0 and swap_average:
        print("Started swap-averaged validation", flush=True)
    log_loss, shards = _validate(model, validation, encoder, pad_id, device, rank, world_size, swap_average=swap_average)
    if rank == 0:
        fold = plan.get("fold", 0)
        receipt = {
            "stage": f"{run_prefix}_full_f{fold}",
            **plan,
            "settings": {key: value for key, value in settings.items() if not key.endswith("_snapshot")},
            "packages": packages,
            "gpu_names": [torch.cuda.get_device_name(worker) for worker in range(world_size)],
            "optimizer_updates": progress["updates"],
            "trained_rows": progress["rows"],
            "mean_training_loss": progress["loss_sum"] / progress["rows"],
            "training_seconds": progress["training_seconds"],
            "validation_seconds": perf_counter() - validation_started,
            f"f{fold}_validation_log_loss": log_loss,
            "target_module_counts": target_counts,
        }
        predictions = None
        if export_validation_predictions:
            values = np.empty((len(validation), len(LABEL_COLUMNS)), dtype=shards[0].dtype)
            for worker, probabilities in enumerate(shards):
                values[worker::world_size] = probabilities
            predictions = pd.DataFrame(values, columns=LABEL_COLUMNS)
            predictions.insert(0, ID_COLUMN, validation[ID_COLUMN].to_numpy())
        _write_result(output, model, receipt, predictions)
        print(json.dumps(receipt, indent=2, allow_nan=False), flush=True)


def run_f0(training, validation, epoch, settings, plan, output, *, rank, world_size, **options):
    if torch.cuda.device_count() < world_size:
        raise RuntimeError(f"Training requires {world_size} visible CUDA GPU(s)")
    if world_size > 1 and not dist.is_nccl_available():
        raise RuntimeError("Two-GPU mode requires an NCCL-enabled PyTorch build")
    torch.cuda.set_device(rank)
    try:
        with run_lock(output) if rank == 0 else nullcontext():
            if world_size > 1:
                device = torch.device("cuda", rank)
                dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=20))
                # Both ranks read the checkpoint after rank 0 owns the run directory.
                dist.barrier()
            _run(training, validation, epoch, settings, plan, output, rank=rank, world_size=world_size, **options)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
