"""Gemma 4 E4B text classifier and a bounded, explicitly launched GPU smoke run."""

from __future__ import annotations

import gc
import hashlib
import json
import math
from collections import Counter
from contextlib import nullcontext
from datetime import timedelta
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import bitsandbytes as bnb
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors import safe_open
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoConfig, BitsAndBytesConfig, Gemma4TextModel

from arena.data import ID_COLUMN, LABEL_COLUMNS, PROMPT_COLUMNS
from arena.llm_f0 import F0_COUNTS, PreferenceEncoder, score_f0_rows


class TextPreferenceClassifier(nn.Module):
    """Pool the last unmasked text token and predict A/B/tie with an FP32 head."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.config = backbone.config
        self.name_or_path = backbone.name_or_path
        self.is_loaded_in_4bit = getattr(backbone, "is_loaded_in_4bit", False)
        self.score = nn.Linear(self.config.hidden_size, len(LABEL_COLUMNS), dtype=torch.float32)
        self.score.to(backbone.embed_tokens.weight.device)

    def forward(self, input_ids, attention_mask):
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
        ).last_hidden_state
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        last = positions.masked_fill(attention_mask == 0, -1).amax(dim=1)
        pooled = hidden[torch.arange(input_ids.shape[0], device=input_ids.device), last]
        with torch.autocast(device_type=pooled.device.type, enabled=False):
            return self.score(pooled.float())


GemmaPreferenceClassifier = TextPreferenceClassifier


def _load_base(settings: dict, device: torch.device, dtype: torch.dtype, *, gradient_checkpointing: bool):
    model_id, revision = settings["model_id"], settings["revision"]
    snapshot = settings.get("gemma_snapshot")
    model_source = snapshot or model_id
    load_options = {"local_files_only": True} if snapshot else {"revision": revision}
    text_config = AutoConfig.from_pretrained(model_source, **load_options).get_text_config()
    text_config.use_cache = False
    text_config.num_labels = len(LABEL_COLUMNS)
    text_config.id2label = dict(enumerate(LABEL_COLUMNS))
    text_config.label2id = {label: index for index, label in text_config.id2label.items()}
    # The published E4B-IT safetensors file nests the text weights under this prefix.
    # Load just those weights and fail if any expected text weight was not restored.
    backbone, loading = Gemma4TextModel.from_pretrained(
        model_source,
        config=text_config,
        key_mapping={r"^model\.language_model\.": ""},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
        dtype=dtype,
        device_map={"": device.index},
        attn_implementation=settings["attention"],
        use_safetensors=True,
        output_loading_info=True,
        **load_options,
    )
    for field in ("missing_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if loading.get(field):
            raise RuntimeError(f"Incomplete Gemma text checkpoint ({field}): {loading[field]}")
    if any(key.startswith(("model.language_model.", "language_model.")) for key in loading["unexpected_keys"]):
        raise RuntimeError("Gemma text checkpoint has unused text weights")
    backbone.requires_grad_(False)
    # Keep frozen Gemma per-layer embeddings in the configured 16-bit dtype.
    # Non-reentrant checkpointing supports frozen embedding inputs.
    if gradient_checkpointing:
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone.name_or_path = model_id
    return GemmaPreferenceClassifier(backbone)


def _attach_lora(classifier, settings: dict):
    target_set = set(settings["target_modules"])
    targets = [
        name for name, module in classifier.named_modules()
        if isinstance(module, bnb.nn.Linear4bit)
        and name.startswith("backbone.layers.")
        and name.rsplit(".", 1)[-1] in target_set
    ]
    counts = Counter(name.rsplit(".", 1)[-1] for name in targets)
    if set(counts) != target_set:
        raise RuntimeError(f"Unexpected quantized Gemma LoRA targets: {dict(counts)}")
    config = LoraConfig(
        # Generic PEFT wrapper preserves the custom three-class forward signature.
        r=settings["rank"], lora_alpha=settings["alpha"], lora_dropout=settings["dropout"],
        target_modules=targets, modules_to_save=[settings["head"]], bias="none",
        base_model_name_or_path=settings["model_id"], revision=settings["revision"],
    )
    return get_peft_model(classifier, config), dict(sorted(counts.items()))


def _collate(rows, pad_id: int, device: torch.device):
    if not rows or any(not row.input_ids for row in rows):
        raise ValueError("Every row requires at least one input token")
    width = max(len(row.input_ids) for row in rows)
    ids = [row.input_ids + [pad_id] * (width - len(row.input_ids)) for row in rows]
    mask = [[1] * len(row.input_ids) + [0] * (width - len(row.input_ids)) for row in rows]
    return (
        torch.tensor(ids, device=device), torch.tensor(mask, device=device),
        torch.tensor([row.label for row in rows], device=device),
    )


def _encode_rows(frame, encoder, swap_flags):
    return [
        encoder.encode(prompt, a, b, label, swap=bool(swap))
        for (prompt, a, b, label), swap in zip(
            frame.loc[:, [*PROMPT_COLUMNS, "label"]].itertuples(index=False, name=None), swap_flags, strict=True,
        )
    ]


def _parameter_groups(model):
    groups = {"head": [], "lora": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".score.modules_to_save." in name:
            groups["head"].append(parameter)
        elif ".lora_" in name:
            groups["lora"].append(parameter)
        else:
            raise RuntimeError(f"Unexpected trainable parameter: {name}")
    if not all(groups.values()):
        raise RuntimeError("Both the active classification head and LoRA must be trainable")
    return groups


def _max_gradient(parameters):
    gradients = [p.grad.detach().abs().amax() for p in parameters if p.grad is not None]
    magnitude = torch.stack(gradients).amax().item() if gradients else 0.0
    if not math.isfinite(magnitude) or magnitude <= 0:
        raise RuntimeError("Expected finite, nonzero gradients for both the head and LoRA")
    return magnitude


@torch.inference_mode()
def _predict(model, rows, pad_id, device, batch_size):
    model.eval()
    probabilities = []
    for start in range(0, len(rows), batch_size):
        ids, mask, _ = _collate(rows[start:start + batch_size], pad_id, device)
        probabilities.append(model(input_ids=ids, attention_mask=mask).float().softmax(dim=-1).cpu())
    return torch.cat(probabilities)


def _assert_close(before, after, tolerance, name):
    delta = (before - after).abs().amax().item()
    if not math.isfinite(delta) or delta > tolerance:
        raise RuntimeError(f"{name} probability error {delta} exceeded tolerance {tolerance}")
    return delta


def _train_updates(model, rows, pad_id, device, dtype, settings, world_size):
    groups = _parameter_groups(model)
    optimizer = torch.optim.AdamW(
        [p for group in groups.values() for p in group],
        lr=settings["learning_rate"], weight_decay=settings["weight_decay"],
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=dtype == torch.float16)
    updates, global_batch, microbatch = (settings[key] for key in (
        "smoke_updates", "effective_batch_size", "microbatch_size",
    ))
    local_batch = global_batch // world_size
    warmup = max(1, math.ceil(updates * settings["warmup_fraction"]))
    model.train()
    losses = []
    gradients, changes = {}, {}
    for step in range(updates):
        optimizer.zero_grad(set_to_none=True)
        lr_scale = (
            (step + 1) / warmup if step < warmup else (updates - step) / (updates - warmup + 1)
        )
        for group in optimizer.param_groups:
            group["lr"] = settings["learning_rate"] * lr_scale
        batch_start = step * local_batch
        batch_end = batch_start + local_batch
        for start in range(batch_start, batch_end, microbatch):
            ids, mask, labels = _collate(rows[start:start + microbatch], pad_id, device)
            sync = model.no_sync() if world_size > 1 and start + microbatch < batch_end else nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=dtype):
                    logits = model(input_ids=ids, attention_mask=mask)
                    loss = nn.functional.cross_entropy(logits.float(), labels)
                if not torch.isfinite(loss).item():
                    raise RuntimeError("Non-finite training loss")
                losses.append(loss.detach().item())
                # DDP averages worker gradients. Each worker averages its own rows.
                scaler.scale(loss * len(labels) / local_batch).backward()
        scaler.unscale_(optimizer)
        gradients = {name: _max_gradient(params) for name, params in groups.items()}
        if step == 0:
            before = {name: [p.detach().clone() for p in params] for name, params in groups.items()}
        scaler.step(optimizer)
        scaler.update()
        if step == 0:
            for name, params in groups.items():
                changes[name] = max(
                    (current.detach() - old).abs().amax().item()
                    for current, old in zip(params, before[name], strict=True)
                )
            if not all(math.isfinite(delta) and delta > 0.0 for delta in changes.values()):
                raise RuntimeError("The first optimizer update did not change both head and LoRA weights")
            del before
    return {
        "optimizer_updates": updates,
        "mean_training_loss": float(np.mean(losses)),
        "last_update_max_abs_gradient": gradients,
        "first_update_max_abs_parameter_change": changes,
        "trainable_parameters": {name: sum(p.numel() for p in params) for name, params in groups.items()},
    }


def _gather_training_stats(stats: dict, device: torch.device, world_size: int) -> list[dict]:
    if world_size == 1:
        return [stats]
    values = torch.tensor(list(stats.values()), device=device, dtype=torch.float64)
    gathered = [torch.empty_like(values) for _ in range(world_size)]
    dist.all_gather(gathered, values)
    return [dict(zip(stats, value.tolist(), strict=True)) for value in gathered]


def run_smoke(
    training, validation, encoder: PreferenceEncoder, settings: dict, output: Path,
    *, provenance: dict, local_rank: int = 0, world_size: int = 1,
    model_loader=_load_base, run_prefix: str = "gemma4_e4b_qlora",
):
    """Train a few updates and write aggregate evidence to a new, ignored directory."""
    if not torch.cuda.is_available():
        raise RuntimeError("This short run requires a CUDA GPU")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[settings["compute_dtype"]]
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Set compute_dtype to fp16 on a GPU without native BF16")
    if (len(training), len(validation)) != F0_COUNTS:
        raise ValueError("Expected the complete locked F0 partitions before sampling")
    batch, microbatch = settings["effective_batch_size"], settings["microbatch_size"]
    updates = settings["smoke_updates"]
    if not 1 <= updates <= 8:
        raise ValueError("The smoke run supports 1–8 optimizer updates")
    train_size = updates * batch
    eval_size = settings["smoke_validation_rows"]
    if world_size == 2 and (batch != 16 or microbatch != 1):
        raise ValueError("Two-GPU smoke uses microbatch 1 and effective batch 16")
    if not 0 < microbatch <= batch or batch % (world_size * microbatch) or not 0 < train_size <= len(training):
        raise ValueError("Invalid smoke training budget or microbatch size")
    if not 2 <= eval_size <= len(validation):
        raise ValueError("The validation sample must contain at least two rows")
    pad_id = encoder.tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("The Gemma tokenizer must provide a padding token")
    seed = settings["seed"]
    torch.manual_seed(seed)
    train_indices = np.random.default_rng(seed).permutation(len(training))[:train_size]
    swaps = np.random.default_rng(seed + 1).random(len(training)) < 0.5
    eval_indices = np.random.default_rng(seed + 2).choice(len(validation), eval_size, replace=False)
    local_indices = train_indices[local_rank::world_size]
    train_rows = _encode_rows(training.iloc[local_indices], encoder, swaps[local_indices])
    if local_rank == 0:
        eval_frame = validation.iloc[eval_indices]
        eval_rows = _encode_rows(eval_frame, encoder, np.zeros(eval_size, dtype=bool))
        shortest = min(eval_rows, key=lambda row: len(row.input_ids))
        longest = max(eval_rows, key=lambda row: len(row.input_ids))
        if len(shortest.input_ids) == len(longest.input_ids):
            raise RuntimeError("The smoke validation sample must contain mixed input lengths")
        output.mkdir(parents=True, exist_ok=False)

    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    classifier = model_loader(settings, device, dtype, gradient_checkpointing=True)
    if classifier.config.pad_token_id != pad_id:
        raise RuntimeError("Gemma model and tokenizer padding IDs disagree")
    model, target_counts = _attach_lora(classifier, settings)
    del classifier
    training_model = model
    if world_size == 2:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
        # Each worker loads the same frozen quantized base. Sync only the FP32
        # trainable tensors rather than broadcasting packed 4-bit parameters.
        with torch.no_grad():
            for parameters in _parameter_groups(model).values():
                for parameter in parameters:
                    dist.broadcast(parameter, src=0)
        training_model = DistributedDataParallel(
            model, device_ids=[local_rank], broadcast_buffers=False, init_sync=False,
        )
        torch.cuda.manual_seed(seed + local_rank)
    torch.cuda.synchronize(device)
    load_peak = torch.cuda.max_memory_allocated(device)
    load_reserved = torch.cuda.max_memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    if world_size == 2:
        dist.barrier()
        torch.cuda.synchronize(device)
    training_started = perf_counter()
    report = _train_updates(training_model, train_rows, pad_id, device, dtype, settings, world_size)
    torch.cuda.synchronize(device)
    worker_stats = _gather_training_stats({
        "elapsed_seconds": perf_counter() - training_started,
        "mean_loss": report["mean_training_loss"],
        "load_peak_allocated_bytes": load_peak,
        "load_peak_reserved_bytes": load_reserved,
        "training_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "training_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "longest_input_tokens": max(len(row.input_ids) for row in train_rows),
        "truncated_rows": sum(row.truncated for row in train_rows),
    }, device, world_size)
    del training_model
    if world_size == 2:
        dist.destroy_process_group()
    if local_rank != 0:
        return None
    torch.cuda.reset_peak_memory_stats(device)

    mixed = [shortest, longest]
    before = _predict(model, mixed, pad_id, device, batch_size=2)
    single = _predict(model, mixed, pad_id, device, batch_size=1)
    padding_delta = _assert_close(before, single, settings["padding_atol"], "Mixed-length padding")
    probabilities = _predict(model, eval_rows, pad_id, device, batch_size=1)
    predictions = pd.DataFrame(probabilities.numpy(), columns=LABEL_COLUMNS)
    predictions.insert(0, ID_COLUMN, eval_frame[ID_COLUMN].to_numpy())
    sample_loss = score_f0_rows(eval_frame, predictions)

    adapter_path = output / "adapter"
    model.save_pretrained(adapter_path, safe_serialization=True, save_embedding_layers=False)
    with safe_open(adapter_path / "adapter_model.safetensors", framework="pt", device="cpu") as saved:
        keys = list(saved.keys())
    if not any(".score." in key for key in keys) or not any(".lora_" in key for key in keys):
        raise RuntimeError("The adapter checkpoint is missing the classification head or LoRA")
    del model
    gc.collect()
    torch.cuda.empty_cache()

    base = model_loader(settings, device, dtype, gradient_checkpointing=False)
    reloaded = PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
    reloaded_probabilities = _predict(reloaded, mixed, pad_id, device, batch_size=2)
    reload_delta = _assert_close(before, reloaded_probabilities, settings["reload_atol"], "Checkpoint reload")
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    training_elapsed = max(item["elapsed_seconds"] for item in worker_stats)
    for rank, item in enumerate(worker_stats):
        item.update(rank=rank, gpu=torch.cuda.get_device_name(rank))
        for key in ("load_peak_allocated_bytes", "load_peak_reserved_bytes", "training_peak_allocated_bytes",
                    "training_peak_reserved_bytes", "longest_input_tokens", "truncated_rows"):
            item[key] = int(item[key])
    report.update({
        "stage": f"{run_prefix}_smoke", **provenance,
        "settings": {key: value for key, value in settings.items() if not key.endswith("_snapshot")},
        "local_snapshots": {"gemma": bool(settings.get("gemma_snapshot")),
                            "qwen": bool(settings.get("qwen_snapshot"))},
        "probability_columns": list(LABEL_COLUMNS),
        "f0_training_rows": len(training), "f0_validation_rows": len(validation),
        "smoke_training_rows": train_size, "smoke_swapped_rows": int(swaps[train_indices].sum()),
        "training_rows_sha256": hashlib.sha256(train_indices.astype("<i8").tobytes()).hexdigest(),
        "smoke_validation_rows": eval_size, "smoke_validation_log_loss": sample_loss,
        "longest_training_input_tokens": max(item["longest_input_tokens"] for item in worker_stats),
        "longest_validation_input_tokens": len(longest.input_ids),
        "truncated_training_rows": sum(item["truncated_rows"] for item in worker_stats),
        "truncated_validation_rows": sum(row.truncated for row in eval_rows),
        "pad_token_id": pad_id, "target_module_counts": target_counts,
        "mixed_batch_max_abs_probability_difference": padding_delta,
        "reload_max_abs_probability_difference": reload_delta,
        "gpu": torch.cuda.get_device_name(device), "visible_gpu_count": torch.cuda.device_count(),
        "training_gpu_count": world_size, "torch_cuda": torch.version.cuda,
        "gradient_accumulation_steps_per_gpu": batch // (world_size * microbatch),
        "mean_training_loss": sum(item["mean_loss"] for item in worker_stats) / world_size,
        "training_peak_allocated_bytes": max(item["training_peak_allocated_bytes"] for item in worker_stats),
        "training_elapsed_seconds": training_elapsed, "training_rows_per_second": train_size / training_elapsed,
        "training_workers": worker_stats,
        "peak_allocated_bytes": max(torch.cuda.max_memory_allocated(device), *(
            max(item["load_peak_allocated_bytes"], item["training_peak_allocated_bytes"]) for item in worker_stats
        )),
        "peak_reserved_bytes": max(torch.cuda.max_memory_reserved(device), *(
            max(item["load_peak_reserved_bytes"], item["training_peak_reserved_bytes"]) for item in worker_stats
        )),
        "elapsed_seconds": elapsed,
        "packages": {name: version(name) for name in (
            "torch", "transformers", "peft", "bitsandbytes", "accelerate", "scikit-learn",
        )},
    })
    (output / "receipt.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
