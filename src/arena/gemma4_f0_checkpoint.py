"""Save training state at complete optimizer updates."""

from __future__ import annotations

from pathlib import Path

import torch

from arena.gemma4_f0_plan import atomic_write

FORMAT = 1


def read_checkpoint(path: Path, manifest: dict) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT or state["manifest"] != manifest:
        raise ValueError("Checkpoint does not match the data, source, runtime, settings, or GPU count")
    step = state["progress"]["updates"]
    plan = manifest["plan"]
    fold = plan.get("fold", 0)
    expected_rows = min(step * manifest["settings"]["effective_batch_size"], plan[f"f{fold}_training_rows"])
    if (not 0 < step <= plan["optimizer_updates_planned"]
            or state["progress"]["rows"] != expected_rows
            or len(state["rng_by_rank"]) != plan["training_gpu_count"]):
        raise ValueError(f"Checkpoint progress or per-rank RNG state does not match the F{fold} plan")
    return state


def write_checkpoint(path: Path, *, manifest, progress, trainable, optimizer, scaler, rng_by_rank):
    state = {
        "format": FORMAT,
        "manifest": manifest,
        "progress": progress,
        "weights": {name: parameter.detach().cpu() for name, parameter in trainable.items()},
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "rng_by_rank": rng_by_rank,
    }
    atomic_write(path, lambda handle: torch.save(state, handle))


def restore_checkpoint(state, *, trainable, optimizer, scaler):
    weights = state["weights"]
    if weights.keys() != trainable.keys():
        raise ValueError("Checkpoint has a different set of trainable parameters")
    with torch.no_grad():
        for name, parameter in trainable.items():
            source = weights[name]
            if parameter.shape != source.shape or parameter.dtype != source.dtype:
                raise ValueError(f"Checkpoint shape or dtype does not match {name}")
            parameter.copy_(source)
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
