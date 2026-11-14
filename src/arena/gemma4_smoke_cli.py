"""Run the notebook's data audit or its explicitly enabled GPU short run."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from packaging.version import Version


def _check_versions(expected: dict[str, str]) -> None:
    mismatches = []
    for name, required in expected.items():
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = "missing"
        if installed == "missing" or Version(installed).base_version != required:
            mismatches.append(f"{name}=={required} (found {installed})")
    if mismatches:
        raise RuntimeError("Install the pinned notebook dependencies: " + ", ".join(mismatches))


def main() -> None:
    # torchrun workers do not all receive the launcher's stdin.
    if len(sys.argv) == 2:
        payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    else:
        payload = json.load(sys.stdin)
    gpu = payload["run_gpu"]
    world_size = payload.get("gpu_count", 1) if gpu else 1
    if world_size not in (1, 2):
        raise ValueError("Select one or two GPUs for the short run")
    local_rank = 0
    if world_size == 2:
        local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
        if (int(os.environ.get("WORLD_SIZE", "0")) != 2 or local_rank not in (0, 1)
                or int(os.environ.get("RANK", "-1")) != local_rank):
            raise RuntimeError("Two-GPU mode requires two torchrun workers on one node")
    packages = payload["packages"]
    data_packages = ("numpy", "pandas", "scipy", "scikit-learn")
    _check_versions(packages if gpu else {name: packages[name] for name in data_packages})

    from arena.data import LABEL_COLUMNS
    from arena.llm_f0 import F0_CSV_SHA256, load_f0

    train_csv = Path(payload["train_csv"])
    digest = hashlib.sha256()
    with train_csv.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != F0_CSV_SHA256:
        raise ValueError("Training CSV does not match the locked 55k dataset")
    training, validation = load_f0(train_csv, Path(payload["split_config"]))
    if local_rank == 0:
        print(json.dumps({
            "f0_training_rows": len(training), "f0_validation_rows": len(validation),
            "probability_columns": LABEL_COLUMNS, "source_sha256": payload["provenance"]["source_sha256"],
        }), flush=True)
    if not gpu:
        return

    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer

    from arena.gemma4_qlora import run_smoke
    from arena.llm_f0 import PreferenceEncoder

    if torch.cuda.device_count() < world_size:
        raise RuntimeError(f"Select {world_size} visible CUDA GPU(s) before enabling the short run")
    if world_size == 2 and not dist.is_nccl_available():
        raise RuntimeError("Two-GPU mode requires an NCCL-enabled PyTorch build")
    settings = payload["settings"]
    if payload["provenance"]["platform"] == "kaggle" and "T4" not in torch.cuda.get_device_name(local_rank):
        raise RuntimeError("Select the GPU T4 x2 accelerator for the Kaggle short run")
    gemma = _load_tokenizer(AutoTokenizer, settings, "gemma_snapshot", "model_id", "revision")
    qwen = _load_tokenizer(AutoTokenizer, settings, "qwen_snapshot", "comparison_model_id", "comparison_revision")
    gemma.padding_side = settings["padding_side"]
    encoder = PreferenceEncoder(gemma, qwen, max_tokens=settings["max_tokens"])
    try:
        receipt = run_smoke(
            training, validation, encoder, settings, Path(payload["output"]), provenance=payload["provenance"],
            local_rank=local_rank, world_size=world_size,
        )
        if receipt is not None:
            print(json.dumps(receipt, indent=2), flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _load_tokenizer(factory, settings, snapshot, model_id, revision):
    if settings[snapshot]:
        return factory.from_pretrained(settings[snapshot], local_files_only=True)
    return factory.from_pretrained(settings[model_id], revision=settings[revision])


if __name__ == "__main__":
    main()
