"""Run the notebook's data audit or its explicitly enabled GPU short run."""

from __future__ import annotations

import hashlib
import json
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
    payload = json.load(sys.stdin)
    gpu = payload["run_gpu"]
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
    print(json.dumps({
        "f0_training_rows": len(training), "f0_validation_rows": len(validation),
        "probability_columns": LABEL_COLUMNS, "source_sha256": payload["provenance"]["source_sha256"],
    }), flush=True)
    if not gpu:
        return

    import torch
    from transformers import AutoTokenizer

    from arena.gemma4_qlora import run_smoke
    from arena.llm_f0 import PreferenceEncoder

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU before enabling the short run")
    settings = payload["settings"]
    if payload["provenance"]["platform"] == "kaggle" and "T4" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select the GPU T4 x2 accelerator for the Kaggle short run")
    gemma = _load_tokenizer(AutoTokenizer, settings, "gemma_snapshot", "model_id", "revision")
    qwen = _load_tokenizer(AutoTokenizer, settings, "qwen_snapshot", "comparison_model_id", "comparison_revision")
    gemma.padding_side = settings["padding_side"]
    encoder = PreferenceEncoder(gemma, qwen, max_tokens=settings["max_tokens"])
    receipt = run_smoke(
        training, validation, encoder, settings, Path(payload["output"]), provenance=payload["provenance"],
    )
    print(json.dumps(receipt, indent=2), flush=True)


def _load_tokenizer(factory, settings, snapshot, model_id, revision):
    if settings[snapshot]:
        return factory.from_pretrained(settings[snapshot], local_files_only=True)
    return factory.from_pretrained(settings[model_id], revision=settings[revision])


if __name__ == "__main__":
    main()
