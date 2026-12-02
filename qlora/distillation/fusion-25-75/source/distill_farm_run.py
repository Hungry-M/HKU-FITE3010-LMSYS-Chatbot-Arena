"""Prepare the exact Qwen R inputs on the Farm and run the matched student arms."""

import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from huggingface_hub import snapshot_download


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(root, job, official, cache, variant=None):
    start = perf_counter()
    sampled = root / variant if variant is not None else root
    build = json.loads((sampled / "build.json").read_bytes())
    lock = json.loads((root / "supervision-lock.json").read_bytes())
    model = json.loads((root / "qwen-base.json").read_bytes())
    origin = root / "start-adapter"
    training = job / "train.csv"
    target = sampled / "supervision.csv"
    external = root / "eval.csv"
    for name, value in json.loads((root / "adapter-sha.json").read_bytes()).items():
        if digest(origin / name) != value:
            raise RuntimeError(f"Starting adapter digest mismatch for {name}")
    for path, value in ((official, lock["sources"]["official_train_sha256"]),
                        (target, build.get("farm_supervision_sha256", build["train_target_sha256"])),
                        (external, build["eval_input_sha256"])):
        if digest(path) != value:
            raise RuntimeError(f"Input digest mismatch for {path.name}")
    csv.field_size_limit(100_000_000)
    with external.open(encoding="utf-8", newline="") as stream:
        ids = [row["id"] for row in csv.DictReader(stream)]
    if hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest() != build["panel_sha256"]:
        raise RuntimeError("Unexpected external evaluation ID order")
    with target.open(encoding="utf-8", newline="") as stream:
        labels = {item["id"]: item for item in csv.DictReader(stream)}
    with official.open(encoding="utf-8-sig", newline="") as stream:
        rows = {item["id"]: item for item in csv.DictReader(stream) if item["id"] in labels}
    if len(rows) != build["train_rows"] or set(rows) != set(labels):
        raise RuntimeError("Missing official supervision rows")
    cols = ("id", "prompt", "response_a", "response_b", "label", "target_a", "target_b", "target_tie")
    audit = io.StringIO(newline="")
    audit_writer = csv.DictWriter(audit, fieldnames=("id", "label", "target_a", "target_b", "target_tie"), lineterminator="\n")
    audit_writer.writeheader()
    with training.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        for key, item in labels.items():
            row = rows[key]
            y = [int(row[name]) for name in ("winner_model_a", "winner_model_b", "winner_tie")]
            if sum(y) != 1 or ("label" in item and y.index(1) != int(item["label"])):
                raise RuntimeError("Archived training label differs from official data")
            item["label"] = str(y.index(1))
            writer.writerow({name: item[name] if name in item else row[name] for name in cols})
            audit_writer.writerow(item)
    if hashlib.sha256(audit.getvalue().encode()).hexdigest() != build["train_target_sha256"]:
        raise RuntimeError("Reconstructed human labels and frozen supervision digest differ")

    base = cache / model["revision"]
    qwen_files = {entry["name"]: entry for entry in model["files"]}
    incomplete = [name for name, entry in qwen_files.items()
                  if not (base / name).is_file() or (base / name).stat().st_size != entry["bytes"]]
    if incomplete:
        print(f"Staging pinned Qwen R model revision {model['revision']}", flush=True)
        snapshot_download(model["repo"], revision=model["revision"], allow_patterns=incomplete,
                          local_dir=base, max_workers=2, token=False)
    for name, entry in qwen_files.items():
        if (base / name).stat().st_size != entry["bytes"] or digest(base / name) != entry["sha256"]:
            raise RuntimeError(f"Qwen base digest mismatch for {name}")
    gemma_rev = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
    warm = Path.home() / "fite3010/gemma4-smoke-3090-20261116/cache/hf/hub"
    gemma = warm / "models--google--gemma-4-E4B-it" / "snapshots" / gemma_rev
    if not (gemma / "tokenizer.json").is_file():
        gemma = Path(snapshot_download("google/gemma-4-E4B-it", revision=gemma_rev, cache_dir=cache / "hf",
                                       allow_patterns=["*.json", "*.jinja"], max_workers=2))
    print(f"Model and inputs verified in {perf_counter() - start:.1f}s", flush=True)

    launcher = (sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2")
    env = {**os.environ, "PYTHONPATH": str(root / "src"), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": "4"}
    results = job / "results"
    results.mkdir()
    files, arms = {}, {}
    for arm, weight in build["arm_weights"].items():
        stage = results / arm
        stage.mkdir()
        print(json.dumps({"starting_arm": arm, "soft_weight": weight}), flush=True)
        flags = ["--single-only"] if build.get("single_only") else []
        subprocess.run([*launcher, root / "src/qwen_distill_worker.py", "--train", training, "--test", external,
                        "--qwen", base, "--gemma", gemma, "--adapter", origin, "--work", stage,
                        "--eval-rows", str(len(ids)), "--arm", arm, "--soft-weight", str(weight),
                        "--gpu-name", "RTX 3090", "--train-rows", str(build["train_rows"]),
                        "--epochs", str(build.get("epochs", 1)), *flags], env=env, check=True)
        arms[arm] = [json.loads((stage / f"rank{rank}.json").read_bytes()) for rank in range(2)]
        exports = ["adapter/adapter_config.json", "adapter/adapter_model.safetensors",
                   "primary-rank0.csv", "primary-rank1.csv"]
        if not flags:
            exports.extend(("complement-rank0.csv", "complement-rank1.csv"))
        for name in exports:
            files[f"{arm}/{name}"] = digest(stage / name)
        write(results / "completed-arms.json", {"files": files, "arms": arms})
    write(results / "receipt.json", {**build, "files": files, "arms": arms, "backend": "hku-farm-dual-3090",
                                     "wall_seconds": perf_counter() - start})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), variant=sys.argv[5] if len(sys.argv) == 6 else None)
