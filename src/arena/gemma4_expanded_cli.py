"""Train the locked Gemma F0 fold with the prepared Arena 140k extension."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from arena.data import ID_COLUMN, LABEL_COLUMNS, PROMPT_COLUMNS, labels_from_one_hot, prompt_groups
from arena.gemma4_ablation_cli import build_plan as baseline_plan
from arena.gemma4_f0_cli import PACKAGES, SETTINGS, _positive_int
from arena.gemma4_f0_plan import F0Epoch
from arena.llm_f0 import PreferenceEncoder, _render, _turns

EXTENSION_SHA256 = "e8194aaa216bedde3d986e4c861c3d6ff522aa88cd3280799f5434071b635b45"
VALIDATION_IDS_SHA256 = "fcaf4595f521ac99be1526076c3a945d973f45d5e00f761442f939723b3ef18b"
COLUMNS = [ID_COLUMN, *PROMPT_COLUMNS, *LABEL_COLUMNS]
EXTENSION_LABEL_COUNTS = [38817, 39704, 29060]
SETTINGS = {**SETTINGS, "max_tokens": 2048, "compute_dtype": "fp16",
            "gemma_snapshot": None, "qwen_snapshot": None}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_plan(official_csv, extension_csv):
    official, validation, _, plan = baseline_plan(official_csv, 0, "ctx2048", SETTINGS)
    if plan["validation_ids_sha256"] != VALIDATION_IDS_SHA256:
        raise ValueError("Official F0 validation IDs changed")
    if sha256_file(extension_csv) != EXTENSION_SHA256:
        raise ValueError("Prepared Arena 140k extension does not match its audited SHA-256")
    extension = pd.read_csv(extension_csv, usecols=COLUMNS, dtype={ID_COLUMN: str}, keep_default_na=False)
    if len(extension) != 107581 or extension[ID_COLUMN].duplicated().any():
        raise ValueError("Expected 107,581 unique extension IDs")
    if not extension[ID_COLUMN].str.startswith("arena140k:").all():
        raise ValueError("Extension IDs must be in the Arena 140k namespace")
    labels = labels_from_one_hot(extension)
    if np.bincount(labels, minlength=3).tolist() != EXTENSION_LABEL_COUNTS:
        raise ValueError("Arena 140k label counts changed")
    extension["label"] = labels
    official_development = pd.concat([official["prompt"], validation["prompt"]], ignore_index=True)
    if set(prompt_groups(official_development)) & set(prompt_groups(extension["prompt"])):
        raise ValueError("Extension overlaps the official development Prompt groups")
    training = pd.concat([official, extension.loc[:, [ID_COLUMN, *PROMPT_COLUMNS, "label"]]], ignore_index=True)
    epoch = F0Epoch(len(training), SETTINGS["effective_batch_size"], SETTINGS["seed"])
    if (len(training), len(validation), epoch.updates) != (138064, 15439, 8629):
        raise ValueError("Unexpected expanded F0 split or number of updates")
    source = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    ordered_ids = training[ID_COLUMN].astype(str).to_numpy()[epoch.order]
    plan.update({
        "experiment": "arena140k-v1-ctx2048",
        "extension_csv_sha256": EXTENSION_SHA256,
        "official_training_rows": len(official),
        "extension_training_rows": len(extension),
        "extension_label_counts": dict(zip(LABEL_COLUMNS, EXTENSION_LABEL_COUNTS)),
        "extension_official_development_prompt_overlap": 0,
        "f0_training_rows": len(training),
        "source_sha256": hashlib.sha256(bytes.fromhex(plan["source_sha256"]) + source).hexdigest(),
        "training_rows_sha256": epoch.order_sha256,
        "training_ids_sha256": hashlib.sha256("\n".join(ordered_ids).encode("utf-8")).hexdigest(),
        "optimizer_updates_planned": epoch.updates,
        "final_update_rows_per_rank": [len(epoch.batch(epoch.updates - 1, rank, 2)[0]) for rank in range(2)],
    })
    return training, validation, epoch, plan


def profile_rows(frame, epoch, official_count):
    from itertools import zip_longest

    from transformers import AutoTokenizer

    gemma = AutoTokenizer.from_pretrained(
        SETTINGS["model_id"], revision=SETTINGS["revision"], local_files_only=True,
    )
    qwen = AutoTokenizer.from_pretrained(
        SETTINGS["comparison_model_id"], revision=SETTINGS["comparison_revision"], local_files_only=True,
    )
    encoder = PreferenceEncoder(gemma, qwen, max_tokens=SETTINGS["max_tokens"])
    summaries = {}
    rng = np.random.default_rng(SETTINGS["seed"])
    for name, source in (("official", frame.iloc[:official_count]), ("extension", frame.iloc[official_count:])):
        sample = source.iloc[rng.choice(len(source), size=384, replace=False)]
        samples = []
        for _, prompt, a, b, label in sample.itertuples(index=False, name=None):
            turns = list(zip_longest(_turns(prompt), _turns(a), _turns(b), fillvalue=""))
            uncut = len(encoder._token_ids(gemma, _render(turns)))
            packed = encoder.encode(prompt, a, b, label)
            samples.append((uncut, len(packed.input_ids), packed.truncated, len(turns) > 1))
        values = np.asarray(samples)
        length = source[list(PROMPT_COLUMNS)].apply(lambda column: column.str.len()).sum(axis=1)
        extremes = list(dict.fromkeys([int(length.idxmax()), int(length.loc[source["label"].eq(2)].idxmax())]))
        for index in extremes:
            _, prompt, a, b, label = frame.iloc[index]
            for swap in (False, True):
                packed = encoder.encode(prompt, a, b, label, swap=swap)
                if not 0 < len(packed.input_ids) <= SETTINGS["max_tokens"]:
                    raise ValueError("Extreme sample encoding did not satisfy the context limit")
        summaries[name] = {
            "rows": len(source),
            "sample_rows": len(samples),
            "percentiles": [50, 90, 95, 99],
            "uncut_tokens": np.percentile(values[:, 0], [50, 90, 95, 99]).tolist(),
            "retained_tokens": np.percentile(values[:, 1], [50, 90, 95, 99]).tolist(),
            "truncated_fraction": float(values[:, 2].mean()),
            "sample_multiturn_rows": int(values[:, 3].sum()),
            "estimated_tokens_per_epoch": round(float(values[:, 1].mean()) * len(source)),
            "largest_serialized_row_chars": int(length.max()),
            "extreme_rows_checked_in_both_orders": len(extremes),
        }
    first = frame.iloc[epoch.order[:SETTINGS["effective_batch_size"]]]
    summaries["first_optimizer_update"] = {
        "official_rows": int(sum(i < official_count for i in first.index)),
        "extension_rows": int(sum(i >= official_count for i in first.index)),
        "ties": int(first["label"].eq(2).sum()),
        "multiturn_rows": int(first["prompt"].map(lambda x: len(_turns(x)) > 1).sum()),
    }
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-csv", required=True, type=Path)
    parser.add_argument("--extension-csv", required=True, type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-updates-this-run", type=_positive_int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.train and (args.output is None or args.profile):
        parser.error("Training requires --output and runs separately from --profile")
    training, validation, epoch, plan = build_plan(args.official_csv, args.extension_csv)
    if args.profile:
        print(json.dumps(profile_rows(training, epoch, plan["official_training_rows"]), indent=2), flush=True)
        return
    rank = int(os.environ["LOCAL_RANK"]) if args.train else 0
    if rank == 0:
        print(json.dumps({"mode": "train" if args.train else "cpu_audit", **plan}, indent=2), flush=True)
    if not args.train:
        return
    if rank not in (0, 1) or os.environ.get("WORLD_SIZE") != "2" or os.environ.get("RANK") != str(rank):
        parser.error("Launch two workers on one node using torchrun")

    import torch

    from arena.gemma4_f0 import run_f0
    from arena.gemma4_smoke_cli import _check_versions

    _check_versions({**PACKAGES, "safetensors": "0.8.0", "tokenizers": "0.22.2"})
    run_f0(training, validation, epoch, SETTINGS, plan, args.output, rank=rank, world_size=2,
           resume=args.resume, checkpoint_every=25, max_updates_this_run=args.max_updates_this_run,
           swap_average=True, export_validation_predictions=True)
    print(f"Peak GPU memory rank {rank}: {torch.cuda.max_memory_reserved(rank)} reserved bytes", flush=True)


if __name__ == "__main__":
    main()
