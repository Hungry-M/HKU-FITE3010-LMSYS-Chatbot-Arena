"""Verify teacher and model artifacts, run student arms, and score them."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import pandas as pd

from arena.data import LABEL_COLUMNS, canonicalize_prompt
from distill_bonsai import checked_lock, targets


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, record):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def verified_teacher(teacher_path, lock, running, inputs):
    additional = lock.get("additional_teacher")
    rows = additional["rows"] if additional else lock["train_rows"]
    input_sha = additional["input_sha256"] if additional else lock["files"]["teacher-input.csv"]
    shards = [inputs / name for name in additional["reused_files"]] if additional else []
    hashes = {f"archived/{path.name}" if additional else path.name: digest(path) for path in shards}
    for rank in range(2):
        path = teacher_path / f"teacher-rank{rank}.csv"
        rank_receipt = json.loads(path.with_suffix(".json").read_bytes())
        if (rank_receipt["teacher"] != lock["teacher"]
                or rank_receipt["input_sha256"] != input_sha
                or rank_receipt["rank"] != rank
                or rank_receipt["rows"] != len(range(rank, rows, 2))
                or rank_receipt["predictions_sha256"] != digest(path)):
            raise ValueError("Teacher shard receipt does not match the frozen study")
        shards.append(path)
        hashes[path.name] = rank_receipt["predictions_sha256"]
    ready = running / "completed-teacher.json"
    write(ready, hashes)
    return shards


def probabilities(stage, tokens, ids):
    parts = [pd.read_csv(stage / f"predictions-{tokens}-{rank}.csv", dtype={"id": str}) for rank in range(2)]
    values = pd.concat(parts).set_index("id", verify_integrity=True)
    if set(values.index) != set(ids):
        raise ValueError("Evaluation ID coverage differs from the locked validation set")
    p = values.loc[ids, list(LABEL_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1., atol=1e-6, rtol=0):
        raise ValueError("Invalid student probabilities")
    return p / p.sum(1, keepdims=True)


def paired(delta, prompt_groups):
    codes, unique = pd.factorize(prompt_groups, sort=True)
    tot = np.bincount(codes, weights=delta)
    count = np.bincount(codes)
    rng = np.random.default_rng(6127)
    draws = rng.integers(0, len(unique), (2048, len(unique)))
    estimates = tot[draws].sum(axis=1) / count[draws].sum(axis=1)
    return {"delta": float(delta.mean()), "ci95": np.quantile(estimates, [.025, .975]).tolist()}


def compare(inputs, output, lock):
    data = pd.read_csv(inputs / "validation.csv", dtype={"id": str})
    labels = data.label.to_numpy(dtype=int)
    if len(data) != lock["validation_rows"] or not np.isin(labels, (0, 1, 2)).all():
        raise ValueError("Invalid validation rows or labels")
    plan = lock["student"]
    tokens = plan["acceptance"]["tokens"]
    train_arms = list(plan["arms"])
    reference_arms = list(plan.get("evaluation_adapters", {"baseline": {}}))
    contrasts = plan.get("paired_comparisons")
    if contrasts is None:
        contrasts = [(arm, "baseline") for arm in train_arms] + [(arm, "hard") for arm in train_arms if arm != "hard"]
    predictions = {arm: probabilities(output / arm, tokens, data.id) for arm in (*reference_arms, *train_arms)}
    losses = {arm: -np.log(p[np.arange(len(data)), labels].clip(1e-15)) for arm, p in predictions.items()}
    if plan.get("report_conditional_winner"):
        decisive = labels != 2
        conditional = {}
        for arm, values in predictions.items():
            p = values[decisive, :2]
            p /= p.sum(1, keepdims=True).clip(1e-15)
            conditional[arm] = np.zeros(len(data))
            conditional[arm][decisive] = -np.log(p[np.arange(len(p)), labels[decisive]].clip(1e-15))
    summary = {}
    for source, rows in data.groupby("source", sort=True):
        index = rows.index.to_numpy()
        groups = rows.prompt.map(canonicalize_prompt)
        current = {key: value[index] for key, value in losses.items()}
        summary[source] = {"rows": len(rows), "log_loss": {arm: float(loss.mean()) for arm, loss in current.items()}}
        for arm, control in contrasts:
            delta = current[arm] - current[control]
            result = paired(delta, groups)
            if plan.get("report_outcome_strata"):
                for name, mask in (("tie", labels[index] == 2), ("decisive", labels[index] != 2)):
                    if mask.any():
                        result[name] = {"rows": int(mask.sum()), **paired(delta[mask], groups.to_numpy()[mask])}
            if plan.get("report_conditional_winner"):
                mask = labels[index] != 2
                if mask.any():
                    difference = (conditional[arm] - conditional[control])[index][mask]
                    result["conditional_ab"] = {"rows": int(mask.sum()), **paired(difference, groups.to_numpy()[mask])}
            summary[source][f"{arm}_minus_{control}"] = result
    return summary


def run_stage(bundle, inputs, base, tokenizer, archived, arm, stage, score_training=False):
    adapter = bundle / "start-adapter"
    if arm in archived and "remote_path" in archived[arm]:
        relative = Path(archived[arm]["remote_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid archived adapter path")
        adapter = Path.home() / relative
    options = ["--score-training"] if score_training else []
    subprocess.run([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
                    bundle / "distill_student.py", "--inputs", inputs, "--snapshot", base,
                    "--adapter", adapter, "--gemma-tokenizer", tokenizer, "--output", stage,
                    "--arm", arm, *options], check=True)
    return [json.loads((stage / f"rank-{rank}-receipt.json").read_bytes()) for rank in range(2)]


def main(bundle, teacher, base, tokenizer):
    os.umask(0o077)
    start = perf_counter()
    inputs = bundle / "distill-pilot"
    lock = checked_lock(inputs)
    manifest = json.loads((bundle / "qwen-base.json").read_bytes())
    if (manifest["repo"], manifest["revision"]) != (lock["student"]["model"], lock["student"]["revision"]):
        raise ValueError("Snapshot manifest differs from the locked student")
    for row in manifest["files"]:
        path = base / row["name"]
        if path.stat().st_size != row["bytes"] or digest(path) != row["sha256"]:
            raise ValueError(f"Invalid cached student file {path.name}")
    for name, expected in json.loads((bundle / "gemma-sha.json").read_bytes()).items():
        if digest(tokenizer / name) != expected:
            raise ValueError(f"Invalid Gemma tokenizer file {name}")

    out = bundle / "runs" / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True)
    teacher_parts = verified_teacher(teacher, lock, out, inputs)
    plan = lock["student"]
    archived = plan.get("evaluation_adapters", {"baseline": {}})
    anchor = None
    if "training_anchor" in plan:
        anchor_arm = plan["training_anchor"]
        if anchor_arm not in archived:
            raise ValueError("The training anchor must be a frozen evaluation adapter")
        stage = out / "training-anchor"
        print(f"Scoring the frozen training set with {anchor_arm}", flush=True)
        run_stage(bundle, inputs, base, tokenizer, archived, anchor_arm, stage, score_training=True)
        ids = pd.read_csv(inputs / "teacher-input.csv", dtype={"id": str}, usecols=["id"]).id
        tokens = plan["acceptance"]["tokens"]
        anchor = pd.DataFrame(probabilities(stage, tokens, ids), index=ids, columns=LABEL_COLUMNS)
    targets(teacher_parts, inputs, anchor=anchor)
    print(f"Pinned local models and {lock['train_rows']:,} targets verified in {perf_counter() - start:.1f}s", flush=True)
    receipts = {}
    for arm in (*archived, *lock["student"]["arms"]):
        stage = out / arm
        print(f"Starting {arm}", flush=True)
        receipts[arm] = run_stage(bundle, inputs, base, tokenizer, archived, arm, stage)
        write(out / "completed-arms.json", receipts)
    result = {"job": int(os.environ["SLURM_JOB_ID"]), "teacher": lock["teacher"], "student": lock["student"],
              "validation_sha256": lock["files"]["validation.csv"], "dev": compare(inputs, out, lock),
              "arms": receipts, "wall_seconds": perf_counter() - start,
              "files": {path.relative_to(out).as_posix(): digest(path) for path in out.rglob("*") if path.is_file()}}
    write(out / "result.json", result)
    print(json.dumps(result["dev"], indent=2), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
