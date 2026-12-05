"""Freeze and score the Qwen R disagreement policy on fresh F0 prompt groups."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.data import LABEL_COLUMNS, canonicalize_prompt, labels_from_one_hot
from arena.llm_f0 import F0_CSV_SHA256
from arena.metrics import bootstrap_mean_ci, per_sample_log_loss
from arena.preference_agent import PreferenceAgent
from arena.qwen_cross_eval import PROTOCOL_MODULES, confirm_rows
from arena.qwen_prompt_experiment import cohorts, fingerprint, verified_f0, write_json
from arena.qwen_prompt_router import grouped_order, route
from arena.qwen_r_model import MODEL_REVISION, load_qwen_r, sha256, verify_adapter, verify_snapshot
from arena.qwen_r_review import QwenPairBackend

ROWS = 1024
HISTORY_SHA = "7e8e3064da59190718570fd54d0947a6d4dac9c5ef828e9a88bca354699e854e"
DEFAULT_PROFILE = ROOT / "configs/preference_agent.json"


def prepare(train, history, profile, topic_status):
    if sha256(history) != HISTORY_SHA:
        raise ValueError("Historical IDs differ from the archived 1,024-row CSV")
    design = json.loads((ROOT / "configs/qwen_r_prompt_routing.json").read_text(encoding="utf-8"))
    split_config = ROOT / "configs/ml_v1.json"
    _, validation = verified_f0(train, split_config)
    seed = design["seed"]
    splits = cohorts(validation, seed, design["long_answer_chars"])
    previous = confirm_rows(validation, splits, history, seed)
    excluded = set(previous.group) | set(splits["smoke"].group) | set(splits["screen"].group)
    # The historical ID file contains original competition row IDs, not prompts.
    historical_ids = pd.read_csv(history, dtype={"id": "int64"}).id
    order = grouped_order(validation, seed)
    by_id = validation.set_index("id", verify_integrity=True)

    excluded.update(by_id.loc[historical_ids, "prompt"].map(canonicalize_prompt))
    fresh = order.loc[~order.group.isin(excluded)].copy()
    fresh["draw"] = fresh.group.map(
        lambda group: hashlib.sha256(("qwen-r-review-confirm-v1\0" + group).encode()).hexdigest()
    )
    fresh = fresh.sort_values("draw").head(ROWS)
    if len(fresh) != ROWS:
        raise ValueError("Too few separate F0 prompt groups")
    lock = {
        "policy": "review_on_answer_order_disagreement",
        "agent_config": {**profile, "default_policy": "original"},
        "topic_status": topic_status,
        "max_tokens": design["max_tokens"],
        "model_revision": MODEL_REVISION,
        "split_sha256": sha256(split_config),
        "history_sha256": HISTORY_SHA,
        "ids": fresh.id.tolist(),
        "bootstrap_seed": 42,
        "bootstrap_resamples": 10_000,
        "confidence": 0.95,
        "adopt_if_delta_ci_upper_below": 0.0,
        "max_review_rate": 0.25,
    }
    return lock, fresh


def load_router_decision(directory):
    selection_path = directory / "selection.json"
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    status = {"selection_sha256": sha256(selection_path), "enabled": False}
    if selection["selected"] is None:
        return {**status, "reason": "no_threshold_met_oof_precision_floor"}, None

    audit_path = directory / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit["selection_sha256"] != status["selection_sha256"]:
        raise ValueError("Topic audit and threshold selection differ")
    status["audit_sha256"] = sha256(audit_path)
    if not audit["passed"]:
        return {**status, "reason": "independent_topic_audit_failed"}, None
    artifact = directory / "candidate.joblib"
    if (sha256(artifact) != selection["candidate_sha256"] or sklearn_version != selection["sklearn_version"]
            or audit["routed"] < selection["min_audit_routed"] or audit["rows"] != 100
            or audit["precision"] < selection["min_audit_precision"]):
        raise ValueError("Topic model or audit does not meet the frozen configuration")
    model, enabled = joblib.load(artifact)

    def classify(prompt):
        return str(route(model, pd.Series([prompt]), selection["selected"], enabled)[0])

    return {**status, "enabled": True, "model_sha256": selection["candidate_sha256"],
            "min_probability": selection["selected"]["min_probability"],
            "min_margin": selection["selected"]["min_margin"]}, classify


def pack_predictions(predictions):
    return {name: {"p": pred.probabilities.tolist(), "rubric": pred.review_rubric,
                   "disagreed": pred.disagreed} for name, pred in predictions.items()}


def summarize(records, labels, lock, *, confirmation):
    arms = ["original", "generic_review"]
    if lock["topic_status"]["enabled"]:
        arms.append("topic_review")
    if len(labels) != len(records) or not records or any(set(row) != set(arms) for row in records):
        raise ValueError("Checkpoints must cover every evaluation arm for each group")
    losses = {name: per_sample_log_loss(labels, np.array([row[name]["p"] for row in records])) for name in arms}

    def delta(candidate, reference):
        low, high, mean = bootstrap_mean_ci(
            losses[candidate] - losses[reference], n_boot=lock["bootstrap_resamples"],
            confidence=lock["confidence"], seed=lock["bootstrap_seed"],
        )
        return {"delta": mean, "ci95": [low, high]}

    reviewed = sum(row["generic_review"]["rubric"] is not None for row in records)
    rate = reviewed / len(records)
    comparisons = {"generic_vs_original": delta("generic_review", "original")}
    selected = "original"
    threshold = lock["adopt_if_delta_ci_upper_below"]
    if (confirmation and rate <= lock["max_review_rate"]
            and comparisons["generic_vs_original"]["ci95"][1] < threshold):
        selected = "generic_review"
    if "topic_review" in arms:
        comparisons["topic_vs_generic"] = delta("topic_review", "generic_review")
        if selected == "generic_review" and comparisons["topic_vs_generic"]["ci95"][1] < threshold:
            selected = "topic_review"
    return {"rows": len(records), "stage": "confirmation" if confirmation else "historical_replay",
            "reviewed": reviewed, "review_rate": rate,
            "specialized_reviews": sum("topic_review" in row and
                                       row["topic_review"]["rubric"] != row["generic_review"]["rubric"]
                                       for row in records),
            "scores": {name: float(loss.mean()) for name, loss in losses.items()},
            "comparisons": comparisons, "selected_policy": selected}


def replay(cache, train, output, profile):
    if sha256(train) != F0_CSV_SHA256:
        raise ValueError("Historical replay requires the locked competition training CSV")
    historic = json.loads((cache / "confirm-lock.json").read_text(encoding="utf-8"))
    ids = historic["sample_ids"]
    cached = {}
    for number in (0, 1):
        path = cache / f"confirm-{number}.sqlite3"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for sample_id, rubric, ab, ba in db.execute("SELECT id,arm,ab,ba FROM pairs"):
                key = (sample_id, rubric)
                if key in cached:
                    raise ValueError("Duplicate cached rubric prediction")
                cached[key] = [json.loads(ab), json.loads(ba)]
    expected = {(sample_id, arm) for sample_id in ids for arm in ("original", "material_errors")}
    if len(ids) != 512 or len(set(ids)) != len(ids) or set(cached) != expected:
        raise ValueError("Historical cache and its locked 512 IDs differ")

    names = {rubric: name for name, rubric in profile["rubrics"].items()}

    class CachedBackend:
        def prepare(self, prompt, a, b, *, instruction, rubrics):
            return lambda rubric: cached[int(prompt), names[rubric]]

    judge = PreferenceAgent(CachedBackend(), profile)
    records = [pack_predictions(judge.compare(str(sample_id), "", "")) for sample_id in ids]
    rows = pd.read_csv(train, usecols=["id", *LABEL_COLUMNS]).set_index("id", verify_integrity=True)
    labels = labels_from_one_hot(rows.loc[ids])
    lock = {"topic_status": {"enabled": False}, "bootstrap_resamples": 10_000, "bootstrap_seed": 42,
            "confidence": 0.95, "adopt_if_delta_ci_upper_below": 0.0, "max_review_rate": 0.25}
    result = summarize(records, labels, lock, confirmation=False)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "historical-replay.json", result)
    print(json.dumps(result, indent=2))


def run(fresh, lock, output, args, topic_router):
    import torch

    verify_snapshot(args.snapshot)
    adapter = verify_adapter(args.adapter)
    manifest = json.dumps({
        "selection": fingerprint(lock), "adapter": adapter,
        "runner_sha256": sha256(Path(__file__)),
        "source": {name: sha256(ROOT / f"src/arena/{name}.py")
                   for name in (*PROTOCOL_MODULES, "preference_agent", "qwen_r_review")},
        "runtime": {name: version(name) for name in (
            "torch", "transformers", "bitsandbytes", "peft", "accelerate", "tokenizers", "safetensors",
        )},
        "gpu": torch.cuda.get_device_name(0),
    }, sort_keys=True)
    shard = getattr(args, "shard", None)
    if shard is not None:
        fresh = fresh.iloc[shard::2]
    path = output / ("policy-predictions.sqlite3" if shard is None else f"policy-predictions-{shard}.sqlite3")
    with closing(sqlite3.connect(path)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS run (manifest TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS scores (id INTEGER PRIMARY KEY, arms TEXT NOT NULL)")
            saved = db.execute("SELECT manifest FROM run").fetchall()
            if not saved:
                db.execute("INSERT INTO run VALUES (?)", (manifest,))
            elif saved != [(manifest,)]:
                raise ValueError("Stored predictions belong to a different run")
        scores = dict(db.execute("SELECT id,arms FROM scores"))
        if set(scores) - set(fresh.id):
            raise ValueError("Stored predictions contain IDs outside the locked cohort")
        pending = fresh.loc[~fresh.id.isin(scores)].head(args.limit)
        if len(pending):
            tokenizer, predict = load_qwen_r(args.adapter, args.snapshot)
            backend = QwenPairBackend(tokenizer, predict, max_tokens=lock["max_tokens"])
            judge = PreferenceAgent(backend, lock["agent_config"], topic_router)
            for row in pending.itertuples():
                predictions = pack_predictions(judge.compare(row.prompt, row.response_a, row.response_b))
                saved_row = json.dumps(predictions, allow_nan=False)
                with db:
                    db.execute("INSERT INTO scores VALUES (?, ?)", (row.id, saved_row))
                scores[row.id] = saved_row
    print(f"Completed {len(scores)}/{len(fresh)} prompt groups.", flush=True)
    if shard is not None or len(scores) < len(fresh):
        return

    save_result(fresh, lock, output, scores)


def save_result(fresh, lock, output, scores):
    records = [json.loads(scores[i]) for i in fresh.id]
    report = summarize(records, fresh.label.to_numpy(), lock, confirmation=True)
    report["lock_sha256"] = fingerprint(lock)
    report["topic_status"] = lock["topic_status"]
    write_json(output / "policy-result.json", report)
    write_json(output / "selected-agent.json", {**lock["agent_config"], "default_policy": report["selected_policy"]})
    print(json.dumps(report, indent=2))


def finalize_shards(fresh, lock, output):
    scores = {}
    shard_manifests = []
    for shard in (0, 1):
        path = output / f"policy-predictions-{shard}.sqlite3"
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            manifest = db.execute("SELECT manifest FROM run").fetchone()[0]
            shard_scores = dict(db.execute("SELECT id,arms FROM scores"))
        if set(shard_scores) != set(fresh.iloc[shard::2].id):
            raise ValueError(f"Shard {shard} has not covered its locked IDs")
        shard_manifests.append(manifest)
        scores.update(shard_scores)
    if len(set(shard_manifests)) != 1 or json.loads(shard_manifests[0])["selection"] != fingerprint(lock):
        raise ValueError("Shard manifests do not share the frozen evaluation")
    save_result(fresh, lock, output, scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run", "replay", "finalize"])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--history", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--router-dir", type=Path)
    parser.add_argument("--profile", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--shard", type=int, choices=[0, 1])
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text(encoding="utf-8"))
    if args.stage == "replay":
        if args.cache is None:
            parser.error("replay requires --cache")
        replay(args.cache, args.train, args.output, profile)
        return
    if args.history is None or args.router_dir is None:
        parser.error("prepare and run require --history and --router-dir")
    if args.stage == "run" and (args.adapter is None or args.snapshot is None or args.limit < 1):
        parser.error("run requires --adapter, --snapshot and a positive --limit")
    topic_status, topic_router = load_router_decision(args.router_dir)
    lock, fresh = prepare(args.train, args.history, profile, topic_status)
    legacy_lock = args.output / "lock.json"
    if legacy_lock.exists() and json.loads(legacy_lock.read_text(encoding="utf-8"))["ids"] != lock["ids"]:
        raise ValueError("The new protocol must use the same previously locked IDs")
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = args.output / "policy-lock.json"
    if lock_path.exists() and json.loads(lock_path.read_text(encoding="utf-8")) != lock:
        raise ValueError("The experiment settings differ from the locked run")
    if args.stage == "prepare":
        write_json(lock_path, lock)
        print(f"Locked {len(fresh)} prompt groups ({fingerprint(lock)}).")
        return
    if not lock_path.exists():
        parser.error("Run prepare to freeze the experiment before starting inference")
    if args.stage == "finalize":
        finalize_shards(fresh, lock, args.output)
    else:
        run(fresh, lock, args.output, args, topic_router)


if __name__ == "__main__":
    main()
