"""Seven fixed rubrics evaluated on identical dialogues, one SQLite shard per GPU."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import platform
import sqlite3
import subprocess
import sys
import time
from importlib.metadata import version

import numpy as np
import pandas as pd

from arena.data import canonicalize_prompt
from arena.llm_f0 import PreferenceEncoder, _turns
from arena.metrics import bootstrap_mean_ci, per_sample_log_loss
from arena.qwen_prompt_experiment import ROOT, SWAP, check_padding, cohorts, fingerprint, verified_f0, write_json
from arena.qwen_prompt_router import TOPICS, grouped_order
from arena.qwen_r_model import MODEL_REVISION, SNAPSHOT_SHA256, load_qwen_r, sha256, verify_adapter, verify_snapshot
from arena.qwen_strategy import save_strategy, screen_decision, segment_evidence, strategy_records

PROTOCOL_MODULES = (
    "__init__", "data", "development", "llm_f0", "metrics", "qwen_cross_eval",
    "qwen_prompt_experiment", "qwen_prompt_router", "qwen_r_model", "qwen_strategy", "splits",
)


def screen_topics(frame, path):
    labels = pd.read_csv(path).set_index("id", verify_integrity=True)
    if set(labels.index) != set(frame.id):
        raise ValueError("Screen topic IDs do not match the frozen cohort")
    labels = labels.loc[frame.id]
    hashes = [hashlib.sha256(p.encode()).hexdigest() for p in frame.prompt]
    if labels.prompt_sha256.tolist() != hashes or not labels[["topic", "auto_topic"]].isin(TOPICS).all().all():
        raise ValueError("Screen prompts or topic labels differ from the locked design")
    return labels


def confirm_rows(validation, splits, history_path, seed):
    history = pd.read_csv(history_path, dtype={"id": "int64"})
    if len(history) != 1024 or history.id.nunique() != 1024:
        raise ValueError("Supply the 1,024 unique historical selection IDs in a CSV with an id column")
    by_id = validation.set_index("id", verify_integrity=True)
    excluded = set(by_id.loc[history.id, "prompt"].map(canonicalize_prompt))
    excluded.update(splits["smoke"].group)
    excluded.update(splits["screen"].group)
    order = grouped_order(validation, seed)
    picked = order.loc[~order.group.isin(excluded)].head(len(splits["confirm"])).copy()
    if len(picked) != len(splits["confirm"]):
        raise ValueError("Too few independent confirmation groups")
    return picked


def shard_manifest(manifest, subset, shard):
    return {**manifest, "shard": shard, "ids": subset.id.tolist()}


def shard_progress(output, stage, manifest, frame, arms):
    progress = []
    for shard in range(2):
        subset = frame.iloc[shard::2]
        expected = {(sample_id, arm) for sample_id in subset.id for arm in arms}
        path = output / f"{stage}-{shard}.sqlite3"
        seen, seconds = set(), 0.0
        if path.exists():
            with closing(open_shard(path, shard_manifest(manifest, subset, shard), True)) as db:
                seen = set(db.execute("SELECT id, arm FROM pairs"))
                seconds = db.execute("SELECT COALESCE(SUM(elapsed), 0) FROM pairs").fetchone()[0]
            if not seen <= expected:
                raise ValueError("Unexpected checkpoint keys")
        progress.append({"gpu": shard, "committed": len(seen), "expected": len(expected),
                         "inference_seconds": float(seconds)})
    return progress


def freeze_confirmation(output, protocol_id, screen, validation, splits, arms, history_path, seed, worker=False):
    path = output / "confirm-lock.json"
    recorded_lock = next((r["evidence"] for r in reversed(strategy_records(output))
                          if r["stage"] == "confirm" and r["protocol"] == protocol_id and r["event"] == "frozen"),
                         None)
    if path.exists():
        lock = json.loads(path.read_text(encoding="utf-8"))
        if recorded_lock is not None and lock != recorded_lock:
            raise ValueError("Confirmation lock differs from the frozen strategy entry")
    elif recorded_lock is not None:
        lock = recorded_lock
        if not worker:
            write_json(path, lock)
    else:
        if worker:
            raise ValueError("The coordinator must freeze confirmation before starting workers")
        candidate = screen["selected_fixed"]
        if candidate not in arms:
            raise ValueError("The screening candidate is outside the frozen rubric list")
        if candidate != "original" and history_path is None:
            save_strategy(output, stage="confirm", protocol=protocol_id, event="blocked", progress=[],
                          evidence={"candidate": candidate, "required_unique_history_ids": 1024},
                          decision="await_history_ids", reason="Exclude historical selection groups before scoring.",
                          next_action="Provide historical_f0_ids.csv.")
            raise ValueError("Confirmation requires --history-ids for prior selection overlap checks")
        frame = (confirm_rows(validation, splits, history_path, seed) if candidate != "original"
                 else splits["confirm"].iloc[:0])
        lock = {"protocol": protocol_id, "candidate": candidate, "sample_ids": frame.id.tolist(),
                "history_sha256": sha256(history_path) if candidate != "original" else None,
                "rule": {"statistic": "candidate_minus_original_log_loss", "bootstrap_resamples": 10_000,
                         "confidence": 0.95, "seed": seed, "upper_bound_must_be_below": 0.0}}
        write_json(path, lock)
    if lock["protocol"] != protocol_id or lock["candidate"] not in arms:
        raise ValueError("Confirmation lock does not match this protocol")
    if history_path is not None and lock["history_sha256"] and sha256(history_path) != lock["history_sha256"]:
        raise ValueError("Supplied historical ID list differs from the confirmation lock")
    frame = validation.set_index("id", drop=False, verify_integrity=True).loc[lock["sample_ids"]].reset_index(drop=True)
    if lock["candidate"] != "original":
        groups = frame.prompt.map(canonicalize_prompt)
        if len(groups) != len(splits["confirm"]) or not groups.is_unique or not lock["history_sha256"]:
            raise ValueError("Invalid confirmation cohort in the lock")
        if set(groups) & (set(splits["smoke"].group) | set(splits["screen"].group)):
            raise ValueError("Confirmation lock overlaps a development group")
    elif len(frame):
        raise ValueError("A skipped confirmation cannot include sample IDs")
    if not worker:
        save_strategy(output, stage="confirm", protocol=protocol_id, event="frozen", progress=[],
                      evidence=lock, decision="skip_original_won" if frame.empty else "confirm_frozen_candidate",
                      reason="Freeze the candidate, cohort, and test before any confirmation inference.",
                      next_action="Use the original rubric." if frame.empty else "Run the locked A/B comparison.")
    return lock, frame


def summarize_screen(frame, topics, arms, cube, seed):
    # Each row is a unique question group, each column a fixed rubric.
    y = frame.label.to_numpy()
    losses = np.column_stack([per_sample_log_loss(y, cube[:, i]) for i in range(len(arms))])
    index = np.arange(len(y))
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y), dtype=int)
    folds[rng.permutation(len(y))] = index % 2
    fixed = np.empty(len(y), dtype=int)
    winners = []
    for fold in (0, 1):
        test = folds == fold
        best = int(losses[~test].mean(axis=0).argmin())
        winners.append(arms[best])
        fixed[test] = best
    fixed_loss = losses[index, fixed]
    matrix = []
    for name in TOPICS:
        mask = topics.topic.to_numpy() == name
        for col, arm in enumerate(arms):
            delta = losses[mask, col] - fixed_loss[mask]
            matrix.append(dict(topic=name, arm=arm, n=int(mask.sum()), delta=float(delta.mean()) if len(delta) else None))
    strategies = {"fixed": fixed_loss}
    for name, column in (("blind", "topic"), ("automatic", "auto_topic")):
        chosen = fixed.copy()
        for i, arm in enumerate(topics[column]):
            if arm != "general":
                chosen[i] = arms.index(arm)
        strategies[name] = losses[index, chosen]
        # Exact expectation of random assignment with the same counts in each held-out fold.
        shuffled = np.empty(len(y))
        for fold in (0, 1):
            test = folds == fold
            counts = np.bincount(chosen[test], minlength=len(arms))
            shuffled[test] = losses[test] @ (counts / counts.sum())
        strategies[name + "_shuffled"] = shuffled
    stats = {key: {"log_loss": float(val.mean()), "delta_vs_fixed": float((val-fixed_loss).mean())}
             for key, val in strategies.items()}
    best = int(losses.mean(axis=0).argmin())
    return {"selected_fixed": arms[best], "crossfit_winners": winners, "matrix": matrix, "strategies": stats,
            "automatic_minus_blind": float((strategies["automatic"] - strategies["blind"]).mean()),
            "fixed_log_loss": dict(zip(arms, losses.mean(axis=0).tolist()))}


def open_shard(path, manifest, resume):
    if path.exists() and not resume:
        raise ValueError(f"Checkpoint already exists: {path}. Pass --resume.")
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS run(manifest TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS pairs(
                id INTEGER, arm TEXT, ab TEXT NOT NULL, ba TEXT NOT NULL, probs TEXT NOT NULL,
                ab_tokens INTEGER, ba_tokens INTEGER, elapsed REAL, truncated INTEGER,
                first_turn INTEGER, turns_json TEXT NOT NULL, PRIMARY KEY(id,arm))""")
            saved = db.execute("SELECT manifest FROM run").fetchall()
            value = json.dumps(manifest, sort_keys=True)
            if not saved:
                db.execute("INSERT INTO run VALUES (?)", (value,))
            elif saved != [(value,)]:
                raise ValueError("Checkpoint manifest mismatch; choose another output directory")
    except BaseException:
        db.close()
        raise
    return db


def write_pairs(db, rows):
    with db:
        db.executemany("INSERT INTO pairs VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)


def run_pairs(db, frame, arms, encoder, predict, limit, smoke=False):
    completed = set(db.execute("SELECT id,arm FROM pairs"))
    pending = []
    count = 0
    if smoke:
        check_padding(predict, encoder.tokenize([("Q", "A", "B")]),
                      encoder.tokenize([("A longer padding check", "A", "B")]))
    for row in frame.itertuples():
        needed = [arm for arm in arms if (row.id, arm) not in completed]
        if not needed or count >= limit:
            continue
        kept, truncated = encoder.retain_turns(row.prompt, row.response_a, row.response_b)
        first = max(len(_turns(v)) for v in (row.prompt, row.response_a, row.response_b)) - len(kept) + 1
        for arm in needed[:limit-count]:
            rubric = encoder.arm_text[arm]
            ab, ba = [encoder.tokenize(kept, swap=order, rubric=rubric) for order in (False, True)]
            start = time.perf_counter()
            raw = np.asarray(predict([ab, ba]), dtype=float)
            elapsed = time.perf_counter() - start
            per_sample_log_loss(np.array([0, 0]), raw)
            avg = (raw[0] + raw[1, SWAP]) / 2
            pending.append((int(row.id), arm, json.dumps(raw[0].tolist()), json.dumps(raw[1].tolist()),
                            json.dumps(avg.tolist()), len(ab), len(ba), elapsed, int(truncated), first,
                            json.dumps(kept, ensure_ascii=False)))
            count += 1
            if len(pending) == 32:
                write_pairs(db, pending)
                pending.clear()
    write_pairs(db, pending)
    return count


def collect(output, stage, manifest, frame, arms):
    by_pair = {}
    gpu_seconds = []
    truncated = set()
    for shard in range(2):
        subset = frame.iloc[shard::2]
        path = output / f"{stage}-{shard}.sqlite3"
        if not path.exists():
            return None
        with closing(open_shard(path, shard_manifest(manifest, subset, shard), True)) as db:
            rows = db.execute("SELECT id,arm,ab,ba,probs,elapsed,truncated,ab_tokens,ba_tokens,turns_json FROM pairs").fetchall()
        expected = {(i, a) for i in subset.id for a in arms}
        seen = {(i, a) for i, a, *_ in rows}
        if not seen <= expected:
            raise ValueError("Unexpected checkpoint keys")
        if seen != expected:
            return None
        gpu_seconds.append(sum(r[5] for r in rows))
        windows = {}
        cap = manifest.get("protocol", {}).get("design", {}).get("max_tokens", 1536)
        for i, arm, ab, ba, avg, _, cut, ab_tokens, ba_tokens, turns in rows:
            if not (0 < ab_tokens <= cap and 0 < ba_tokens <= cap):
                raise ValueError("A checkpoint input exceeds the planned token budget")
            if turns != windows.setdefault(i, turns):
                raise ValueError("A question's rubrics disagree on its retained source text")
            probs = np.array(json.loads(avg))
            raw = np.array([json.loads(ab), json.loads(ba)])
            per_sample_log_loss(np.array([0, 0]), raw)
            np.testing.assert_allclose(probs, (raw[0] + raw[1, SWAP]) / 2)
            by_pair[i, arm] = probs
            if cut:
                truncated.add(i)
    return (np.array([[by_pair[i, arm] for arm in arms] for i in frame.id]), gpu_seconds, len(truncated))


def record_recovered_progress(output, stage, protocol_id, before):
    recorded = next((r["progress"] for r in reversed(strategy_records(output))
                     if r["stage"] == stage and r["protocol"] == protocol_id and r["progress"]), [])
    if before != recorded and any(gpu["committed"] for gpu in before):
        save_strategy(output, stage=stage, protocol=protocol_id, event="recovered", progress=before,
                      evidence={"previously_recorded": recorded}, decision="resume_committed_pairs",
                      reason="SQLite contains committed progress ahead of the strategy log.",
                      next_action="Continue missing pairs or rebuild the report from complete shards.")


def execute_segment(args, protocol_id, manifest, frame, arms, argv):
    output, stage = args.output, args.stage
    before = shard_progress(output, stage, manifest, frame, arms)
    record_recovered_progress(output, stage, protocol_id, before)
    started = time.perf_counter()
    codes = []
    if any(gpu["committed"] < gpu["expected"] for gpu in before):
        try:
            verify_snapshot(args.model_snapshot)
        except (OSError, ValueError) as error:
            save_strategy(output, stage=stage, protocol=protocol_id, event="snapshot_failed", progress=before,
                          evidence={"error": str(error)}, decision="pause_for_diagnosis",
                          reason="The pinned model snapshot did not pass verification.",
                          next_action="Restore the verified snapshot and retry with the same protocol.")
            raise
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
        cli = list(sys.argv[1:] if argv is None else argv)
        cmd = [sys.executable, "-m", "arena.qwen_cross_eval", *cli]
        children = []
        try:
            for shard in range(2):
                if before[shard]["committed"] < before[shard]["expected"]:
                    children.append(subprocess.Popen(cmd + ["--worker", str(shard)],
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": visible[shard]}))
            codes = [child.wait() for child in children]
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
    progress = shard_progress(output, stage, manifest, frame, arms)
    evidence = segment_evidence(progress, before, time.perf_counter() - started, args.max_items)
    if any(codes):
        save_strategy(output, stage=stage, protocol=protocol_id, event="worker_failed", progress=progress,
                      evidence={**evidence, "worker_exit_codes": codes}, decision="pause_for_diagnosis",
                      reason="At least one GPU worker failed.", next_action="Inspect the worker error and resume.")
        raise RuntimeError(f"Worker exit codes {codes}; committed pairs are recoverable")
    if evidence["remaining_pairs"]:
        save_strategy(output, stage=stage, protocol=protocol_id, event="segment", progress=progress,
                      evidence=evidence, decision="continue_same_protocol",
                      reason="More pairs are required for a complete report.",
                      next_action="Save the private output and resume the remaining pairs.")
    return progress, evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["smoke", "screen", "confirm"])
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--history-ids", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-items", type=int, default=512)
    parser.add_argument("--worker", type=int, choices=[0, 1], help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not 2 <= args.max_items <= 512:
        parser.error("--max-items must be in [2,512] across the two workers")
    import torch
    from arena.llm_f0 import F0_CSV_SHA256

    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    design_path = ROOT / "configs/qwen_r_prompt_routing.json"
    split_path = ROOT / "configs/ml_v1.json"
    topics_path = ROOT / "configs/qwen_r_screen_topics.csv"
    design = json.loads(design_path.read_text())
    seed = design["seed"]
    _, validation = verified_f0(args.train_csv, split_path)
    splits = cohorts(validation, seed, design["long_answer_chars"])
    topics = screen_topics(splits["screen"], topics_path)
    frame = splits[args.stage]
    arms = list(design["rubrics"])
    protocol = {"adapter": verify_adapter(args.adapter_dir), "base": MODEL_REVISION, "files": SNAPSHOT_SHA256,
                "csv": F0_CSV_SHA256, "design": design, "split": sha256(split_path), "topics": sha256(topics_path),
                "python": platform.python_version(), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                "runtime": {p:version(p) for p in ("transformers","bitsandbytes","peft","torch","tokenizers",
                             "accelerate","safetensors","numpy","pandas","scikit-learn","scipy")},
                "source": {name: sha256(Path(__file__).with_name(f"{name}.py")) for name in PROTOCOL_MODULES},
                "pair_batch_size": 2, "padding": "right", "quantization": "nf4_double_fp16", "schema": 2}
    protocol_id = fingerprint(protocol)
    lock = None
    if args.stage != "smoke":
        prior = "smoke" if args.stage == "screen" else "screen"
        report = json.loads((output / f"{prior}.json").read_text())
        if report["protocol"] != protocol_id or report["stage"] != prior:
            raise ValueError("Prior stage is from a different protocol")
        if args.stage == "confirm":
            lock, frame = freeze_confirmation(output, protocol_id, report, validation, splits, arms,
                                              args.history_ids, seed, worker=args.worker is not None)
            if lock["candidate"] == "original":
                write_json(output/"confirm.json", {"stage":"confirm", "protocol":protocol_id, "skipped":"original selected"})
                return
            arms = ["original", lock["candidate"]]
    manifest = {"stage": args.stage, "protocol": protocol, "arms": arms,
                "confirmation_lock": fingerprint(lock) if lock else None}
    if args.worker is not None:
        shard = args.worker
        subset = frame.iloc[shard::2]
        with closing(open_shard(output/f"{args.stage}-{shard}.sqlite3",
                                shard_manifest(manifest, subset, shard), args.resume)) as db:
            if db.execute("SELECT COUNT(*) FROM pairs").fetchone()[0] < len(subset)*len(arms):
                tokenizer, predict = load_qwen_r(args.adapter_dir, args.model_snapshot)
                encoder = PreferenceEncoder(tokenizer, None, design["max_tokens"], rubrics=design["rubrics"].values())
                encoder.arm_text = design["rubrics"]
                count = run_pairs(db, subset, arms, encoder, predict, (args.max_items+1-shard)//2, args.stage=="smoke")
                print(f"GPU {shard} committed {count} pairs", flush=True)
        return
    if torch.cuda.device_count() != 2:
        raise RuntimeError("The paired experiment requires two visible GPUs")
    progress, evidence = execute_segment(args, protocol_id, manifest, frame, arms, argv)
    if evidence["remaining_pairs"]:
        print("Segment committed; resume this stage from its SQLite shards.", flush=True)
        return
    try:
        cube, seconds, truncated = collect(output, args.stage, manifest, frame, arms)
    except (ValueError, AssertionError) as error:
        save_strategy(output, stage=args.stage, protocol=protocol_id, event="validation_failed", progress=progress,
                      evidence={"error": str(error)}, decision="pause_for_diagnosis",
                      reason="The completed shards failed validation.",
                      next_action="Diagnose the technical error before advancing this stage.")
        raise
    scores = {arm:float(per_sample_log_loss(frame.label.to_numpy(), cube[:,i]).mean()) for i,arm in enumerate(arms)}
    report = {"stage":args.stage, "protocol":protocol_id, "rows":len(frame), "scores":scores,
              "gpu_seconds":seconds, "last_segment_wall_seconds":evidence["wall_seconds"], "truncated":truncated}
    if args.stage == "smoke":
        report["recommended_next_limit"] = evidence["recommended_next_limit"]
        decision = "start_screen"
        reason = "Both GPU shards passed checks for completeness, tokens, retained text, and A/B probabilities."
        next_action = "Run the seven rubrics on the frozen 192-group screening cohort."
        evidence.update(devices=[torch.cuda.get_device_name(i) for i in range(2)],
                        assets=protocol["adapter"], base_files=SNAPSHOT_SHA256, truncated=truncated)
    if args.stage == "screen":
        report.update(summarize_screen(frame, topics, arms, cube, seed))
        decision, reason = screen_decision(report)
        report["routing_decision"] = decision
        report["recommended_next_limit"] = evidence["recommended_next_limit"]
        next_action = "Freeze the fixed candidate for confirmation. Follow the recorded routing decision separately."
        evidence.update(selected_fixed=report["selected_fixed"], crossfit_winners=report["crossfit_winners"],
                        strategies=report["strategies"], topic_counts=topics.topic.value_counts().to_dict(),
                        automatic_counts=topics.auto_topic.value_counts().to_dict(),
                        matches_on_automatic_specialized=int(
                            ((topics.auto_topic != "general") & (topics.auto_topic == topics.topic)).sum()),
                        matrix="screen-matrix.csv")
        pd.DataFrame(report["matrix"]).to_csv(output/"screen-matrix.csv", index=False)
        pd.DataFrame(report["strategies"]).T.to_csv(output/"screen-strategies.csv")
    if args.stage == "confirm":
        y = frame.label.to_numpy()
        d = per_sample_log_loss(y, cube[:,1]) - per_sample_log_loss(y, cube[:,0])
        rule = lock["rule"]
        lo,hi,mean = bootstrap_mean_ci(d, n_boot=rule["bootstrap_resamples"],
                                      confidence=rule["confidence"], seed=rule["seed"])
        long = np.array([sum(len(s) for raw in (a,b) for s in _turns(raw)) >= design["long_answer_chars"]
                         for a,b in zip(frame.response_a,frame.response_b)])
        slices = {"true_A":y==0, "true_B":y==1, "true_tie":y==2, "long":long}
        improved = hi < rule["upper_bound_must_be_below"]
        report.update(candidate=arms[1], delta=mean, ci95=[lo,hi], improved=improved,
                      mean_abs_probability_change=float(np.abs(cube[:,1]-cube[:,0]).mean()),
                      subsets={k:{"rows":int(v.sum()),"delta":float(d[v].mean()) if v.any() else None}
                               for k,v in slices.items()})
        decision = "adopt_frozen_candidate" if improved else "retain_original"
        reason = "The locked 95% interval upper bound determines whether the candidate improved."
        next_action = "Report confirmation. Use development groups for any follow-up strategy changes."
        evidence.update(candidate=arms[1], delta=mean, ci95=[lo,hi], gpu_seconds=seconds)
    checkpoint = save_strategy(output, stage=args.stage, protocol=protocol_id, event="complete", progress=progress,
                               evidence=evidence, decision=decision, reason=reason, next_action=next_action)
    if "recommended_next_limit" in report:
        report["recommended_next_limit"] = checkpoint["evidence"]["recommended_next_limit"]
    write_json(output/f"{args.stage}.json", report)
    print(json.dumps({k:v for k,v in report.items() if k!="matrix"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
