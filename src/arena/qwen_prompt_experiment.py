"""Run the frozen Qwen R short-prompt experiment with durable inference progress."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sqlite3
import time

import joblib
import numpy as np
import pandas as pd

from arena import data, development, llm_f0, metrics, qwen_prompt_router, qwen_r_model, splits
from arena.data import ID_COLUMN
from arena.llm_f0 import F0_CSV_SHA256, PreferenceEncoder, _turns, load_f0
from arena.metrics import bootstrap_mean_ci, per_sample_log_loss
from arena.qwen_prompt_router import GLOBAL_ARMS, TOPICS, annotation_candidates, fit_router, grouped_order, route
from arena.qwen_r_model import (
    MODEL_ID, MODEL_REVISION, RELEASE_F0_LOG_LOSS, SNAPSHOT_SHA256,
    load_qwen_r, sha256, verify_adapter, verify_snapshot,
)

ROOT = Path(__file__).resolve().parents[2]
SWAP = [1, 0, 2]
CHECKPOINT_FORMAT = 1
SCREEN_ROWS = 192
CONFIRM_ROWS = 512


def write_json(path: Path, value) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verified_f0(train: Path, split: Path):
    if sha256(train) != F0_CSV_SHA256:
        raise ValueError("The original competition train.csv did not match the locked SHA-256")
    return load_f0(train, split)


def cohorts(validation: pd.DataFrame, seed: int, long_chars: int) -> dict[str, pd.DataFrame]:
    order = grouped_order(validation, seed)
    answer_lengths = sum(order[field].map(lambda value: sum(map(len, _turns(value))))
                         for field in ("response_a", "response_b"))
    order["long"] = answer_lengths >= long_chars
    order["multiturn"] = order["prompt"].map(lambda value: len(_turns(value)) > 1)
    smoke = order.groupby(["long", "multiturn"], sort=False).head(8)
    if len(smoke) < 32:
        smoke = pd.concat([smoke, order.drop(smoke.index).head(32 - len(smoke))])
    remaining = order.drop(smoke.index)
    return {"smoke": smoke, "screen": remaining.iloc[:SCREEN_ROWS],
            "confirm": remaining.iloc[SCREEN_ROWS:SCREEN_ROWS + CONFIRM_ROWS]}


def open_checkpoint(path: Path, manifest: dict, *, resume: bool) -> sqlite3.Connection:
    if path.exists() and not resume:
        raise ValueError(f"{path} already exists. Use --resume or another output directory")
    if not path.exists() and resume:
        raise ValueError(f"No checkpoint to resume: {path}")
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK (id = 1), manifest TEXT)")
            db.execute("""CREATE TABLE IF NOT EXISTS predictions (
                arm TEXT NOT NULL, sample_id INTEGER NOT NULL, probs TEXT NOT NULL,
                elapsed REAL NOT NULL, token_count INTEGER NOT NULL, truncated INTEGER NOT NULL,
                PRIMARY KEY (arm, sample_id))""")
            saved = db.execute("SELECT manifest FROM run WHERE id = 1").fetchone()
            expected = json.dumps(manifest, sort_keys=True)
            if saved is None and db.execute("SELECT 1 FROM predictions LIMIT 1").fetchone() is None:
                db.execute("INSERT INTO run VALUES (1, ?)", (expected,))
            elif saved != (expected,):
                raise ValueError("Checkpoint manifest differs. Use another output directory")
    except BaseException:
        db.close()
        raise
    return db


def commit_predictions(db: sqlite3.Connection, predictions: list[tuple]) -> None:
    with db:
        db.executemany("INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?)", predictions)


def score_pair(predict, original: list[int], swapped: list[int]) -> np.ndarray:
    values = np.asarray(predict([original, swapped]), dtype=np.float64)
    per_sample_log_loss(np.array([0, 0]), values)  # Validate both rows before averaging.
    return (values[0] + values[1, SWAP]) / 2


def check_padding(predict, short: list[int], long: list[int]) -> None:
    if len(short) == len(long):
        raise ValueError("Padding check needs inputs with different lengths")
    np.testing.assert_allclose(predict([short, long]), np.vstack([predict([short]), predict([long])]),
                               atol=0.005, rtol=0.01)


def choose_global(losses: dict[str, float]) -> str:
    winner = min(GLOBAL_ARMS, key=losses.__getitem__)
    return winner if losses[winner] < losses["original"] else "original"


def comparisons(labels, is_long, routes, probabilities, *, seed: int, same_global: bool) -> dict:
    losses = {arm: per_sample_log_loss(labels, values) for arm, values in probabilities.items()}
    pairs = [("global", "original")] if "global" in losses else []
    if "routed" in losses:
        pairs.extend([("routed", "global"), ("routed", "original")])
    result = {}
    for arm, baseline in pairs:
        if arm == "global" and same_global:
            continue
        delta = losses[arm] - losses[baseline]
        # Each sampled Prompt group has exactly one row, so resampling rows resamples groups.
        lo, hi, mean = bootstrap_mean_ci(delta, n_boot=10_000, seed=seed)
        masks = {"true_tie": labels == 2, "long_answers": is_long}
        masks.update({f"route_{name}": routes == name for name in TOPICS})
        result[f"{arm}_minus_{baseline}"] = {
            "delta": mean, "ci95": [lo, hi], "confirmed_improvement": hi < 0,
            "mean_absolute_probability_change": float(np.abs(probabilities[arm] - probabilities[baseline]).mean()),
            "subsets": {name: {"rows": int(mask.sum()), "delta": float(delta[mask].mean()) if mask.any() else None}
                        for name, mask in masks.items()},
        }
    return result


def summarize(db, manifest: dict, frame: pd.DataFrame, *, global_name: str | None) -> dict:
    stage = manifest["stage"]
    labels = frame["label"].to_numpy()
    sample_ids = manifest["sample_ids"]
    probabilities = {}
    stats = {}
    for arm in manifest["arms"]:
        predictions = db.execute(
            "SELECT sample_id, probs, elapsed, token_count, truncated FROM predictions WHERE arm = ?", (arm,),
        ).fetchall()
        indexed = {row[0]: row[1:] for row in predictions}
        if indexed.keys() != set(sample_ids):
            raise ValueError(f"Incomplete or unexpected sample IDs for {arm}")
        ordered = [indexed[sample_id] for sample_id in sample_ids]
        values = np.array([json.loads(row[0]) for row in ordered])
        probabilities[arm] = values
        stats[arm] = {
            "log_loss": float(per_sample_log_loss(labels, values).mean()),
            "mean_tie_probability": float(values[:, 2].mean()),
            "inference_seconds": sum(row[1] for row in ordered),
            "mean_max_pair_tokens": float(np.mean([row[2] for row in ordered])),
            "truncated_rows": sum(row[3] for row in ordered),
        }
    report = {
        "stage": stage, "rows": len(frame), "arms": stats, "protocol_sha256": fingerprint(manifest["protocol"]),
        "release_full_f0_log_loss": RELEASE_F0_LOG_LOSS, "baseline": "reconstructed",
        "route_counts": dict(Counter(manifest["routes"])), "global_template": global_name,
        "routing_evaluated": "routed" in stats,
    }
    if stage == "screen":
        report["global_template"] = choose_global({arm: stats[arm]["log_loss"] for arm in GLOBAL_ARMS})
    if stage == "confirm":
        results = comparisons(labels, frame["long"].to_numpy(), np.array(manifest["routes"]), probabilities,
                              seed=manifest["protocol"]["design"]["seed"], same_global=global_name == "original")
        report["comparisons"] = results
        selected = "original"
        if results.get("global_minus_original", {}).get("confirmed_improvement"):
            selected = "global"
        if ("routed" in stats and results["routed_minus_global"]["confirmed_improvement"]
                and results["routed_minus_original"]["confirmed_improvement"]):
            selected = "routed"
        report["selected_arm"] = selected
    return report


def write_summary(path: Path, report: dict) -> None:
    lines = [f"# Qwen R {report['stage']} results", "", f"Prompt groups evaluated: {report['rows']}.",
             "The original-template row uses the reconstructed inference entry point.", "",
             "| Arm | Log loss | Mean tie probability | Inference seconds |",
             "| --- | ---: | ---: | ---: |"]
    for arm, stats in report["arms"].items():
        lines.append(f"| {arm} | {stats['log_loss']:.6f} | {stats['mean_tie_probability']:.4f} "
                     f"| {stats['inference_seconds']:.1f} |")
    if report.get("comparisons"):
        lines.extend(["", "| Paired comparison | Δ log loss | 95% interval |",
                      "| --- | ---: | ---: |"])
        for name, item in report["comparisons"].items():
            lower, upper = item["ci95"]
            lines.append(f"| {name} | {item['delta']:+.6f} | [{lower:+.6f}, {upper:+.6f}] |")
    if "selected_arm" in report:
        lines.extend(["", f"Selected arm: **{report['selected_arm']}**."])
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def runner_protocol(args, design: dict, router_sha: str | None) -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available in this runtime")
    modules = (data, development, llm_f0, metrics, qwen_prompt_router, qwen_r_model, splits)
    source_paths = [Path(__file__), *(Path(module.__file__) for module in modules)]
    packages = ("torch", "transformers", "tokenizers", "peft", "bitsandbytes", "accelerate",
                "safetensors", "huggingface-hub", "numpy", "pandas", "scikit-learn", "scipy")
    if args.model_snapshot:
        verify_snapshot(args.model_snapshot)
    return {
        "design": design, "training_csv_sha256": F0_CSV_SHA256, "split_sha256": sha256(args.split_config),
        "base_model": MODEL_ID, "base_revision": MODEL_REVISION, "base_sha256": SNAPSHOT_SHA256,
        "adapter": verify_adapter(args.adapter_dir), "router_sha256": router_sha,
        "source_sha256": {path.name: sha256(path) for path in source_paths},
        "runtime": {name: version(name) for name in packages},
        "python": platform.python_version(), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "dtype": "fp16", "quantization": "nf4_double", "padding": "right", "comparison_tokenizer": None,
        "pair_batch_size": args.pair_batch_size,
    }


def run_stage(args, design: dict, validation: pd.DataFrame) -> None:
    output = args.output
    stage = args.command
    router_path = output / "router.joblib"
    router = None
    if not args.without_router:
        router = joblib.load(router_path)
        if router["design_sha256"] != fingerprint(design) or router["split_sha256"] != sha256(args.split_config):
            raise ValueError("Router was fitted under another design or split")
    protocol = runner_protocol(args, design, sha256(router_path) if router else None)
    frame = cohorts(validation, design["seed"], design["long_answer_chars"])[stage]
    routes = np.full(len(frame), "general", dtype=object)
    use_router = router is not None and router["audit"]["passed"]
    if use_router:
        routes = route(router["model"], frame["prompt"], design["routing"], router["enabled"])
    arms = GLOBAL_ARMS
    global_name = None
    if stage != "smoke":
        smoke = json.loads((output / "smoke.json").read_text(encoding="utf-8"))
        if smoke["stage"] != "smoke" or smoke["protocol_sha256"] != fingerprint(protocol):
            raise ValueError("Complete the smoke stage using the same protocol first")
    if stage == "confirm":
        screen = json.loads((output / "screen.json").read_text(encoding="utf-8"))
        if screen["stage"] != "screen" or screen["protocol_sha256"] != fingerprint(protocol):
            raise ValueError("Complete screening using the same protocol first")
        global_name = choose_global({arm: screen["arms"][arm]["log_loss"] for arm in GLOBAL_ARMS})
        arms = ("original", "global")
    if use_router:
        arms = (*arms, "routed")
    manifest = {
        "format": CHECKPOINT_FORMAT, "stage": stage, "protocol": protocol,
        "sample_ids": frame[ID_COLUMN].tolist(), "arms": list(arms), "routes": routes.tolist(),
        "global_template": global_name,
    }
    with closing(open_checkpoint(output / f"{stage}.sqlite3", manifest, resume=args.resume)) as db:
        completed = set(db.execute("SELECT arm, sample_id FROM predictions"))
        jobs = [(arm, int(row.id), row, name) for row, name in zip(frame.itertuples(), routes, strict=True)
                for arm in arms if (arm, int(row.id)) not in completed]
        if stage == "screen":
            jobs.sort(key=lambda job: job[0] == "routed")
        if jobs:
            tokenizer, predict = load_qwen_r(args.adapter_dir, args.model_snapshot)
            encoder = PreferenceEncoder(tokenizer, None, design["max_tokens"], rubrics=design["rubrics"].values())
            if stage == "smoke":
                texts = ["Test.", "A longer input for the padding check."]
                tokens = [encoder.tokenize([(text, "Answer A", "Answer B")]) for text in texts]
                check_padding(predict, *tokens)
            pair_predict = predict
            if args.pair_batch_size == 1:
                def pair_predict(inputs):
                    return np.vstack([predict([tokens]) for tokens in inputs])
            pending = []
            current_id = None
            fallback = global_name
            for arm, sample_id, row, topic in jobs[:args.max_items_this_run]:
                if stage == "screen" and arm == "routed" and fallback is None:
                    commit_predictions(db, pending)
                    pending.clear()
                    global_report = summarize(db, {**manifest, "arms": GLOBAL_ARMS}, frame, global_name=None)
                    fallback = global_report["global_template"]
                if sample_id != current_id:
                    retained, truncated = encoder.retain_turns(row.prompt, row.response_a, row.response_b)
                    current_id = sample_id
                template = arm
                if arm == "global" or (arm == "routed" and topic == "general"):
                    template = fallback or "requirements"
                elif arm == "routed":
                    template = topic
                rubric = design["rubrics"][template]
                original = encoder.tokenize(retained, rubric=rubric)
                swapped = encoder.tokenize(retained, rubric=rubric, swap=True)
                started = time.perf_counter()
                values = score_pair(pair_predict, original, swapped)
                pending.append((arm, sample_id, json.dumps(values.tolist()), time.perf_counter() - started,
                                max(len(original), len(swapped)), int(truncated)))
                if len(pending) == args.checkpoint_every:
                    commit_predictions(db, pending)
                    pending.clear()
            commit_predictions(db, pending)
        count = db.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        target = len(frame) * len(arms)
        print(f"{stage}: {count}/{target} completed prediction pairs", flush=True)
        if count == target:
            report = summarize(db, manifest, frame, global_name=global_name)
            write_json(output / f"{stage}.json", report)
            write_summary(output / f"{stage}.md", report)


def positive_int(text: str) -> int:
    result = int(text)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit-router", "smoke", "screen", "confirm"))
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split-config", type=Path, default=ROOT / "configs/ml_v1.json")
    parser.add_argument("--design", type=Path, default=ROOT / "configs/qwen_r_prompt_routing.json")
    parser.add_argument("--annotations", type=Path, help="Edited annotation CSV for fit-router")
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--model-snapshot", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--without-router", action="store_true", help="Explicitly run the global-only controls")
    parser.add_argument("--checkpoint-every", type=positive_int, default=32)
    parser.add_argument("--max-items-this-run", type=positive_int, default=512)
    parser.add_argument("--pair-batch-size", type=int, choices=(1, 2), default=2)
    args = parser.parse_args(argv)
    if args.command in {"smoke", "screen", "confirm"} and args.adapter_dir is None:
        parser.error("GPU stages require --adapter-dir")
    args.output.mkdir(parents=True, exist_ok=True)
    design = json.loads(args.design.read_text(encoding="utf-8"))
    training, validation = verified_f0(args.train_csv, args.split_config)
    if args.command == "prepare":
        labels = args.output / "annotations.csv"
        if labels.exists():
            raise ValueError("annotations.csv already exists. Preserve it or use another output directory")
        annotation_candidates(training, design["seed"]).to_csv(labels, index=False, encoding="utf-8-sig")
        write_json(args.output / "cohorts.json", {
            key: rows[ID_COLUMN].tolist() for key, rows in cohorts(validation, design["seed"],
                                                                  design["long_answer_chars"]).items()
        })
    elif args.command == "fit-router":
        candidates = annotation_candidates(training, design["seed"])
        annotations = pd.read_csv(args.annotations or args.output / "annotations.csv", keep_default_na=False)
        trained = fit_router(annotations, candidates, design["routing"])
        trained.update(design_sha256=fingerprint(design), split_sha256=sha256(args.split_config))
        temporary = args.output / "router.joblib.tmp"
        joblib.dump(trained, temporary, compress=3)
        temporary.replace(args.output / "router.joblib")
        write_json(args.output / "router_audit.json", trained["audit"])
        print(json.dumps(trained["audit"], indent=2))
    else:
        run_stage(args, design, validation)


if __name__ == "__main__":
    main()
