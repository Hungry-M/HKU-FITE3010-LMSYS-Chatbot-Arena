"""Freeze, score, and compare the four F0 evidence-review policies."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from importlib.metadata import version
import json
from pathlib import Path
import platform
import sqlite3
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from arena.data import LABEL_COLUMNS, PROMPT_COLUMNS, canonicalize_prompt
from arena.field_tfidf import FieldTfidf
from arena.metrics import bootstrap_mean_ci, per_sample_log_loss
from arena.preference_agent import answer_orders_disagree, order_mean
from arena.qwen_prompt_experiment import fingerprint, verified_f0, write_json
from arena.qwen_prompt_router import TOPICS, annotation_candidates, fit_router, grouped_order, prompt_text
from arena.qwen_r_model import MODEL_REVISION, SNAPSHOT_SHA256, load_qwen_r, sha256, verify_adapter, verify_snapshot
from arena.qwen_reread import FastTokenizer
from arena.react_review import inspect_constraints, prepare_inputs

PROFILE = ROOT / "configs/preference_agent.json"
DESIGN = ROOT / "configs/qwen_r_prompt_routing.json"
SPLIT = ROOT / "configs/ml_v1.json"
HISTORY = ROOT / "artifacts/qwen-routing"
SEED = 42
NATURAL = 1024
ACTIONS = ("json", "list", "literal", "reread")
PRIMARY = ("original", "routed", "react", "react_routed")
REFERENCES = ("prior", "lightgbm_e1", "tfidf_word_char")
SOURCE_FILES = [Path(__file__), *(ROOT / f"src/arena/{name}.py" for name in (
    "react_review", "preference_agent", "qwen_reread", "qwen_r_model", "llm_f0",
    "qwen_prompt_router", "metrics", "data", "development", "splits",
))]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_hashes():
    return {p.name: sha256(p) for p in SOURCE_FILES}


def load_data(train_path):
    return verified_f0(train_path, SPLIT)


def freeze(args):
    fit, valid = load_data(args.train)
    rubrics = read_json(PROFILE)["rubrics"]
    design = read_json(DESIGN)
    annotations = pd.read_csv(HISTORY / "annotations.reviewed.csv", keep_default_na=False)
    router = fit_router(annotations, annotation_candidates(fit, SEED), design["routing"])
    clf = router["model"]
    audit = annotations.loc[annotations.partition.eq("audit")]
    predicted = clf.predict(audit.prompt.map(prompt_text))
    truth = audit.topic.to_numpy()
    specialized = predicted != "general"
    audit_metrics = {
        "rows": len(audit), "correct": int((predicted == truth).sum()),
        "accuracy": float((predicted == truth).mean()),
        "specialized": int(specialized.sum()),
        "specialized_correct": int((predicted[specialized] == truth[specialized]).sum()),
        "macro_f1": float(f1_score(truth, predicted, labels=TOPICS, average="macro", zero_division=0)),
        "classes": TOPICS, "confusion_matrix": confusion_matrix(truth, predicted, labels=TOPICS).tolist(),
        "fit": router["audit"]["training_topics"],
    }
    prior_cohorts = read_json(HISTORY / "cohorts.json")
    historical = set(pd.read_csv(HISTORY / "history/qwen-f0-review-1024-ids.csv").id)
    historical.update(read_json(HISTORY / "kaggle-confirm/confirm-lock.json")["sample_ids"])
    historical.update(read_json(HISTORY / "review-confirm/policy-lock.json")["ids"])
    historical.update(read_json(HISTORY / "reread-design.json")["sample_ids"])
    historical.update(i for ids in prior_cohorts.values() for i in ids)
    indexed = valid.set_index("id", verify_integrity=True)
    excluded = set(indexed.loc[sorted(historical), "prompt"].map(canonicalize_prompt))
    order = grouped_order(valid, SEED)
    fresh = order.loc[~order.group.isin(excluded)].reset_index(drop=True)
    if len(fresh) < NATURAL + 32:
        raise ValueError("Too few fresh F0 question groups")
    natural = fresh.iloc[:NATURAL].copy()
    smoke_pool = fresh.iloc[NATURAL:NATURAL + 96].copy()
    special = smoke_pool.apply(
        lambda row: bool(inspect_constraints(row)) or len(str(row.response_a)) + len(str(row.response_b)) > 7_000,
        axis=1,
    )
    smoke = pd.concat([smoke_pool.loc[special].head(16), smoke_pool.loc[~special]]).head(32).copy()
    remaining = fresh.iloc[NATURAL:]
    pool = remaining.loc[~remaining.id.isin(smoke.id)].copy()
    for frame in (natural, smoke, pool):
        frame["topic"] = clf.predict(frame.prompt.map(prompt_text))
    if not natural.topic.ne("general").any():
        raise ValueError("The frozen router never selected a specialized rubric")
    if sha256(args.snapshot / "tokenizer.json") != SNAPSHOT_SHA256["tokenizer.json"]:
        raise ValueError("The diagnostic selection requires the pinned Qwen tokenizer")
    tokenizer = FastTokenizer(args.snapshot)
    diagnostic = []
    counts = Counter()
    for row in pool.itertuples():
        observation = inspect_constraints(row)
        if observation:
            action = observation.action
        elif counts["reread"] < 32 and max(len(str(row.response_a)), len(str(row.response_b))) >= 1500:
            _, details = prepare_inputs(tokenizer, row, rubrics, design["max_tokens"])
            action = details["action"]
        else:
            continue
        if action in ACTIONS and counts[action] < 32:
            diagnostic.append({"id": int(row.id), "topic": row.topic, "selected_action": action})
            counts[action] += 1
        if all(counts[action] == 32 for action in ACTIONS):
            break
    cohort = lambda frame: frame.loc[:, ["id", "topic"]].to_dict("records")
    lock = {
        "protocol": "react-f0-v1", "seed": SEED, "weights": MODEL_REVISION,
        "train_sha256": sha256(args.train), "split_sha256": sha256(SPLIT),
        "annotations_sha256": sha256(HISTORY / "annotations.reviewed.csv"),
        "rubrics": rubrics, "source": source_hashes(), "max_tokens": design["max_tokens"],
        "excluded_historical_groups": len(excluded), "router_audit": audit_metrics,
        "natural": cohort(natural), "diagnostic": diagnostic, "smoke": cohort(smoke),
    }
    lock_path = args.out / "lock.json"
    if lock_path.is_file() and fingerprint(read_json(lock_path)) != fingerprint(lock):
        raise ValueError("A different experiment is already locked in this output directory")
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(lock_path, lock)
    print(json.dumps({"natural": len(natural), "diagnostic": counts, "routes": Counter(natural.topic),
                      "audit": audit_metrics}, sort_keys=True))


def get_lock(args, *, check_source=True):
    lock = read_json(args.out / "lock.json")
    if lock["train_sha256"] != sha256(args.train) or lock["split_sha256"] != sha256(SPLIT):
        raise ValueError("Data or F0 split differs from the frozen experiment")
    if check_source and lock["source"] != source_hashes():
        raise ValueError("Scoring implementation differs from the frozen experiment")
    return lock


def selected(valid, lock, parts):
    rows = [record for part in parts for record in lock[part]]
    ids = [record["id"] for record in rows]
    frame = valid.set_index("id", verify_integrity=True).loc[ids].reset_index()
    frame["topic"] = [record["topic"] for record in rows]
    if not frame.id.is_unique or frame.prompt.map(canonicalize_prompt).duplicated().any():
        raise ValueError("The frozen cohorts contain a repeated ID or question group")
    return frame


def metrics(labels, probabilities):
    losses = per_sample_log_loss(labels, probabilities)
    return {"log_loss": float(losses.mean()),
            "tie_log_loss": float(losses[labels == 2].mean()) if (labels == 2).any() else None}


def cpu_receipt():
    return {"platform": platform.platform(), "python": platform.python_version(),
            "packages": {name: version(name) for name in
                         ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")}}


def audit_inputs(args):
    lock = get_lock(args)
    if sha256(args.snapshot / "tokenizer.json") != SNAPSHOT_SHA256["tokenizer.json"]:
        raise ValueError("The input audit requires the pinned Qwen tokenizer")
    _, valid = load_data(args.train)
    tokenizer = FastTokenizer(args.snapshot)
    audit = {}
    for part in ("natural", "diagnostic", "smoke"):
        rows = selected(valid, lock, (part,))
        actions = Counter()
        max_length = 0
        examples = []
        for row in rows.itertuples():
            pairs, evidence = prepare_inputs(tokenizer, row, lock["rubrics"], lock["max_tokens"])
            if tuple(map(len, pairs["react"])) != tuple(map(len, pairs["placebo"])):
                raise ValueError(f"Evidence and control length differ for {row.id}")
            max_length = max(max_length, *(len(ids) for pair in pairs.values() for ids in pair))
            if max_length > lock["max_tokens"]:
                raise ValueError(f"An input exceeds the shared token limit: {row.id}")
            actions[evidence["action"]] += 1
            sides = evidence.get("sides")
            if sides and sides[0] != sides[1] and len(examples) < 12:
                examples.append({"id": row.id, "topic": row.topic, "label": int(row.label), **evidence})
        audit[part] = {"rows": len(rows), "available_actions": actions, "max_tokens_observed": max_length,
                       "ties": int(rows.label.eq(2).sum()), "examples": examples}
    write_json(args.out / "input-audit.json", audit)
    print(json.dumps(audit, indent=2))


def reference(args):
    from scipy.sparse import hstack

    from arena.text_features import pair_features
    from scripts.run_ml_development import build_development_logistic, logistic_convergence
    from scripts.train_lgbm_baseline import build_lgbm_classifier

    lock = get_lock(args)
    fit, valid = load_data(args.train)
    rows = selected(valid, lock, ("natural", "diagnostic"))
    labels = fit.label.to_numpy()
    scores = {"prior": np.tile(np.bincount(labels, minlength=3) / len(labels), (len(rows), 1))}
    clock = perf_counter()
    fit_features, names = pair_features(*(fit[name] for name in PROMPT_COLUMNS))
    eval_features, eval_names = pair_features(*(rows[name] for name in PROMPT_COLUMNS))
    if names != eval_names or len(names) != 80:
        raise ValueError("Expected the fixed 80-feature E1 schema")
    tree = build_lgbm_classifier(trees=500, seed=SEED).fit(fit_features, labels)
    scores["lightgbm_e1"] = tree.predict_proba(eval_features)
    print(f"E1 LightGBM scored {len(rows)} examples in {perf_counter() - clock:.1f}s", flush=True)
    clock = perf_counter()
    words, chars = FieldTfidf(), FieldTfidf()
    chars.vectorizer.set_params(analyzer="char", ngram_range=(3, 5), max_features=20_000)
    x_fit = hstack([words.fit_transform(fit), chars.fit_transform(fit)], format="csr", dtype=np.float32)
    x_eval = hstack([words.transform(rows), chars.transform(rows)], format="csr", dtype=np.float32)
    linear = build_development_logistic(0.1, SEED).fit(x_fit, labels)
    scores["tfidf_word_char"] = linear.predict_proba(x_eval)
    print(f"TF-IDF scored {len(rows)} examples in {perf_counter() - clock:.1f}s", flush=True)
    if not np.array_equal(tree.classes_, (0, 1, 2)) or not np.array_equal(linear.classes_, tree.classes_):
        raise ValueError("Reference model class order differs from A/B/tie")
    report = {"environment": cpu_receipt(), "train_rows": len(fit),
              "logistic": logistic_convergence(linear), "lock": fingerprint(lock), "scores": {}}
    for part in ("natural", "diagnostic"):
        mask = rows.id.isin({record["id"] for record in lock[part]}).to_numpy()
        report["scores"][part] = {name: metrics(rows.label.to_numpy()[mask], p[mask])
                                  for name, p in scores.items()}
    out = pd.concat([pd.DataFrame({"id": rows.id, "arm": name, **dict(zip(LABEL_COLUMNS, p.T))})
                     for name, p in scores.items()], ignore_index=True)
    out.to_csv(args.out / "reference-probabilities.csv", index=False)
    write_json(args.out / "reference.json", report)
    print(json.dumps(report["scores"], indent=2))


def open_db(path, manifest):
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS run (manifest TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS scores (stage TEXT, id INTEGER, payload TEXT NOT NULL,"
                       " PRIMARY KEY (stage,id))")
            saved = db.execute("SELECT manifest FROM run").fetchall()
            value = json.dumps(manifest, sort_keys=True)
            if not saved:
                db.execute("INSERT INTO run VALUES (?)", (value,))
            elif saved != [(value,)]:
                raise ValueError("Checkpoint runtime, shard count, or experiment lock differs")
    except BaseException:
        db.close()
        raise
    return db


def read_stage(path, stage):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError(f"Invalid SQLite checkpoint: {path}")
        manifest = json.loads(db.execute("SELECT manifest FROM run").fetchone()[0])
        return manifest, {i: json.loads(p) for i, p in db.execute(
            "SELECT id,payload FROM scores WHERE stage=?", (stage,))}


def collect(output, shards, stage, ids, lock_hash):
    merged = {}
    common = None
    for shard in range(shards):
        path = output / f"qwen-{shard}.sqlite3"
        manifest, values = read_stage(path, stage)
        if manifest["lock"] != lock_hash or manifest["shards"] != shards or manifest.pop("shard") != shard:
            raise ValueError("Checkpoint does not match the experiment")
        if common is None:
            common = manifest
        if manifest != common or set(values) != set(ids[shard::shards]):
            raise ValueError(f"{stage} is incomplete or does not use the common runtime")
        merged.update(values)
    return common, merged


def random_ids(lock, first):
    generator = np.random.default_rng(lock["seed"])
    chosen = set()
    for part in ("natural", "diagnostic"):
        ids = [row["id"] for row in lock[part]]
        count = sum(first[i]["disagreed"] for i in ids)
        chosen.update(map(int, generator.choice(ids, count, replace=False)))
    return chosen


def pair_predictions(pairs, predict, names):
    cache = {}
    results = {}
    for name in names:
        pair = pairs[name]
        key = tuple(tuple(ids) for ids in pair)
        if key not in cache:
            start = perf_counter()
            raw = np.asarray(predict(pair), dtype=float)
            elapsed = perf_counter() - start
            per_sample_log_loss(np.zeros(2, dtype=int), raw)
            cache[key] = {"raw": raw.tolist(), "tokens": list(map(len, pair)), "seconds": elapsed}
        results[name] = cache[key]
    return results


def run(args):
    import torch

    lock = get_lock(args)
    verify_snapshot(args.snapshot)
    adapter = verify_adapter(args.adapter)
    _, valid = load_data(args.train)
    rows = selected(valid, lock, ("smoke",) if args.phase == "smoke" else ("natural", "diagnostic"))
    if not torch.cuda.is_available():
        raise RuntimeError("The Qwen experiment requires CUDA")
    if args.phase in ("smoke", "all") and args.shards != 1:
        raise ValueError("Use the first and review phases separately for sharded execution")
    manifest = {
        "lock": fingerprint(lock), "adapter": adapter, "shards": args.shards, "shard": args.shard,
        "environment": {**cpu_receipt(), "gpu": torch.cuda.get_device_name(0),
                        "cuda": torch.version.cuda,
                        "model_packages": {name: version(name) for name in
                                           ("torch", "transformers", "bitsandbytes", "peft", "accelerate",
                                            "tokenizers", "safetensors")}},
    }
    path = args.out / ("smoke.sqlite3" if args.phase == "smoke" else f"qwen-{args.shard}.sqlite3")
    ids = rows.id.tolist()
    subset = rows.iloc[args.shard::args.shards]
    if args.phase == "smoke":
        subset = subset.assign(length=subset.response_a.str.len() + subset.response_b.str.len()).sort_values(
            "length", ascending=False)
    tokenizer, predict = load_qwen_r(args.adapter, args.snapshot)
    with closing(open_db(path, manifest)) as db:
        stages = ("first", "review") if args.phase == "all" else (args.phase,)
        for stage in stages:
            first = {}
            random = set()
            if stage == "review":
                common, first = collect(args.out, args.shards, "first", ids, manifest["lock"])
                if common != {k: v for k, v in manifest.items() if k != "shard"}:
                    raise ValueError("First pass and review must use the same environment")
                random = random_ids(lock, first)
            completed = {i for (i,) in db.execute("SELECT id FROM scores WHERE stage=?", (stage,))}
            eligible = subset if stage != "review" else subset.loc[
                subset.id.map(lambda i: first[i]["disagreed"] or i in random)]
            pending = eligible.loc[~eligible.id.isin(completed)]
            if args.limit is not None:
                pending = pending.head(args.limit)
            for number, row in enumerate(pending.itertuples(), 1):
                start = perf_counter()
                pairs, evidence = prepare_inputs(tokenizer, row, lock["rubrics"], lock["max_tokens"])
                seconds = perf_counter() - start
                if stage in ("first", "smoke"):
                    names = ("original", "routed") if stage == "first" else tuple(pairs)
                else:
                    names = ("generic", "tailored", "react", "react_routed", "placebo") if first[
                        row.id]["disagreed"] else ("generic",)
                results = pair_predictions(pairs, predict, names)
                payload = {"scores": results, "evidence": evidence, "input_seconds": seconds}
                if stage in ("first", "smoke"):
                    payload["disagreed"] = bool(answer_orders_disagree(
                        np.asarray(results["original"]["raw"])))
                with db:
                    db.execute("INSERT INTO scores VALUES (?,?,?)",
                               (stage, row.id, json.dumps(payload, allow_nan=False)))
                if number % 32 == 0 or number == len(pending):
                    print(f"{stage} shard {args.shard}: {len(completed) + number}/{len(eligible)}",
                          flush=True)
    if args.phase == "smoke":
        write_json(args.out / "smoke-environment.json", manifest)
        print("Smoke finished", flush=True)


def summarize(args):
    lock = get_lock(args)
    _, valid = load_data(args.train)
    rows = selected(valid, lock, ("natural", "diagnostic"))
    ids = rows.id.tolist()
    key = fingerprint(lock)
    environment, first = collect(args.out, args.shards, "first", ids, key)
    random = random_ids(lock, first)
    expected = {i for i in ids if first[i]["disagreed"] or i in random}
    review = {}
    for shard in range(args.shards):
        manifest, values = read_stage(args.out / f"qwen-{shard}.sqlite3", "review")
        if (manifest != {**environment, "shard": shard}
                or set(values) != (expected & set(ids[shard::args.shards]))):
            raise ValueError("Review checkpoints are incomplete or from a different runtime")
        review.update(values)

    refs = pd.read_csv(args.out / "reference-probabilities.csv")
    reference_receipt = read_json(args.out / "reference.json")
    if reference_receipt["lock"] != key or set(refs.arm) != set(REFERENCES):
        raise ValueError("Reference predictions do not match the committed cohort")
    references = {}
    for arm in REFERENCES:
        indexed = refs.loc[refs.arm.eq(arm)].set_index("id", verify_integrity=True)
        if set(indexed.index) != set(ids):
            raise ValueError(f"Reference model {arm} does not cover every locked ID")
        references[arm] = indexed.loc[ids, list(LABEL_COLUMNS)].to_numpy()

    def distribution(entry):
        return order_mean(np.asarray(entry["raw"]))

    rows_out, audit, cost_rows = [], [], []
    for row in rows.itertuples():
        in_first = first[row.id]
        is_disagreement = in_first["disagreed"]
        first_scores = in_first["scores"]
        base, routed = (distribution(first_scores[arm]) for arm in ("original", "routed"))
        passes = {"original": [first_scores["original"]], "routed": [first_scores["routed"]]}
        review_scores = review.get(row.id, {}).get("scores", {})
        scores = {"original": base, "routed": routed}
        for arm, rubric, initial, enabled in (
            ("react", "react", "original", is_disagreement),
            ("react_routed", "react_routed", "routed", is_disagreement),
            ("generic", "generic", "original", is_disagreement),
            ("placebo", "placebo", "original", is_disagreement),
            ("random_generic", "generic", "original", row.id in random),
        ):
            prob = scores[initial]
            passes[arm] = passes[initial].copy()
            if enabled:
                prob = (prob + distribution(review_scores[rubric])) / 2
                passes[arm].append(review_scores[rubric])
            scores[arm] = prob
        evidence = in_first["evidence"]
        if row.id in review and evidence != review[row.id]["evidence"]:
            raise ValueError("First pass and review prepared different evidence")
        cost_rows.extend({
            "id": row.id, "arm": arm, "model_pairs": len(entries),
            "tokens": sum(sum(entry["tokens"]) for entry in entries),
            "forward_seconds": sum(entry["seconds"] for entry in entries),
        } for arm, entries in passes.items())
        rows_out.extend({"id": row.id, "arm": arm, **dict(zip(LABEL_COLUMNS, p))}
                        for arm, p in scores.items())
        audit.append({"id": row.id, "topic": row.topic, "disagreed": is_disagreement,
                      "random_review": row.id in random, "evidence": evidence,
                      "input_preparation_seconds": in_first["input_seconds"]})

    predictions = pd.DataFrame(rows_out)
    predictions = pd.concat([predictions, refs], ignore_index=True)
    report = {"lock": key, "qwen_environment": environment["environment"],
              "reference_environment": reference_receipt["environment"], "router": lock["router_audit"],
              "cohorts": {}}
    for part in ("natural", "diagnostic"):
        part_ids = [item["id"] for item in lock[part]]
        labels = rows.set_index("id").loc[part_ids, "label"].to_numpy()
        by_arm = {arm: frame.set_index("id").loc[part_ids, list(LABEL_COLUMNS)].to_numpy()
                  for arm, frame in predictions.groupby("arm")}
        losses = {arm: per_sample_log_loss(labels, p) for arm, p in by_arm.items()}
        comparisons = {}
        for left, right in [
            *((arm, "original") for arm in [*PRIMARY[1:], *REFERENCES]),
            ("react_routed", "react"), ("react_routed", "routed"), ("react", "generic"),
            ("react", "placebo"), ("generic", "random_generic"),
        ]:
            lo, hi, delta = bootstrap_mean_ci(losses[left] - losses[right], n_boot=10_000, seed=SEED)
            comparisons[f"{left}_vs_{right}"] = {"delta": delta, "ci95": [lo, hi]}
        cost = pd.DataFrame(cost_rows)
        cost = cost.loc[cost.id.isin(part_ids)].groupby("arm")[
            ["model_pairs", "tokens", "forward_seconds"]].sum().to_dict("index")
        actions = Counter(first[i]["evidence"]["action"] for i in part_ids if first[i]["disagreed"])
        report["cohorts"][part] = {
            "rows": len(part_ids), "reviewed": sum(actions.values()), "review_actions": actions,
            "available_actions": Counter(first[i]["evidence"]["action"] for i in part_ids),
            "routes": Counter(item["topic"] for item in lock[part]),
            "scores": {arm: metrics(labels, p) for arm, p in by_arm.items()},
            "comparisons": comparisons, "forward_cost": cost,
        }
    predictions.to_csv(args.out / "probabilities.csv", index=False)
    write_json(args.out / "audit.json", audit)
    write_json(args.out / "results.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "audit", "reference", "smoke", "first", "review", "all",
                                          "summarize"))
    parser.add_argument("--train", type=Path, default=ROOT / "data/raw/train.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/react-f0")
    parser.add_argument("--snapshot", type=Path, default=ROOT / "artifacts/models/qwen-base-xet")
    parser.add_argument("--adapter", type=Path, default=ROOT / "artifacts/models/qwen-r")
    parser.add_argument("--shards", type=int, choices=(1, 2), default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards or (args.limit is not None and args.limit < 1):
        parser.error("Invalid shard index or row limit")
    if args.phase == "all" and args.limit is not None:
        parser.error("Use first or review for a limited checkpoint segment")
    if args.phase == "summarize":
        summarize(args)
    elif args.phase == "prepare":
        freeze(args)
    elif args.phase == "audit":
        audit_inputs(args)
    elif args.phase == "reference":
        reference(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
