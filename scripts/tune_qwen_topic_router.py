"""Select an abstaining topic router and freeze it before its independent audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.data import canonicalize_prompt
from arena.qwen_prompt_experiment import verified_f0, write_json
from arena.qwen_prompt_router import TOPICS, annotation_candidates, fit_router, grouped_order, prompt_text, route
from arena.qwen_r_model import sha256

GRID = [(p, margin) for p in (0.35, 0.40, 0.45, 0.50, 0.55) for margin in (0.05, 0.10, 0.15)]
AUDIT_ROWS = 100


def routing_metrics(decisions, labels):
    accepted = decisions != "general"
    routed = int(accepted.sum())
    correct = int((accepted & (decisions == np.asarray(labels))).sum())
    return {"rows": len(decisions), "routed": routed, "correct": correct,
            "coverage": routed / len(decisions), "precision": correct / routed if routed else None}


def select(fit, model, enabled, seed, precision_floor):
    groups = fit.prompt.map(canonicalize_prompt)
    answers = {key: np.full(len(fit), None, dtype=object) for key in GRID}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    for train, validation in cv.split(fit, y=fit.topic, groups=groups):
        fold_model = clone(model).fit(fit.prompt.iloc[train].map(prompt_text), fit.topic.iloc[train])
        for (p, margin), decisions in answers.items():
            thresholds = {"min_probability": p, "min_margin": margin}
            decisions[validation] = route(fold_model, fit.prompt.iloc[validation], thresholds, enabled)

    scores = [{"min_probability": p, "min_margin": margin, **routing_metrics(v, fit.topic)}
              for (p, margin), v in answers.items()]
    eligible = [item for item in scores if item["precision"] is not None and item["precision"] >= precision_floor]
    winner = max(eligible, key=lambda score: (score["routed"], score["precision"],
                                              score["min_probability"], score["min_margin"]), default=None)
    return scores, winner


def audit_rows(training, candidates, seed):
    order = grouped_order(training, seed)
    excluded = set(candidates.prompt.map(canonicalize_prompt))
    eligible = order.loc[~order.group.isin(excluded)].copy()
    eligible["draw"] = eligible.group.map(
        lambda group: hashlib.sha256(("preference-topic-audit-v2\0" + group).encode()).hexdigest()
    )
    rows = eligible.sort_values("draw").head(AUDIT_ROWS)
    if len(rows) != AUDIT_ROWS:
        raise ValueError("Too few new prompt groups for the topic audit")
    return rows[["id", "prompt"]].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "audit"])
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = json.loads((ROOT / "configs/qwen_r_prompt_routing.json").read_text(encoding="utf-8"))
    config, seed = design["routing"], design["seed"]
    training, _ = verified_f0(args.train, ROOT / "configs/ml_v1.json")
    candidates = annotation_candidates(training, seed)
    annotations = pd.read_csv(args.annotations, keep_default_na=False)
    fitted = fit_router(annotations, candidates, config)
    fit = candidates.loc[candidates.id.isin(fitted["fit_labels"])].copy()
    fit["topic"] = fit.id.map(fitted["fit_labels"])
    output = args.output
    receipt_path = output / "selection.json"
    candidate_path = output / "candidate.joblib"
    audit_path = output / "audit.csv"
    result_path = output / "audit.json"

    if args.stage == "select":
        if receipt_path.exists():
            raise ValueError("Selection is already frozen in this directory")
        scores, winner = select(fit, fitted["model"], fitted["enabled"], seed, config["min_audit_precision"])
        receipt = {"seed": seed, "annotation_sha256": sha256(args.annotations),
                   "router_source_sha256": sha256(ROOT / "src/arena/qwen_prompt_router.py"),
                   "sklearn_version": sklearn_version, "folds": 5, "fit_rows": len(fit),
                   "fit_topics": fitted["audit"]["training_topics"], "grid": scores, "selected": winner,
                   "min_audit_routed": config["min_audit_routed"],
                   "min_audit_precision": config["min_audit_precision"]}
        output.mkdir(parents=True, exist_ok=True)
        if winner is not None:
            rows = audit_rows(training, candidates, seed)
            joblib.dump((fitted["model"], fitted["enabled"]), candidate_path)
            receipt["candidate_sha256"] = sha256(candidate_path)
            receipt["audit_ids"] = rows.id.tolist()
            rows.assign(topic="").to_csv(audit_path, index=False)
        write_json(receipt_path, receipt)
        print(json.dumps({"fit_rows": len(fit), "selected": winner, "best_oof_precision":
                          max(item["precision"] or 0 for item in scores)}, indent=2))
        return

    selection = json.loads(receipt_path.read_text(encoding="utf-8"))
    if selection["selected"] is None:
        raise ValueError("No threshold reached the OOF precision floor")
    if result_path.exists():
        raise ValueError("This topic audit has already been scored")
    if (sha256(args.annotations) != selection["annotation_sha256"]
            or sha256(candidate_path) != selection["candidate_sha256"]
            or selection["sklearn_version"] != sklearn_version
            or selection["router_source_sha256"] != sha256(ROOT / "src/arena/qwen_prompt_router.py")):
        raise ValueError("Topic model, training annotations or runtime differ from the frozen selection")
    rows = audit_rows(training, candidates, seed)
    labels = pd.read_csv(audit_path, keep_default_na=False)
    if (not rows.equals(labels[["id", "prompt"]]) or labels.id.tolist() != selection["audit_ids"]
            or not labels.topic.isin(TOPICS).all()):
        raise ValueError("Complete topic labels for every locked audit row in the original order")
    model, enabled = joblib.load(candidate_path)
    result = routing_metrics(route(model, labels.prompt, selection["selected"], enabled), labels.topic)
    result.update(
        passed=(result["routed"] >= selection["min_audit_routed"]
                and result["precision"] is not None and result["precision"] >= selection["min_audit_precision"]),
        selection_sha256=sha256(receipt_path), labels_sha256=sha256(audit_path),
    )
    write_json(result_path, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
