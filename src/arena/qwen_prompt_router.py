"""Fit and audit a prompt-only router using labels from the F0 fit partition."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from arena.data import ID_COLUMN, canonicalize_prompt
from arena.llm_f0 import _turns

SPECIALIZED = ("code", "math", "transform", "creative")
TOPICS = (*SPECIALIZED, "general")
GLOBAL_ARMS = ("original", "requirements", "material_errors")
ANNOTATION_COLUMNS = (ID_COLUMN, "partition", "topic", "prompt")

# These cues only select annotation candidates. The training targets are reviewed labels.
RESERVE_CUES = {
    "code": r"\b(?:code|python|javascript|script|debug|function|sql|programming)\b|代码|編程|编程|调试",
    "math": r"\b(?:calculate|equation|solve|perimeter|probability|prove|integral)\b|\d\s*[=+×÷]\s*\d|计算|方程|证明",
    "transform": r"\b(?:translat\w+|summari\w+|rewrit\w+|paraphras\w+|extract)\b|翻译|摘要|改写",
    "creative": r"\b(?:write|create|draft|invent|compose)\b.{0,100}\b(?:story|poem|song|script|essay|letter)\b|写一|故事",
}


def prompt_text(raw: str) -> str:
    return "\n\n".join(f"Turn {i}\n{text}" for i, text in enumerate(_turns(raw), 1))


def grouped_order(frame: pd.DataFrame, seed: int) -> pd.DataFrame:
    ordered = frame.copy().sort_values(ID_COLUMN)
    ordered["group"] = ordered["prompt"].map(canonicalize_prompt)
    return ordered.drop_duplicates("group").sample(frac=1, random_state=seed).reset_index(drop=True)


def annotation_candidates(training: pd.DataFrame, seed: int) -> pd.DataFrame:
    order = grouped_order(training, seed)
    audit, fit = order.iloc[:100], order.iloc[100:300]
    pool = order.iloc[300:]
    selected = set()
    for cue in RESERVE_CUES.values():
        eligible = pool.loc[~pool.index.isin(selected)]
        selected.update(eligible.index[eligible["prompt"].str.contains(cue, flags=re.I, regex=True)][:25])
    if len(selected) < 100:
        selected.update(pool.index[~pool.index.isin(selected)][:100 - len(selected)])
    frames = (audit.assign(partition="audit"), fit.assign(partition="train"),
              pool.loc[sorted(selected)].assign(partition="reserve"))
    return pd.concat(frames, ignore_index=True).assign(topic="")[list(ANNOTATION_COLUMNS)]


def route(model: Pipeline, prompts: pd.Series, config: dict, enabled: tuple[str, ...]) -> np.ndarray:
    scores = model.predict_proba(prompts.map(prompt_text))
    positions = np.argsort(scores, axis=1)
    best, second = positions[:, -1], positions[:, -2]
    row = np.arange(len(scores))
    labels = model.classes_[best]
    accepted = (np.isin(labels, enabled)
                & (scores[row, best] >= config["min_probability"])
                & (scores[row, best] - scores[row, second] >= config["min_margin"]))
    return np.where(accepted, labels, "general")


def fit_router(annotations: pd.DataFrame, candidates: pd.DataFrame, config: dict) -> dict:
    keys = [ID_COLUMN, "partition", "prompt"]
    if not set(ANNOTATION_COLUMNS) <= set(annotations) or annotations[ID_COLUMN].duplicated().any():
        raise ValueError("Annotations need one row per candidate ID and the exported columns")
    verified = annotations.merge(candidates[keys], on=keys, validate="one_to_one")
    if len(verified) != len(annotations):
        raise ValueError("Some annotations do not match the F0 fit-side candidates")
    labels = verified["topic"].fillna("").str.strip()
    if not labels.isin((*TOPICS, "")).all():
        raise ValueError(f"Topics must be one of {', '.join(TOPICS)}")
    verified["topic"] = labels
    core = verified.loc[verified["partition"] == "train"]
    audit = verified.loc[verified["partition"] == "audit"]
    if len(core) != 200 or len(audit) != 100 or (pd.concat([core, audit])["topic"] == "").any():
        raise ValueError("All 200 training and 100 audit prompts need topic labels")
    reserve = verified.loc[(verified["partition"] == "reserve") & (labels != "")]
    fit = pd.concat([core, reserve], ignore_index=True)
    if fit["topic"].nunique() < 2:
        raise ValueError("Topic labels must include at least two classes")
    counts = fit["topic"].value_counts()
    enabled = tuple(name for name in SPECIALIZED if counts.get(name, 0) >= config["min_specialized_training"])
    model = Pipeline([
        ("tfidf", FeatureUnion([
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)),
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ])),
        ("classifier", LogisticRegression(C=1, class_weight="balanced", max_iter=1_000)),
    ])
    model.fit(fit["prompt"].map(prompt_text), fit["topic"])
    decisions = route(model, audit["prompt"], config, enabled)
    accepted = decisions != "general"
    correct = int((decisions[accepted] == audit["topic"].to_numpy()[accepted]).sum())
    routed = int(accepted.sum())
    precision = correct / routed if routed else None
    stats = {
        "class_order": TOPICS,
        "training_rows": len(fit),
        "training_topics": {name: int(counts.get(name, 0)) for name in TOPICS},
        "audit_rows": len(audit),
        "confusion_matrix": confusion_matrix(audit["topic"], decisions, labels=TOPICS).tolist(),
        "macro_f1": f1_score(audit["topic"], decisions, labels=TOPICS, average="macro", zero_division=0),
        "specialized_routed": routed,
        "specialized_coverage": routed / len(audit),
        "specialized_precision": precision,
        "passed": (precision is not None and routed >= config["min_audit_routed"]
                   and precision >= config["min_audit_precision"]),
    }
    return {
        "model": model, "enabled": enabled, "audit": stats,
        "fit_labels": dict(zip(fit[ID_COLUMN], fit["topic"], strict=True)),
        "audit_decisions": audit.assign(route=decisions)[[ID_COLUMN, "topic", "route"]].to_dict("records"),
    }
