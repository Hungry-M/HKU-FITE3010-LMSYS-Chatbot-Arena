"""Fit one tie-dependent mixing coefficient on training-side predictions."""

from __future__ import annotations

import numpy as np

from arena.data import prompt_groups
from arena.metrics import per_sample_log_loss
from arena.splits import make_hash_group_holdout

CALIBRATION_FRACTION = 0.20
CALIBRATION_SALT = "fite3010-e1-conditional-mix-v1"
SLOPES = (0.0, 0.25, 0.50, 0.75, 1.0)


def calibration_split(frame, fit, outer_validation, *, time_split):
    candidate = fit["candidate"]
    if np.any(np.diff(candidate) <= 0) or np.intersect1d(candidate, outer_validation).size:
        raise ValueError("Calibration requires ordered, disjoint outer training rows")
    compact = frame.iloc[candidate].reset_index(drop=True)
    groups = prompt_groups(compact["prompt"])
    sources = {name: np.searchsorted(candidate, rows) for name, rows in fit.items()}
    official = sources["55k"]
    pool = np.setdiff1d(sources["expanded"], official, assume_unique=True) if time_split else official
    chosen = make_hash_group_holdout(groups[pool], fraction=CALIBRATION_FRACTION, salt=CALIBRATION_SALT)
    validation = pool[chosen]
    blocked_groups = set(groups[validation])
    blocked = np.fromiter((group in blocked_groups for group in groups), dtype=bool, count=len(groups))
    inner = {name: rows[~blocked[rows]] for name, rows in sources.items()}
    if not len(inner["55k"]) or len(inner["expanded"]) >= len(inner["candidate"]):
        raise ValueError("Calibration excluded an entire training source")
    return compact, inner, validation, groups[validation]


def mix_by_tie(base, extra, *, center, slope):
    weight = np.clip(0.5 + slope * (base[:, 2] - center), 0.25, 0.75)
    return (1 - weight[:, None]) * base + weight[:, None] * extra, weight


def fit_tie_mix(base, extra, labels, groups):
    center = float(base[:, 2].mean())
    losses = {
        slope: float(per_sample_log_loss(labels, mix_by_tie(base, extra, center=center, slope=slope)[0]).mean())
        for slope in SLOPES
    }
    slope = min(losses, key=losses.__getitem__)
    return {"center": center, "slope": slope, "rows": len(labels), "prompt_groups": len(set(groups)),
            "equal_log_loss": losses[0.0], "conditional_log_loss": losses[slope]}
