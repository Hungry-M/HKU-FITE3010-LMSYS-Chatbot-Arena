"""Reproduce the standalone V1 calibration comparison from saved F2 probabilities."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arena.metrics import per_sample_log_loss  # noqa: E402
from arena.pe_calibration import apply_tie_only  # noqa: E402


F2_COUNTS = {"short": 128, "medium": 192, "long": 128, "tail": 64}
F2_POPULATION = {"short": 3953, "medium": 6992, "long": 2264, "tail": 263}
BOOTSTRAP_SEED = 20261119
BOOTSTRAP_DRAWS = 10_000


def summarize(old_loss, new_loss, old_correct, new_correct, valid, bands, population):
    groups = {band: np.flatnonzero(bands == band) for band in np.unique(bands)}
    total = sum(population.values())
    weights = np.empty(len(bands))
    for band, indices in groups.items():
        weights[indices] = population[band] / (total * len(indices))

    difference = (new_loss - old_loss) * weights
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.zeros(BOOTSTRAP_DRAWS)
    for indices in groups.values():
        draws = rng.choice(indices, size=(BOOTSTRAP_DRAWS, len(indices)), replace=True)
        samples += difference[draws].sum(axis=1)

    return {
        "n": len(bands),
        "valid": int(valid.sum()),
        "log_loss": {"old": float(weights @ old_loss), "new": float(weights @ new_loss),
                     "delta": float(difference.sum()), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()},
        "accuracy": {"old": float(weights @ old_correct), "new": float(weights @ new_correct)},
    }


def score(study, calibration):
    rows = study["rows"]
    if study["fold"] != 2 or study["seed"] != 42 or study["counts"] != F2_COUNTS:
        raise ValueError("Expected the frozen F2 study with seed 42 and its four sample counts")
    if study["eligible_population"] != F2_POPULATION:
        raise ValueError("F2 population counts differ from the frozen scoring protocol")
    cases = [row["case"] for row in rows]
    if any(not isinstance(case, str) or not case for case in cases) or len(set(cases)) != len(cases):
        raise ValueError("Expected one unique anonymous case ID per prompt group")
    if any(type(row["label"]) is not int or row["label"] not in (0, 1, 2) for row in rows):
        raise ValueError("Expected integer labels A=0, B=1, tie=2")
    if any(type(row["valid"]) is not bool for row in rows):
        raise ValueError("Expected a boolean validity flag for each prediction")
    bands = np.array([row["band"] for row in rows])
    if Counter(bands) != F2_COUNTS:
        raise ValueError("Rows do not match the frozen length-band sample counts")

    labels = np.array([row["label"] for row in rows])
    valid = np.array([row["valid"] for row in rows])
    raw = np.array([row["p"] for row in rows], dtype=float)
    new = apply_tie_only(raw, valid, calibration)
    floor = calibration["standalone_tie_calibration"]["probability_floor"]
    floored = (1 - 3 * floor) * raw[valid] + floor
    original_logits = calibration["inverse_temperature"] * np.log(floored)
    original_logits[:, 2] += calibration["tie_logit_offset"]
    old = np.full(raw.shape, 1 / 3)
    old[valid] = softmax(original_logits, axis=1)

    values = (per_sample_log_loss(labels, old), per_sample_log_loss(labels, new),
              old.argmax(axis=1) == labels, new.argmax(axis=1) == labels, valid, bands)
    overall = summarize(*values, F2_POPULATION)
    slices = {}
    for band, count in F2_COUNTS.items():
        indices = bands == band
        slices[band] = summarize(*(value[indices] for value in values), {band: count})
    return {"primary": overall, "by_length": slices,
            "passes_adoption_gate": overall["log_loss"]["ci95"][1] < 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scoring_input", type=Path, help="Local anonymized F2 scoring JSON")
    args = parser.parse_args()
    study = json.loads(args.scoring_input.read_bytes())
    calibration = json.loads((ROOT / "configs/pe_calibration_f0.json").read_bytes())
    print(json.dumps(score(study, calibration), indent=2))


if __name__ == "__main__":
    main()
