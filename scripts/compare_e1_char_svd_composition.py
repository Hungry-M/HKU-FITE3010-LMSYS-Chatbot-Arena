"""Compare equal-sized random and stratified samples of the approved Arena extension."""

from __future__ import annotations

from hashlib import sha256
import re

import numpy as np
import pandas as pd

from arena.data import ID_COLUMN, labels_from_one_hot
from arena.metrics import per_sample_log_loss
from arena.text_features import decode_text
from scripts.arena_char_workers import extract_independent
from scripts.compare_e1_char_svd import COMPONENTS, fit_vocabulary, project_fields
from scripts.compare_e1_char_svd_training_data import paired_delta
from scripts.run_ml_development import fit_and_score
from scripts.train_lgbm_baseline import build_lgbm_classifier

SAMPLE_ROWS = 20_000
FULL_EXTERNAL_WEIGHT = 0.5
SCRIPTS = ("latin", "east_asian", "other_or_mixed")
BUCKET_COUNT = 4 * 3 * len(SCRIPTS)
ALPHABETIC = re.compile(r"[^\W\d_]")
LATIN = re.compile(r"[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]")
EAST_ASIAN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3\uf900-\ufaff]")


def prompt_script(value):
    text = decode_text(value)
    letters = len(ALPHABETIC.findall(text))
    if letters and 3 * len(LATIN.findall(text)) >= 2 * letters:
        return 0
    if letters and 3 * len(EAST_ASIAN.findall(text)) >= 2 * letters:
        return 1
    return 2


def capped_quotas(official_counts, capacities, size):
    """Allocate integer quotas in official proportions, redistributing capacity shortfalls."""
    if size > capacities.sum():
        raise ValueError("the eligible extension has fewer rows than requested")
    quotas = np.zeros_like(capacities)
    remaining = size
    while remaining:
        spare = capacities - quotas
        available = spare > 0
        priority = np.where(available, official_counts, 0)
        if not priority.any():
            priority = spare
        desired = remaining * (priority / priority.sum())
        capped = available & (desired >= spare)
        if capped.any():
            quotas[capped] += spare[capped]
            remaining -= int(spare[capped].sum())
            continue
        whole = np.floor(desired).astype(int)
        quotas += whole
        residual = remaining - int(whole.sum())
        eligible = np.flatnonzero(available)
        order = np.argsort(-(desired - whole)[eligible], kind="stable")
        quotas[eligible[order[:residual]]] += 1
        break
    return quotas


def sample_external(frame, official, external, labels, *, seed, size=SAMPLE_ROWS):
    index = np.concatenate([official, external])
    train = frame.iloc[index]
    lengths = train["response_a"].map(lambda value: len(decode_text(value))).to_numpy()
    lengths += train["response_b"].map(lambda value: len(decode_text(value))).to_numpy()
    cuts = np.quantile(lengths[:len(official)], [0.25, 0.5, 0.75], method="higher").astype(int)
    length_bucket = np.searchsorted(cuts, lengths, side="right")
    script_bucket = train["prompt"].map(prompt_script).to_numpy()
    buckets = (length_bucket * 3 + labels[index]) * len(SCRIPTS) + script_bucket
    official_counts = np.bincount(buckets[:len(official)], minlength=BUCKET_COUNT)
    external_buckets = buckets[len(official):]
    capacities = np.bincount(external_buckets, minlength=BUCKET_COUNT)
    quotas = capped_quotas(official_counts, capacities, size)
    random_seed, stratified_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(random_seed)
    random_indices = np.sort(rng.choice(len(external), size=size, replace=False))
    rng = np.random.default_rng(stratified_seed)
    stratified_indices = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(external_buckets == bucket), size=quota, replace=False)
        for bucket, quota in enumerate(quotas) if quota
    ]))
    if len(stratified_indices) != size or len(np.unique(stratified_indices)) != size:
        raise ValueError("stratified sample count or uniqueness mismatch")
    audit = {
        "length_quartiles": cuts.tolist(), "winner_order": ["a", "b", "tie"], "script_order": list(SCRIPTS),
        "official_counts": official_counts.tolist(), "eligible_external_counts": capacities.tolist(),
        "random_counts": np.bincount(external_buckets[random_indices], minlength=BUCKET_COUNT).tolist(),
        "stratified_counts": quotas.tolist(),
        "sample_overlap_rows": len(np.intersect1d(random_indices, stratified_indices, assume_unique=True)),
    }
    return {"random": external[random_indices], "stratified": external[stratified_indices]}, audit


def evaluate_composition_split(frame, fit, validation, groups, expected_e1, scratch, *, seed, workers,
                               baseline, bootstrap_seed=None):
    """Score both subsets on the same validation rows at the full model's source mass."""
    official = fit["55k"]
    external = np.setdiff1d(fit["expanded"], official, assume_unique=True)
    labels = labels_from_one_hot(frame)
    samples, audit = sample_external(frame, official, external, labels, seed=seed)
    union = np.unique(np.concatenate([official, validation, *samples.values()]))
    vocabulary = fit_vocabulary(frame, official)
    features, counts, extraction = extract_independent(frame.iloc[union], vocabulary, scratch, workers, batch_rows=256)
    official_positions = np.searchsorted(union, official)
    validation_positions = np.searchsorted(union, validation)
    validation_x = features.iloc[validation_positions]
    validation_y = labels[validation]
    columns = [*features.columns, *(f"char_svd_{i}" for i in range(3 * COMPONENTS))]
    lengths = (features["a_chars"] + features["b_chars"]).to_numpy()
    threshold = int(np.quantile(lengths[official_positions], 0.90, method="higher"))
    masks = {"a_win": validation_y == 0, "b_win": validation_y == 1, "tie": validation_y == 2,
             "long_answer": lengths[validation_positions] >= threshold}
    relative = FULL_EXTERNAL_WEIGHT * len(external) / SAMPLE_ROWS
    weights = np.repeat([1.0, relative], [len(official), SAMPLE_ROWS])
    weights /= weights.mean()

    variants, losses = {}, {}
    for name, sample in samples.items():
        fit_rows = np.concatenate([official, sample])
        fit_positions = np.searchsorted(union, fit_rows)
        train_char, validation_char = project_fields(counts, fit_positions, validation_positions, scratch)
        train_x = pd.DataFrame(np.hstack([features.iloc[fit_positions], train_char]), columns=columns)
        predict_x = pd.DataFrame(np.hstack([validation_x, validation_char]), columns=columns)
        model = build_lgbm_classifier(trees=500, seed=seed)
        score, probabilities = fit_and_score(model, train_x, labels[fit_rows], predict_x, validation_y,
                                             return_probabilities=True, sample_weight=weights)
        loss = per_sample_log_loss(validation_y, probabilities)
        losses[name] = loss
        ids = sorted(frame.iloc[sample][ID_COLUMN].astype(str))
        if len(set(ids)) != SAMPLE_ROWS or any(not vote.startswith("arena140k:") for vote in ids):
            raise ValueError("sample IDs are not unique Arena 140k extension rows")
        variants[name] = {
            "fit_rows": len(fit_rows), "log_loss": score["log_loss"], "accuracy": score["accuracy"],
            "delta_vs_full_weight_0.5": score["log_loss"] - baseline,
            "selected_ids_sha256": sha256("\n".join(ids).encode("utf-8")).hexdigest(),
            "subsets": {key: {"rows": int(mask.sum()), "log_loss": float(loss[mask].mean()) if mask.any() else None}
                        for key, mask in masks.items()},
        }
    differences = {"stratified_minus_random": losses["stratified"] - losses["random"]}
    seed_for_interval = seed if bootstrap_seed is None else bootstrap_seed
    return {
        "status": "complete", "validation_rows": len(validation), "variants": variants,
        "vocabulary_size": len(vocabulary), "long_answer_threshold": threshold,
        "full_weight_0.5_log_loss": baseline, "selection_seed": seed,
        "official_fit_rows": len(official), "eligible_external_rows": len(external),
        "external_rows_per_subset": SAMPLE_ROWS, "external_per_row_relative_weight": relative,
        "official_weight_total": float(weights[:len(official)].sum()),
        "external_weight_total": float(weights[len(official):].sum()),
        "selection_audit": audit, "count_extraction": extraction,
        "deltas": {name: paired_delta(values, groups, seed_for_interval, keep_draws=bootstrap_seed is not None)
                   for name, values in differences.items()},
    }, differences
