"""A small-weight, sparse character classifier for the paired E1 comparison."""

from __future__ import annotations

import numpy as np
from scipy.sparse import hstack, vstack
from sklearn.linear_model import SGDClassifier

from scripts.low_memory_e1_projection import field_document_frequency, transform_block

BATCH_ROWS = 512
EPOCHS = 5
ALPHA = 1e-5
SPARSE_BLEND_WEIGHT = 0.10
CLASS_ORDER = (0, 1, 2)
SWAP_CLASSES = np.array([1, 0, 2])


def orientations(fields, rows, idf):
    return orientations_from_counts([field.read_rows(rows) for field in fields], idf)


def orientations_from_counts(fields, idf):
    prompt, a, b = [transform_block(field, idf) for field in fields]
    return hstack((prompt, a, b), format="csr"), hstack((prompt, b, a), format="csr")


def train_sparse_character(fields, fit, labels, *, seed):
    """Fit an averaged logistic classifier with bounded sparse batches."""
    rows = fit["expanded"]
    idf = field_document_frequency(fields, rows)
    weights = np.where(np.isin(rows, fit["55k"]), 1.0, 0.5)
    weights /= weights.mean() * 2
    model = SGDClassifier(loss="log_loss", penalty="l2", alpha=ALPHA, average=True, random_state=seed)
    rng = np.random.default_rng(seed)
    batches = np.arange(0, len(rows), BATCH_ROWS)
    for _ in range(EPOCHS):
        for start in rng.permutation(batches):
            end = min(start + BATCH_ROWS, len(rows))
            original, swapped = orientations(fields, rows[start:end], idf)
            targets = labels[rows[start:end]]
            model.partial_fit(vstack((original, swapped), format="csr"),
                              np.concatenate((targets, SWAP_CLASSES[targets])), classes=CLASS_ORDER,
                              sample_weight=np.tile(weights[start:end], 2))
    if not np.array_equal(model.classes_, CLASS_ORDER):
        raise ValueError("The sparse classifier class order differs from the blend")
    return model, idf


def predict_sparse_average(model, original, swapped):
    first = model.predict_proba(original).astype(np.float64)
    second = model.predict_proba(swapped).astype(np.float64)
    probabilities = 0.5 * (first + second[:, SWAP_CLASSES])
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def fit_sparse_character(fields, fit, validation, labels, *, seed):
    model, idf = train_sparse_character(fields, fit, labels, seed=seed)
    blocks = []
    for start in range(0, len(validation), BATCH_ROWS):
        original, swapped = orientations(fields, validation[start:start + BATCH_ROWS], idf)
        blocks.append(predict_sparse_average(model, original, swapped))
    return np.vstack(blocks)


def mix_sparse(equal, sparse):
    return (1.0 - SPARSE_BLEND_WEIGHT) * equal + SPARSE_BLEND_WEIGHT * sparse


def anchor_tie_probability(equal, mixed):
    """Use mixed decisive odds with the original tie mass on each row."""
    decisive = mixed[:, :2]
    denominator = decisive.sum(axis=1, keepdims=True)
    conditional = np.divide(decisive, denominator, out=np.full_like(decisive, 0.5), where=denominator > 0)
    return np.column_stack((conditional * (1.0 - equal[:, 2:]), equal[:, 2]))
