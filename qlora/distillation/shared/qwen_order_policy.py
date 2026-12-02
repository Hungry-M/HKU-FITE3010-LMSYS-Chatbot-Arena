"""Deterministic order and token-budget selection for the Qwen R preference classifier."""

from hashlib import sha256

import numpy as np


ORDER_MODES = ("primary", "complement", "select10")


def primary_order(sample_id):
    return sha256(str(sample_id).encode("utf-8")).digest()[0] & 1


def spend_token_budget(priority, lengths, share):
    """Process lowest priority values first up to the per-shard token allowance."""
    remaining = int(lengths.sum() * share)
    selected = np.zeros(len(lengths), dtype=bool)
    for i in np.argsort(priority, kind="stable"):
        length = int(lengths[i])
        if length <= remaining:
            selected[i] = True
            remaining -= length
    return selected


def select_second(probabilities, lengths, share):
    """Spend the allowance on the smallest top-two probability margins first."""
    second_and_first = np.partition(probabilities, -2, axis=1)[:, -2:]
    margin = second_and_first[:, 1] - second_and_first[:, 0]
    return spend_token_budget(margin, lengths, share)
