"""CPU-side epoch planning and durable files for the Gemma F0 run."""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.llm_f0 import F0_CSV_SHA256, score_f0_rows


def check_train_csv(path: Path) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != F0_CSV_SHA256:
        raise ValueError("Training CSV does not match the locked 55k dataset")


class F0Epoch:
    """One permutation and one A/B swap decision per original training row."""

    def __init__(self, row_count: int, batch_size: int, seed: int):
        self.order = np.random.default_rng(seed).permutation(row_count)
        self.swaps = np.random.default_rng(seed + 1).random(row_count) < 0.5
        self.batch_size = batch_size

    @property
    def updates(self) -> int:
        return math.ceil(len(self.order) / self.batch_size)

    @property
    def order_sha256(self) -> str:
        return hashlib.sha256(self.order.astype("<i8").tobytes()).hexdigest()

    def batch(self, step: int, rank: int, world_size: int) -> tuple[np.ndarray, int]:
        if not 0 <= step < self.updates:
            raise ValueError("Update is outside this F0 epoch")
        start = step * self.batch_size
        indices = self.order[start:start + self.batch_size]
        return indices[rank::world_size], len(indices)


def learning_rate(step: int, total: int, rate: float, warmup_fraction: float) -> float:
    warmup = max(1, math.ceil(total * warmup_fraction))
    scale = (step + 1) / warmup if step < warmup else (total - step) / (total - warmup + 1)
    return rate * scale


def ddp_batch(epoch: F0Epoch, step: int, rank: int, world_size: int) -> tuple[np.ndarray, int, bool]:
    indices, count = epoch.batch(step, rank, world_size)
    if len(indices):
        return indices, count, True
    # A worker with no real row still joins DDP's backward pass with zero loss
    # weight. The repeated input contributes no gradient, loss, or row count.
    return epoch.batch(step, 0, 1)[0][:1], count, False


def average_answer_orders(ab: np.ndarray, ba: np.ndarray) -> np.ndarray:
    return (ab.astype(np.float64) + ba[:, [1, 0, 2]].astype(np.float64)) / 2


def score_validation_shards(validation: pd.DataFrame, shards: list[np.ndarray]) -> float:
    if not shards:
        raise ValueError("Validation requires at least one shard")
    probabilities = np.empty((len(validation), len(LABEL_COLUMNS)), dtype=shards[0].dtype)
    for rank, shard in enumerate(shards):
        target = probabilities[rank::len(shards)]
        if target.shape != shard.shape:
            raise ValueError(f"Validation shard {rank} has an unexpected shape")
        target[:] = shard
    predictions = pd.DataFrame(probabilities, columns=LABEL_COLUMNS)
    predictions.insert(0, ID_COLUMN, validation[ID_COLUMN].to_numpy())
    return score_f0_rows(validation, predictions)


def atomic_write(path: Path, write) -> None:
    """Replace a file only after the new contents have been written and flushed."""
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    temp = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextmanager
def run_lock(output: Path):
    # GPU runs target Linux (HKU and Kaggle). The OS releases the lock if a job dies.
    import fcntl

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("ab") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another training job is using {output}") from exc
        yield
