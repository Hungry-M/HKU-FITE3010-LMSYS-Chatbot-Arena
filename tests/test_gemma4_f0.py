import numpy as np
import pandas as pd
import pytest

from arena.data import ID_COLUMN
from arena.gemma4_f0_plan import F0Epoch, atomic_write, learning_rate, score_validation_shards
from arena.llm_f0 import F0_COUNTS


def test_full_f0_covers_every_row_with_an_uneven_final_update():
    epoch = F0Epoch(F0_COUNTS[0], 16, seed=42)
    assert epoch.updates == 1906
    recorded = []
    for step in range(epoch.updates):
        single, count = epoch.batch(step, 0, 1)
        rank0, rank0_count = epoch.batch(step, 0, 2)
        rank1, rank1_count = epoch.batch(step, 1, 2)
        assert count == rank0_count == rank1_count == (16 if step < 1905 else 3)
        restored_order = np.empty(count, dtype=int)
        restored_order[::2], restored_order[1::2] = rank0, rank1
        np.testing.assert_array_equal(single, restored_order)
        recorded.extend(restored_order)
    np.testing.assert_array_equal(np.sort(recorded), np.arange(F0_COUNTS[0]))
    assert (len(rank0), len(rank1)) == (2, 1)
    restarted = F0Epoch(F0_COUNTS[0], 16, seed=42)
    assert restarted.order_sha256 == epoch.order_sha256
    np.testing.assert_array_equal(restarted.swaps, epoch.swaps)
    np.testing.assert_array_equal(restarted.batch(25, 1, 2)[0], epoch.batch(25, 1, 2)[0])
    assert learning_rate(0, epoch.updates, 1e-4, 0.05) < learning_rate(25, epoch.updates, 1e-4, 0.05)
    assert learning_rate(95, epoch.updates, 1e-4, 0.05) == pytest.approx(1e-4)
    assert 0 < learning_rate(1905, epoch.updates, 1e-4, 0.05) < 1e-4


def test_validation_log_loss_includes_every_row_and_preserves_rank_order():
    labels = np.arange(F0_COUNTS[1]) % 3
    validation = pd.DataFrame({ID_COLUMN: np.arange(len(labels))[::-1], "label": labels})
    truth = np.linspace(0.31, 0.95, len(labels), dtype=np.float32)
    probabilities = np.repeat(((1 - truth) / 2)[:, None], 3, axis=1)
    probabilities[np.arange(len(labels)), labels] = truth
    expected = -np.log(truth.astype(np.float64)).mean()
    assert score_validation_shards(validation, [probabilities]) == pytest.approx(expected)
    assert score_validation_shards(validation, [probabilities[::2], probabilities[1::2]]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="Validation shard"):
        score_validation_shards(validation, [probabilities[::2], probabilities[1:2]])


def test_interrupted_checkpoint_write_keeps_the_previous_checkpoint(tmp_path):
    path = tmp_path / "latest.pt"
    atomic_write(path, lambda file: file.write(b"complete"))

    def interrupted(file):
        file.write(b"incomplete")
        raise OSError("write interrupted")

    with pytest.raises(OSError, match="interrupted"):
        atomic_write(path, interrupted)
    assert path.read_bytes() == b"complete"
    assert list(tmp_path.iterdir()) == [path]


def test_cpu_checkpoint_round_trip_without_training(tmp_path):
    torch = pytest.importorskip("torch")
    from arena.gemma4_f0_checkpoint import read_checkpoint, restore_checkpoint, write_checkpoint

    path = tmp_path / "latest.pt"
    manifest = {
        "settings": {"effective_batch_size": 16, "compute_dtype": "fp16"},
        "plan": {"f0_training_rows": 35, "optimizer_updates_planned": 3, "training_gpu_count": 2},
    }
    source = torch.nn.Parameter(torch.tensor([1., 2.]))
    optimizer = torch.optim.AdamW([source], lr=0.000025)
    optimizer.state[source].update({
        "step": torch.tensor(2.), "exp_avg": torch.tensor([0.2, 0.3]),
        "exp_avg_sq": torch.tensor([0.01, 0.02]),
    })
    scaler = torch.amp.GradScaler("cpu", init_scale=128)
    progress = {"updates": 2, "rows": 32, "loss_sum": 28., "training_seconds": 3.}
    rngs = [{"cpu": torch.Generator().manual_seed(rank).get_state()} for rank in range(2)]
    write_checkpoint(
        path, manifest=manifest, progress=progress, trainable={"score": source},
        optimizer=optimizer, scaler=scaler, rng_by_rank=rngs,
    )

    state = read_checkpoint(path, manifest)
    destination = torch.nn.Parameter(torch.zeros(2))
    restored_optimizer = torch.optim.AdamW([destination], lr=0.5)
    restored_scaler = torch.amp.GradScaler("cpu", init_scale=4096)
    restore_checkpoint(
        state, trainable={"score": destination}, optimizer=restored_optimizer, scaler=restored_scaler,
    )
    torch.testing.assert_close(destination, source)
    assert restored_optimizer.param_groups[0]["lr"] == 0.000025
    for name, value in optimizer.state[source].items():
        torch.testing.assert_close(restored_optimizer.state[destination][name], value)
    assert restored_scaler.state_dict() == scaler.state_dict()
    assert state["progress"] == progress
    assert state["rng_by_rank"][1]["cpu"].equal(rngs[1]["cpu"])
    with pytest.raises(ValueError, match="Checkpoint does not match"):
        read_checkpoint(path, {**manifest, "settings": {**manifest["settings"], "compute_dtype": "bf16"}})
