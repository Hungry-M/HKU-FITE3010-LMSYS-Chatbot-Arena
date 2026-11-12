from __future__ import annotations

import numpy as np
import pytest

import arena.validation as validation_module
from arena.splits import make_hash_group_holdout
from arena.validation import evaluate_nested_calibration_split


class RecordingPriorModel:
    def __init__(self, fit_records: list[set[int]]) -> None:
        self.fit_records = fit_records
        self.classes_ = np.array([0, 1, 2])

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "RecordingPriorModel":
        self.fit_records.append(set(np.asarray(features)[:, 0].astype(int)))
        counts = np.bincount(labels, minlength=3) + 1
        self.prior_ = counts / counts.sum()
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return np.tile(self.prior_, (len(features), 1))


def _synthetic_rows() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    groups = np.repeat([f"prompt-{i}" for i in range(40)], 4)
    labels = np.tile([0, 0, 1, 2], 40)
    features = np.arange(len(labels)).reshape(-1, 1)
    return features, labels, groups


def test_hash_holdout_is_stable_and_keeps_groups_intact() -> None:
    _, _, groups = _synthetic_rows()
    mask = make_hash_group_holdout(groups, fraction=0.2, salt="locked-v1")
    assert mask.any() and (~mask).any()
    assert np.array_equal(
        mask[::-1],
        make_hash_group_holdout(groups[::-1], fraction=0.2, salt="locked-v1"),
    )
    for group in np.unique(groups):
        assert len(np.unique(mask[groups == group])) == 1


@pytest.mark.parametrize("calibration", ["temperature_and_prior", "temperature"])
def test_nested_calibration_never_fits_on_outer_validation_labels(calibration: str) -> None:
    features, labels, groups = _synthetic_rows()
    holdout = make_hash_group_holdout(groups, fraction=0.2, salt="locked-v1")
    train_indices = np.flatnonzero(~holdout)
    validation_indices = np.flatnonzero(holdout)
    fit_records: list[set[int]] = []
    first = evaluate_nested_calibration_split(
        features, labels, groups, train_indices, validation_indices,
        lambda: RecordingPriorModel(fit_records), inner_splits=3, calibration=calibration,
        validation_subsets={"all": np.ones(len(validation_indices), dtype=bool)},
    )
    assert len(fit_records) == 4  # Three inner fits and one outer fit.
    assert all(record.isdisjoint(validation_indices) for record in fit_records)
    assert all(record.issubset(set(train_indices)) for record in fit_records)

    changed_labels = labels.copy()
    changed_labels[validation_indices] = 2
    second_records: list[set[int]] = []
    second = evaluate_nested_calibration_split(
        features, changed_labels, groups, train_indices, validation_indices,
        lambda: RecordingPriorModel(second_records), inner_splits=3, calibration=calibration,
    )
    assert fit_records == second_records
    assert first["temperature"] == second["temperature"]
    assert first.get("prior_weight") == second.get("prior_weight")
    assert ("prior_weight" in first) == (calibration == "temperature_and_prior")
    assert first["subsets"]["all"]["calibrated_log_loss"] == first["calibrated_log_loss"]
    assert first["raw_log_loss"] != second["raw_log_loss"]


def test_nested_calibration_rejects_outer_group_overlap() -> None:
    features, labels, groups = _synthetic_rows()
    with pytest.raises(ValueError, match="prompt groups cross"):
        evaluate_nested_calibration_split(
            features, labels, groups, np.arange(0, 101), np.arange(101, 160),
            lambda: RecordingPriorModel([]), inner_splits=3,
        )


def test_calibrator_receives_only_outer_training_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    features, labels, groups = _synthetic_rows()
    holdout = make_hash_group_holdout(groups, fraction=0.2, salt="locked-v1")
    train_indices = np.flatnonzero(~holdout)
    validation_indices = np.flatnonzero(holdout)
    calls: list[int] = []

    def checked_fit(
        probabilities: np.ndarray, fit_labels: np.ndarray, prior: np.ndarray,
    ) -> tuple[float, float]:
        assert probabilities.shape == (len(train_indices), 3)
        assert np.array_equal(fit_labels, labels[train_indices])
        assert np.allclose(prior, np.bincount(fit_labels, minlength=3) / len(fit_labels))
        calls.append(1)
        return 1.0, 0.0

    monkeypatch.setattr(validation_module, "fit_temperature_and_prior_blend", checked_fit)
    evaluate_nested_calibration_split(
        features, labels, groups, train_indices, validation_indices,
        lambda: RecordingPriorModel([]), inner_splits=3,
    )
    assert calls == [1]
