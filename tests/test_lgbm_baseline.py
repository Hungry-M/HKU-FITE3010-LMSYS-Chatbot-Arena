from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.train_lgbm_baseline import build_lgbm_classifier, prepare_pair_features


def synthetic_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.DataFrame(
        {
            "id": [11, 12],
            "prompt": ['["Write code"]', '["Summarize briefly"]'],
            "response_a": ['["```python\\nprint(1)\\n```"]', '["A short summary."]'],
            "response_b": ['["Use print."]', '["A much longer summary with detail."]'],
        }
    )
    test = pd.DataFrame(
        {
            "id": [21, 22],
            "prompt": ['["Explain"]', '["List steps"]'],
            "response_a": ['["Explanation."]', '["1. Start\\n2. Finish"]'],
            "response_b": ['["Another explanation."]', '["Start then finish."]'],
        }
    )
    return train, test


def test_feature_cache_round_trip_without_pickle(tmp_path) -> None:
    train, test = synthetic_frames()
    cache = tmp_path / "pair_features.npz"

    first_train, first_test, first_names = prepare_pair_features(train, test, cache)
    second_train, second_test, second_names = prepare_pair_features(train, test, cache)

    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_test, second_test)
    assert first_names == second_names
    with np.load(cache, allow_pickle=False) as saved:
        assert saved["feature_names"].dtype.kind == "U"
        assert saved["train_ids"].dtype.kind == "U"


def test_legacy_object_metadata_cache_is_rebuilt(tmp_path) -> None:
    train, test = synthetic_frames()
    cache = tmp_path / "pair_features.npz"
    first_train, first_test, names = prepare_pair_features(train, test, cache)
    np.savez_compressed(
        cache,
        train_features=first_train.to_numpy(),
        test_features=first_test.to_numpy(),
        feature_names=np.asarray(names, dtype=object),
        train_ids=train["id"].to_numpy(),
        test_ids=test["id"].to_numpy(),
    )

    rebuilt_train, rebuilt_test, rebuilt_names = prepare_pair_features(train, test, cache)

    pd.testing.assert_frame_equal(first_train, rebuilt_train)
    pd.testing.assert_frame_equal(first_test, rebuilt_test)
    assert names == rebuilt_names
    with np.load(cache, allow_pickle=False) as saved:
        assert saved["feature_names"].dtype.kind == "U"


def test_feature_cache_rejects_changed_training_ids(tmp_path) -> None:
    train, test = synthetic_frames()
    cache = tmp_path / "pair_features.npz"
    prepare_pair_features(train, test, cache)
    changed_train = train.copy()
    changed_train.loc[0, "id"] = 99

    with pytest.raises(ValueError, match="training IDs"):
        prepare_pair_features(changed_train, test, cache)


def test_lgbm_factory_records_effective_no_bagging_configuration() -> None:
    params = build_lgbm_classifier(trees=500, seed=42).get_params()

    assert params["subsample"] == 1.0
    assert params["subsample_freq"] == 0
