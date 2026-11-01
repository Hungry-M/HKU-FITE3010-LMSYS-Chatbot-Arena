from __future__ import annotations

import numpy as np

from arena.text_features import decode_text, pair_features, response_stats


def test_decode_json_list_text() -> None:
    assert decode_text('["first line", "second line"]') == "first line\nsecond line"


def test_response_stats_detect_code_and_refusal() -> None:
    stats = response_stats(
        ["```python\nprint(1)\n```\nI cannot help with that."]
    )
    assert stats.loc[0, "code_fences"] == 1.0
    assert stats.loc[0, "refusal_count"] >= 1.0


def test_pair_features_are_numeric_and_orientation_consistent() -> None:
    features, names = pair_features(
        ['["Explain test"]'],
        ['["A longer response with details."]'],
        ['["Short."]'],
    )
    assert features.shape == (1, len(names))
    assert np.isfinite(features.to_numpy()).all()
    assert features.loc[0, "absdiff_chars"] == features.loc[0, "diff_chars"]
