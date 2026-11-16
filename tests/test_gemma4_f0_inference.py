import math

import pandas as pd
import pytest

from arena.data import ID_COLUMN, LABEL_COLUMNS
from arena.gemma4_f0_inference import collect_shards
from scripts.evaluate_f0_gemma import WEIGHTS, compare


def predictions(ids, rows):
    frame = pd.DataFrame(rows, columns=LABEL_COLUMNS)
    frame.insert(0, ID_COLUMN, ids)
    return frame


def test_swap_and_blend_align_by_id_and_preserve_tie(tmp_path):
    ids = [41, 18, 69]
    validation = pd.DataFrame({ID_COLUMN: ids, "label": [0, 1, 2]})
    ab = predictions(ids, [[.6, .2, .2], [.3, .6, .1], [.2, .2, .6]])
    ba = predictions(ids[::-1], [[.1, .1, .8], [.8, .1, .1], [.1, .8, .1]])
    e1 = predictions(ids, [[.4, .3, .3], [.3, .4, .3], [.3, .3, .4]])

    ba.iloc[::2].to_csv(tmp_path / "ba-rank-0.csv", index=False)
    ba.iloc[1::2].to_csv(tmp_path / "ba-rank-1.csv", index=False)
    merged = tmp_path / "merged.csv"
    collect_shards(validation, tmp_path, "ba", 2, merged)
    ba = pd.read_csv(merged)
    assert list(ba[ID_COLUMN]) == ids

    result = compare(validation, e1, ab, ba)
    assert result["gemma_ba_aligned_log_loss"] == pytest.approx(-math.log(.8))
    assert result["gemma_swap_average_log_loss"] == pytest.approx(-math.log(.7))
    assert result["blend_gemma_inputs"] == "swap_average"
    assert tuple(row["e1_weight"] for row in result["blend"]) == WEIGHTS
    assert result["f0_best"]["e1_weight"] == 0
    assert result["blend"][-1]["log_loss"] == result["e1_log_loss"]
    with pytest.raises(ValueError, match="IDs"):
        compare(validation, e1, ab, ba.iloc[:-1])
