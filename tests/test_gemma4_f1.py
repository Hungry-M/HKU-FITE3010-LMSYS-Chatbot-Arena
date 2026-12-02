import numpy as np

from arena.gemma4_f0_plan import F0Epoch, average_answer_orders, ddp_batch
from arena.llm_f0 import F1_COUNTS


def test_f1_final_single_row_keeps_both_ddp_workers_in_backward():
    epoch = F0Epoch(F1_COUNTS[0], 16, 42)
    assert epoch.updates == 1912
    step = epoch.updates - 1
    left, count, contributes = ddp_batch(epoch, step, rank=0, world_size=2)
    right, right_count, right_contributes = ddp_batch(epoch, step, rank=1, world_size=2)
    assert count == right_count == 1 and contributes and not right_contributes
    np.testing.assert_array_equal(left, epoch.order[-1:])
    np.testing.assert_array_equal(right, left)


def test_average_answer_orders_reverses_winners_and_leaves_tie():
    ab = np.array([[.6, .3, .1], [.2, .3, .5]], dtype=np.float32)
    ba = np.array([[.4, .4, .2], [.1, .3, .6]], dtype=np.float32)
    result = average_answer_orders(ab, ba)
    np.testing.assert_allclose(result, [[.5, .35, .15], [.25, .2, .55]])
    assert result.dtype == np.float64
