from __future__ import annotations

import numpy as np

from arena.splits import make_group_folds


def test_group_folds_keep_each_group_in_one_fold() -> None:
    groups = np.repeat(np.arange(100), 3)
    labels = np.tile([0, 1, 2], 100)
    folds = make_group_folds(groups, labels, n_splits=5, seed=11)

    assert len(np.unique(folds)) == 5
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 1
