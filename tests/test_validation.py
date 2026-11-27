import numpy as np
import pytest

from libesn.validation import ShiftTimeSeriesSplit


class TestShiftTimeSeriesSplit:
    def test_split_equals_iter_expanding(self):
        tscv = ShiftTimeSeriesSplit(length=30, test_size=2, min_train_size=5)
        assert tscv.split() == tuple(iter(tscv))

    def test_split_equals_iter_rolling(self):
        tscv = ShiftTimeSeriesSplit(length=30, test_size=2, min_train_size=5, max_train_size=10)
        assert tscv.split() == tuple(iter(tscv))

    def test_split_equals_iter_overlap(self):
        tscv = ShiftTimeSeriesSplit(length=30, test_size=1, min_train_size=5, overlap=True)
        assert tscv.split() == tuple(iter(tscv))

    def test_reused_iterator_resets(self):
        tscv = ShiftTimeSeriesSplit(length=30, test_size=2, min_train_size=5)
        it = iter(tscv)
        n1 = sum(1 for _ in it)
        n2 = sum(1 for _ in it)
        assert n1 == n2 == tscv.n_splits

    def test_rolling_window_sizes(self):
        tscv = ShiftTimeSeriesSplit(length=30, test_size=2, min_train_size=5, max_train_size=10)
        train_sizes = [len(tr) for tr, _ in tscv.split()]
        assert train_sizes[:3] == [5, 7, 9]
        assert all(s == 10 for s in train_sizes[3:])

    def test_expanding_window_sizes(self):
        tscv = ShiftTimeSeriesSplit(length=30, test_size=2, min_train_size=5)
        train_sizes = [len(tr) for tr, _ in tscv.split()]
        assert train_sizes == [5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27][:len(train_sizes)]

    def test_test_size_one_count(self):
        tscv = ShiftTimeSeriesSplit(length=20, test_size=1, min_train_size=5)
        folds = tscv.split()
        # n_splits = T - min_train_size - 1
        assert len(folds) == 20 - 5 - 1
        assert all(len(te) == 1 for _, te in folds)

    def test_overlap_count(self):
        tscv = ShiftTimeSeriesSplit(length=20, test_size=2, min_train_size=5, overlap=True)
        assert len(tscv.split()) == 20 - 5 - 2 + 1

    def test_indices_are_contiguous_and_ordered(self):
        tscv = ShiftTimeSeriesSplit(length=25, test_size=3, min_train_size=6)
        prev_end = 0
        for tr, te in tscv.split():
            assert tr == list(range(tr[0], tr[-1] + 1))
            assert te == list(range(te[0], te[-1] + 1))
            assert tr[-1] < te[0]
            assert te[0] >= prev_end
            prev_end = te[-1] + 1

    def test_invalid_params(self):
        with pytest.raises(AssertionError):
            ShiftTimeSeriesSplit(length=0)
        with pytest.raises(AssertionError):
            ShiftTimeSeriesSplit(length=10, test_size=0)
        with pytest.raises(AssertionError):
            ShiftTimeSeriesSplit(length=10, min_train_size=0)
        with pytest.raises(AssertionError):
            ShiftTimeSeriesSplit(length=10, min_train_size=8, max_train_size=5)

    def test_no_valid_splits_raises(self):
        with pytest.raises(ValueError):
            ShiftTimeSeriesSplit(length=5, test_size=2, min_train_size=4)
