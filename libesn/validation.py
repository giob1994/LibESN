import numpy as np

class ShiftTimeSeriesSplit:
    def __init__(
        self,
        length,
        test_size=1,
        min_train_size=1,
        max_train_size=np.inf,
        overlap=False,
    ):
        assert length >= 1, "Sample length must be a positive integer"
        assert test_size >= 1, "Test set size must be a positive integer"

        assert min_train_size > 0
        if not max_train_size is None:
            assert max_train_size > 0, "Maximum train set size must be a positive integer"
            assert max_train_size >= min_train_size, "Maximum train set size must be greater or equal to minimum split size"

        assert overlap is True or overlap is False, "Overlap must be a boolean"

        self.length = length

        self.test_size = test_size
        self.min_train_size = min_train_size
        self.max_train_size = max_train_size
        self.overlap = overlap

        self.n_splits = self._compute_n_splits()
        if self.n_splits < 1:
            raise ValueError("ShiftTimeSeriesSplit: no valid splits for the given parameters")

    def _compute_n_splits(self):
        T = self.length
        if self.overlap:
            n_splits = T - self.min_train_size - self.test_size + 1
        else:
            m = T - self.min_train_size
            n_splits = int(np.floor(m / self.test_size))
            if self.test_size == 1:
                n_splits -= 1
        return n_splits

    def _rolling_window(self):
        # a finite max_train_size yields rolling windows, otherwise expanding
        return (self.max_train_size is not None) and bool(np.isfinite(self.max_train_size))

    def _splits(self):
        flag_mss = self._rolling_window()

        t_i = self.min_train_size
        for _ in range(self.n_splits):
            v_i = self.max_train_size if flag_mss else t_i
            start_idx = max(0, t_i - v_i) if flag_mss else 0

            yield list(range(start_idx, t_i)), list(range(t_i, t_i + self.test_size))

            if self.overlap:
                t_i += 1
            else:
                t_i += self.test_size

    def split(self):
        return tuple(self._splits())

    def __iter__(self):
        self._iter = self._splits()
        return self

    def __next__(self):
        return next(self._iter)
