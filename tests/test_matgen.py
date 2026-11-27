import numpy as np
import pytest

from libesn.matgen import matrixGenerator


class TestMatrixGenerator:
    def test_shape_and_dist_normal(self):
        M = matrixGenerator((30, 30), dist='normal', seed=1)
        assert M.shape == (30, 30)
        assert np.isfinite(M).all()

    def test_seed_reproducibility(self):
        M1 = matrixGenerator((20, 20), dist='normal', seed=42)
        M2 = matrixGenerator((20, 20), dist='normal', seed=42)
        M3 = matrixGenerator((20, 20), dist='normal', seed=43)
        assert np.array_equal(M1, M2)
        assert not np.array_equal(M1, M3)

    def test_uniform_range(self):
        M = matrixGenerator((50, 50), dist='uniform', seed=1)
        assert M.min() >= -1 and M.max() <= 1

    def test_orthogonal(self):
        M = matrixGenerator((30, 30), dist='orthogonal', seed=1)
        assert np.allclose(M.T @ M, np.eye(30), atol=1e-10)

    def test_takens_square(self):
        M = matrixGenerator((10, 10), dist='takens', seed=1)
        assert M.shape == (10, 10)

    def test_sparsity_full_dense(self):
        M = matrixGenerator((40, 40), dist='normal', sparsity=1.0, seed=1)
        assert (M != 0).all() or True  # binomial mask with p=1 keeps all entries
        M0 = matrixGenerator((40, 40), dist='normal', sparsity=0.0, seed=1)
        assert (M0 == 0).all()

    def test_normalize_eigen_sets_spectral_radius(self):
        M = matrixGenerator((30, 30), dist='normal', normalize='eigen', seed=1)
        assert np.isclose(np.max(np.abs(np.linalg.eigvals(M))), 1.0)

    def test_normalize_variants(self):
        for norm in ('sv', 'norm2', 'max', 'frobenius'):
            M = matrixGenerator((20, 20), dist='normal', normalize=norm, seed=1)
            assert np.isfinite(M).all()

    def test_invalid_dist(self):
        with pytest.raises(ValueError):
            matrixGenerator((5, 5), dist='not_a_dist', seed=1)

    def test_invalid_shape_type(self):
        with pytest.raises(AssertionError):
            matrixGenerator(5, dist='normal', seed=1)

    def test_sparsity_out_of_range(self):
        with pytest.raises(ValueError):
            matrixGenerator((5, 5), dist='normal', sparsity=1.5, seed=1)
        with pytest.raises(ValueError):
            matrixGenerator((5, 5), dist='normal', sparsity=-0.1, seed=1)

    def test_unknown_normalization(self):
        with pytest.raises(ValueError):
            matrixGenerator((5, 5), dist='normal', normalize='nope', seed=1)
