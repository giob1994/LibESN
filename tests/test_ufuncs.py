import numpy as np
import pytest

from libesn.ufuncs import (
    identity, radbas, retanh, softplus, vech, matrh,
    nb_identity, nb_radbas, nb_retanh, nb_softplus, nb_vech, nb_matrh,
)


class TestBaseUfuncs:
    def test_identity(self):
        x = np.linspace(-3, 3, 25)
        assert np.array_equal(identity(x), x)

    def test_radbas(self):
        x = np.linspace(-3, 3, 25)
        assert np.allclose(radbas(x), np.exp(-x ** 2))

    def test_retanh(self):
        x = np.linspace(-3, 3, 25)
        assert np.allclose(retanh(x), np.tanh(np.maximum(x, 0)))

    def test_softplus(self):
        x = np.linspace(-30, 30, 25)
        assert np.allclose(softplus(x), np.log(1 + np.exp(x)))
        assert np.all(softplus(x) >= 0)

    def test_softplus_large_args_stable(self):
        # regression: naive log(1+exp(A)) overflows to inf for A >~ 710
        x = np.array([-1000.0, -100.0, 0.0, 100.0, 1000.0])
        out = softplus(x)
        assert np.isfinite(out).all()
        # softplus(x) ~ max(x, 0) for large |x|
        assert np.allclose(out[3:], x[3:])
        assert out[0] < 1e-10 and out[1] < 1e-10
        assert np.isclose(out[2], np.log(2))
        assert np.allclose(nb_softplus(x), out)

    def test_vech_matrh_roundtrip(self):
        # vech/matrh operate on the lower triangle, column-wise
        rng = np.random.default_rng(0)
        V = np.tril(rng.normal(size=(6, 6)))
        v = vech(V)
        assert len(v) == 6 * 7 // 2
        assert np.allclose(matrh(v, 6), V)
        # column-wise ordering of the lower triangle
        assert np.allclose(v, np.concatenate([V[n:, n] for n in range(6)]))


class TestNbUfuncs:
    def test_nb_matches_base(self):
        x = np.linspace(-3, 3, 25)
        assert np.array_equal(nb_identity(x), identity(x))
        assert np.allclose(nb_radbas(x), radbas(x))
        assert np.allclose(nb_retanh(x), retanh(x))
        assert np.allclose(nb_softplus(x), softplus(x))

    def test_nb_vech_matrh(self):
        rng = np.random.default_rng(1)
        V = np.tril(rng.normal(size=(5, 5)))
        assert np.allclose(nb_vech(V), vech(V))
        assert np.allclose(nb_matrh(vech(V), 5), matrh(vech(V), 5))

    def test_nb_scalar(self):
        assert nb_identity(1) == 1
        assert np.isclose(nb_radbas(2), np.exp(-4))
