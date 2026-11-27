import numpy as np
import pytest

from libesn.datasets import lorenz, mackey_glass, nb_lorenz, nb_mackey_glass


class TestDatasets:
    def test_lorenz_shape(self):
        d = lorenz(10.0, 28.0, 8 / 3, np.array([1.0, 1.0, 1.0]), 0.01, 5.0)
        assert d.shape == (500, 3)
        assert np.isfinite(d).all()

    def test_nb_lorenz_matches_base(self):
        args = (10.0, 28.0, 8 / 3, np.array([1.0, 1.0, 1.0]), 0.01, 2.0)
        assert np.allclose(nb_lorenz(*args), lorenz(*args))

    def test_mackey_glass_shape(self):
        x = mackey_glass(0.2, 0.1, 17.0, 10.0, 1.2, 0.1, 50.0)
        assert x.shape == (500,)
        assert np.isfinite(x).all()

    def test_nb_mackey_glass_matches_base(self):
        args = (0.2, 0.1, 17.0, 10.0, 1.2, 0.1, 20.0)
        assert np.allclose(nb_mackey_glass(*args), mackey_glass(*args))
