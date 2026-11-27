import numpy as np
import pytest
from types import SimpleNamespace

from libesn.matgen import matrixGenerator
from libesn.esn import ESN


@pytest.fixture
def esn():
    return ESN(
        None, smap=np.tanh,
        A=matrixGenerator((10, 10), seed=1),
        C=matrixGenerator((10, 2), seed=2),
        zeta=np.zeros(10), rho=0.5, gamma=1.0, leak=0.0,
    )


class TestESNSetup:
    def test_setup_with_plain_dicts(self, esn):
        # regression: used to raise AttributeError on plain dicts
        esn.setup(
            A={"shape": (12, 12), "dist": "normal", "sparsity": 0.2, "normalize": "eigen", "seed": 7},
            C={"shape": (12, 3), "dist": "uniform", "sparsity": 0.5, "seed": 8},
            zeta={"shape": (12,), "dist": "normal", "seed": 9},
            rho=0.7, gamma=1.5, leak=0.2,
        )
        assert esn.pars.A.shape == (12, 12)
        assert esn.pars.C.shape == (12, 3)
        assert esn.pars.zeta.shape == (12,)
        assert esn.pars.rho == 0.7
        assert np.isclose(np.max(np.abs(np.linalg.eigvals(esn.pars.A))), 1.0)

    def test_setup_with_attribute_objects(self, esn):
        esn.setup(
            A=SimpleNamespace(shape=(8, 8), dist="normal", sparsity=None, normalize="eigen",
                              options=None, seed=3),
            C=SimpleNamespace(shape=(8, 2), dist="uniform", sparsity=0.5, normalize=None,
                              options=None, seed=4),
        )
        assert esn.pars.A.shape == (8, 8)
        assert esn.pars.C.shape == (8, 2)

    def test_setup_defaults(self, esn):
        # minimal dicts: only shape required
        esn.setup(A={"shape": (6, 6)}, C={"shape": (6, 1)})
        assert esn.pars.A.shape == (6, 6)


class TestESNPrint:
    def test_print_runs(self, esn, capsys):
        # regression: used to print nothing
        esn.print()
        out = capsys.readouterr().out
        assert "ESN" in out and "rho" in out
