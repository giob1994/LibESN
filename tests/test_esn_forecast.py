import numpy as np
import pytest

from libesn.matgen import matrixGenerator
from libesn.esn import ESN
from libesn.esn_fit import ridgeFit
from libesn.esn_forecast import (
    forecast, autonomousForecast, forecastMultistep, forecastDirectMultistep,
)

N, T = 30, 120


@pytest.fixture(scope="module")
def esn_data_fit():
    esn = ESN(
        None, smap=np.tanh,
        A=matrixGenerator((N, N), dist='normal', sparsity=0.3, normalize='eigen', seed=1),
        C=matrixGenerator((N, 2), dist='uniform', sparsity=0.3, seed=2),
        zeta=np.zeros(N), rho=0.9, gamma=1.0, leak=0.3,
    )
    t = np.arange(T)
    data = (
        np.column_stack([np.sin(t / 5), np.cos(t / 7)]),
        np.sin(t / 5 + 0.5)[:, None],
    )
    fit = esn.fit(data, ridgeFit(np.array(1e-3)))
    return esn, data, fit


class TestForecast:
    def test_forecast_shape_and_values(self, esn_data_fit):
        esn, data, fit = esn_data_fit
        Zf = data[0][-10:]
        fc = forecast(esn, Zf, fit)
        assert fc['forecast'].shape == (11, 1)
        # init defaults to last collected state
        assert np.allclose(fc['init'], fit['states'][-1, :])

    def test_autonomous_forecast(self, esn_data_fit):
        # autonomousForecast needs a self-driven fit: target dim == input dim
        esn, data, _ = esn_data_fit
        Z = data[0]
        self_data = (Z, Z)  # target = input, so W maps states -> inputs
        sfit = esn.fit(self_data, ridgeFit(np.array(1e-3)))
        af = autonomousForecast(esn, sfit, steps=5)
        assert af['forecast'].shape == (5, 2)
        assert af['forecast_index'] == [1, 2, 3, 4, 5]
        with pytest.raises(ValueError):
            autonomousForecast(esn, sfit, steps=0)
        # mismatched fit (W has 1 column, K=2) gives a clear assertion error
        fit = esn.fit(data, ridgeFit(np.array(1e-3)))
        with pytest.raises(AssertionError):
            autonomousForecast(esn, fit, steps=5)

    def test_forecast_multistep(self, esn_data_fit):
        esn, data, _ = esn_data_fit
        fms = esn.fitMultistep(data, ridgeFit(np.array(1e-3)), steps=3)
        fc = forecastMultistep(esn, data[0][-6:], fms)
        assert len(fc['forecast']) == 7  # init + 6 forecast steps
        assert fc['forecast'][0].shape == (3, 1)

    def test_forecast_direct_multistep(self, esn_data_fit):
        esn, data, _ = esn_data_fit
        fdm = esn.fitDirectMultistep(data, ridgeFit(np.array(1e-3)), steps=3)
        fc = forecastDirectMultistep(esn, data[0][-6:], fdm)
        assert len(fc['forecast']) == 7
        assert fc['forecast'][0].shape == (3, 1)

    def test_step1_forecast_matches_direct(self, esn_data_fit):
        esn, data, fit = esn_data_fit
        Zf = data[0][-5:]
        fc = forecast(esn, Zf, fit)
        fdm = esn.fitDirectMultistep(data, ridgeFit(np.array(1e-3)), steps=1)
        fcd = forecastDirectMultistep(esn, Zf, fdm)
        # first forecast row of direct multistep (step 1) uses Xf[0] = init state
        assert np.allclose(fc['forecast'][0], fcd['forecast'][0][0])
