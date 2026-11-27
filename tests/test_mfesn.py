import numpy as np
import pandas as pd
import pytest

from libesn.matgen import matrixGenerator
from libesn.esn import ESN
from libesn.mfesn import MFESN
from libesn.esn_fit import ridge
from libesn.mfesn_fit import mfRidgeFit, mfRidgeCV, mfridge, jit_kron_mfridge
from libesn.mfesn_states import mf_dt_states, mf_dt_states_to_matrix
from libesn.mfesn_forecast import mfForecast, mfNowcast, mfDirectHighFreqForecast
from libesn.datetime import closest_past_date

rng = np.random.default_rng(1)


def make_esn(N, K, seed):
    return ESN(
        None, smap=np.tanh,
        A=matrixGenerator((N, N), dist='normal', sparsity=0.3, normalize='eigen', seed=seed),
        C=matrixGenerator((N, K), dist='uniform', sparsity=0.5, seed=seed + 1),
        zeta=np.zeros(N), rho=0.8, gamma=1.0, leak=0.2,
    )


@pytest.fixture(scope="module")
def mf_setup():
    m_idx = pd.date_range("2000-01-31", periods=120, freq="ME")
    q_idx = pd.date_range("2000-03-31", periods=40, freq="QE")
    Z_m = pd.DataFrame({"a": np.sin(np.arange(120) / 6), "b": np.cos(np.arange(120) / 9)}, index=m_idx)
    Y_q = pd.DataFrame({"gdp": np.sin(np.arange(40) / 2 + 0.3)}, index=q_idx)
    esn_m = make_esn(20, 2, seed=3)
    esn_q = make_esn(10, 1, seed=5)
    mfm = MFESN((esn_m, esn_q), states_join="align")
    train_data = ((Z_m.iloc[:100], Y_q.iloc[:33]), Y_q.iloc[:33])
    test_data = (Z_m.iloc[100:], Y_q.iloc[33:])
    return mfm, train_data, test_data, (Z_m, Y_q)


class TestMFESNClass:
    def test_construction(self, mf_setup):
        mfm, *_ = mf_setup
        assert mfm.size == 2
        assert mfm.N == [20, 10]
        assert mfm.M == 30
        assert mfm.states_N == [20, 10]

    def test_states_join_validation(self):
        with pytest.raises(AssertionError):
            MFESN((make_esn(5, 1, 1),), states_join="nope")

    def test_lagstack_states_N(self):
        mfm = MFESN((make_esn(6, 1, 1), make_esn(4, 1, 2)), states_join="lagstack", states_lags=[1, 2])
        assert mfm.states_N == [12, 12]


class TestMfStates:
    def test_mf_dt_states(self, mf_setup):
        mfm, train_data, _, (Z_m, Y_q) = mf_setup
        from libesn.datautils import pd_data_prep
        Z, Z_dates = pd_data_prep(train_data[0])
        X = mf_dt_states(Z, mfm, dates=Z_dates)
        assert len(X) == 2
        assert X[0].shape == (100, 20)
        assert X[1].shape == (33, 10)
        assert X[0].index.equals(Z_dates[0])

    def test_align_matrix(self, mf_setup):
        mfm, train_data, _, (Z_m, Y_q) = mf_setup
        from libesn.datautils import pd_data_prep
        Z, Z_dates = pd_data_prep(train_data[0])
        Y, Y_dates = pd_data_prep(train_data[1])
        X = mf_dt_states(Z, mfm, dates=Z_dates)
        mfX, mfX_dates = mf_dt_states_to_matrix(X, Y_dates, "align")
        assert mfX.shape == (33, 30)
        # block 0 (monthly model): closest past month-end to each quarter-end
        cpd, _ = closest_past_date(Z_dates[0], Y_dates[0])
        assert np.allclose(mfX[0, :20], X[0].loc[cpd].to_numpy())
        # block 1 (quarterly model): exact match
        assert np.allclose(mfX[0, 20:], X[1].loc[Y_dates[0]].to_numpy())

    def test_lagstack_matrix(self):
        # regression: used to raise TypeError / misplace blocks
        idx1 = pd.date_range("2000-01-01", periods=20, freq="MS")
        idx2 = pd.date_range("2000-01-01", periods=40, freq="MS")
        S1 = pd.DataFrame(np.arange(20 * 6).reshape(20, 6).astype(float), index=idx1)
        S2 = pd.DataFrame(100 + np.arange(40 * 4).reshape(40, 4).astype(float), index=idx2)
        mfX, _ = mf_dt_states_to_matrix([S1, S2], idx1, "lagstack", [1, 2])
        assert mfX.shape == (20, 6 * 2 + 4 * 3)
        # model 1: block at 0:6, one lag at 6:12
        cpd5, k5 = closest_past_date(idx1, idx1[5])
        assert np.allclose(mfX[5, 0:6], S1.iloc[k5].to_numpy())
        assert np.allclose(mfX[5, 6:12], S1.iloc[k5 - 1].to_numpy())
        # model 2: block at 12:16, lags at 16:20 and 20:24
        cpd5b, k5b = closest_past_date(idx2, idx1[5])
        assert np.allclose(mfX[5, 12:16], S2.iloc[k5b].to_numpy())
        assert np.allclose(mfX[5, 16:20], S2.iloc[k5b - 1].to_numpy())
        assert np.allclose(mfX[5, 20:24], S2.iloc[k5b - 2].to_numpy())
        # row 0: not enough history for lags -> NaN, no wraparound
        assert np.isnan(mfX[0, 6:12]).all()


class TestMfRidge:
    def test_scalar_equals_ridge(self):
        X = rng.normal(size=(50, 8))
        Y = rng.normal(size=(50, 2))
        assert np.allclose(mfridge(X, Y, Lambda=np.array(0.5), N=[8]), ridge(X, Y, Lambda=0.5))

    def test_block_vector_equals_expanded_ridge(self):
        X = rng.normal(size=(50, 8))
        Y = rng.normal(size=(50, 2))
        W1 = mfridge(X, Y, Lambda=np.array([0.3, 0.7]), N=[5, 3])
        W2 = ridge(X, Y, Lambda=np.array([0.3] * 5 + [0.7] * 3))
        assert np.allclose(W1, W2)

    def test_jit_wrapper(self):
        X = rng.normal(size=(40, 6))
        Y = rng.normal(size=(40, 1))
        assert np.allclose(jit_kron_mfridge(X, Y, [0.2, 0.4], [4, 2]),
                           mfridge(X, Y, Lambda=[0.2, 0.4], N=[4, 2]))

    def test_bad_N_raises(self):
        X = rng.normal(size=(40, 6))
        Y = rng.normal(size=(40, 1))
        with pytest.raises(AssertionError):
            mfridge(X, Y, Lambda=[0.1, 0.2], N=[4, 4])  # sum != Kx


class TestMfFit:
    def test_fit(self, mf_setup):
        mfm, train_data, _, _ = mf_setup
        fit = mfm.fit(train_data, mfRidgeFit(1e-3))
        assert fit['W'].shape == (mfm.M + 1, 1)
        assert np.isfinite(fit['MSE'])
        assert fit['mf_X'].shape[1] == mfm.M

    def test_fit_direct_multistep(self, mf_setup):
        mfm, train_data, _, _ = mf_setup
        fit = mfm.fitDirectMultistep(train_data, mfRidgeFit(1e-3), steps=2)
        assert [f['s'] for f in fit['fits']] == [1, 2]

    def test_fit_multistep(self, mf_setup):
        mfm, train_data, _, _ = mf_setup
        fit = mfm.fitMultistep(train_data, mfRidgeFit(1e-3), steps=2)
        assert [f['s'] for f in fit['fits']] == [1, 2]
        assert all(np.isfinite(f['MSE']) for f in fit['fits'])

    def test_fit_direct_highfreq(self, mf_setup):
        mfm, train_data, _, _ = mf_setup
        fit = mfm.fitDirectHighFreq(train_data, mfRidgeFit([[1e-3, 1e-3, 1e-3]]),
                                    freqratio=3, steps=0)
        assert len(fit['fits']) == 1
        assert len(fit['fits'][0]['freq_fits']) == 3
        assert all(np.isfinite(ff['MSE']) for ff in fit['fits'][0]['freq_fits'])


class TestMfCV:
    def test_cv_grid_deterministic(self, mf_setup):
        mfm, train_data, _, _ = mf_setup
        cv1 = mfRidgeCV().cv(mfm, train_data, step=1, test_size=3, min_train_size=20)
        cv2 = mfRidgeCV().cv(mfm, train_data, step=1, test_size=3, min_train_size=20)
        assert cv1['optim'] == 'grid'
        assert np.allclose(cv1['cvLambda'], cv2['cvLambda'])
        assert len(cv1['cvLambda']) == 2
        assert np.all(np.asarray(cv1['cvLambda']) > 0)

    def test_cv_scipy_option(self, mf_setup):
        mfm, train_data, _, _ = mf_setup
        cv = mfRidgeCV().cv(mfm, train_data, step=1, test_size=3, min_train_size=20, optim='scipy')
        assert np.all(np.asarray(cv['cvLambda']) > 0)

    def test_cv_highfreq(self, mf_setup):
        mfm, train_data, _, _ = mf_setup
        cv = mfRidgeCV().cvHighFreq(mfm, train_data, freqratio=3, steps=0,
                                    test_size=3, min_train_size=20)
        assert len(cv['cvLambda']) == 1  # one step (s=0)
        assert len(cv['cvLambda'][0]['L']) == 3  # freqratio
        assert np.all(np.asarray(cv['cvLambda'][0]['L']) > 0)


class TestMfForecast:
    def test_mfforecast(self, mf_setup):
        mfm, train_data, test_data, _ = mf_setup
        fit = mfm.fit(train_data, mfRidgeFit(1e-3))
        fc = mfForecast(mfm, test_data, fit)
        assert fc['forecast'].shape[1] == 1
        assert np.isfinite(fc['forecast'].to_numpy()).all()

    def test_mfnowcast_terminal(self, mf_setup):
        mfm, train_data, test_data, _ = mf_setup
        fit_hf = mfm.fitDirectHighFreq(train_data, mfRidgeFit([[1e-3, 1e-3, 1e-3]]),
                                       freqratio=3, steps=0)
        nowc = mfNowcast(mfm, test_data, fit_hf, freqs=['ME'], terminal=True)
        assert nowc['nowcast'].shape == (1, 1)
        assert np.isfinite(nowc['nowcast'].to_numpy()).all()

    def test_mf_hf_forecast_terminal_no_crash(self, mf_setup):
        # regression: UnboundLocalError when fit has only s=0 (nowcast) fits
        mfm, train_data, test_data, _ = mf_setup
        fit_hf = mfm.fitDirectHighFreq(train_data, mfRidgeFit([[1e-3, 1e-3, 1e-3]]),
                                       freqratio=3, steps=0)
        out = mfDirectHighFreqForecast(mfm, test_data, fit_hf, freqs=['ME'], terminal=True)
        assert 'forecast' in out
