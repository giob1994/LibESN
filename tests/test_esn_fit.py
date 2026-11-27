import numpy as np
import pandas as pd
import pytest

from libesn.matgen import matrixGenerator
from libesn.esn import ESN
from libesn.esn_fit import (
    ridge, jit_ridge, ridge_penalty_check, ridgeFit, ridgeCV, qpFit, qp,
    _solve_spd, _cv_folds_prep, _cv_rss_scalar, _grid_search_scalar,
)
from libesn.validation import ShiftTimeSeriesSplit

rng = np.random.default_rng(0)


class TestRidge:
    def test_scalar_lambda_float(self):
        # regression: plain float Lambda used to raise AttributeError
        X = rng.normal(size=(60, 8))
        Y = rng.normal(size=(60, 2))
        W = ridge(X, Y, Lambda=1.0)
        assert W.shape == (9, 2)

    def test_scalar_matches_normal_equations(self):
        X = rng.normal(size=(80, 10))
        Y = rng.normal(size=(80, 3))
        lam = 0.5
        W = ridge(X, Y, Lambda=lam)
        K = X.shape[1]
        Wref = np.linalg.solve(X.T @ X / len(X) + lam * np.eye(K), X.T @ Y / len(X))
        a = Y.mean(0) - X.mean(0) @ Wref
        assert np.allclose(W, np.vstack([a, Wref]))

    def test_vector_lambda_equals_matrix_lambda(self):
        X = rng.normal(size=(80, 10))
        Y = rng.normal(size=(80, 2))
        lv = np.linspace(0.1, 1.0, 10)
        Wv = ridge(X, Y, Lambda=lv)
        Wm = ridge(X, Y, Lambda=np.diag(lv))
        assert np.allclose(Wv, Wm)

    def test_none_lambda_is_lstsq(self):
        X = rng.normal(size=(80, 10))
        Y = rng.normal(size=(80, 2))
        W = ridge(X, Y, Lambda=None)
        V = np.hstack([np.ones((80, 1)), X])
        assert np.allclose(W, np.linalg.lstsq(V, Y, rcond=None)[0])

    def test_intercept_recovery(self):
        # Lambda=None -> least squares on [1 X], recovers intercept and slopes
        X = rng.normal(size=(500, 5))
        Wtrue = rng.normal(size=5)
        a0 = 3.7
        Y = a0 + X @ Wtrue + 1e-6 * rng.normal(size=500)
        W = ridge(X, Y[:, None], Lambda=None)
        assert np.isclose(W[0, 0], a0, atol=1e-4)
        assert np.allclose(W[1:, 0], Wtrue, atol=1e-4)

    def test_1d_inputs(self):
        X = rng.normal(size=50)
        Y = rng.normal(size=50)
        W = ridge(X, Y, Lambda=0.1)
        assert W.shape == (2, 1)

    def test_shape_mismatch_raises(self):
        with pytest.raises(AssertionError):
            ridge(rng.normal(size=(10, 3)), rng.normal(size=(12, 1)), Lambda=1.0)

    def test_wrong_lambda_shape_raises(self):
        X = rng.normal(size=(10, 3))
        Y = rng.normal(size=(10, 1))
        with pytest.raises(AssertionError):
            ridge(X, Y, Lambda=np.ones(4))
        with pytest.raises(AssertionError):
            ridge(X, Y, Lambda=np.ones((4, 4)))

    def test_negative_lambda_raises(self):
        X = rng.normal(size=(10, 3))
        Y = rng.normal(size=(10, 1))
        with pytest.raises(ValueError):
            ridge(X, Y, Lambda=-1.0)

    def test_jit_ridge_wrapper(self):
        X = rng.normal(size=(50, 6))
        Y = rng.normal(size=(50, 2))
        assert np.allclose(jit_ridge(X, Y, 0.3), ridge(X, Y, Lambda=0.3))

    def test_illconditioned_fallback_no_crash(self):
        # numerically singular Gram: solver must not raise
        F = rng.normal(size=(100, 3))
        X = F @ rng.normal(size=(3, 20)) + 1e-12 * rng.normal(size=(100, 20))
        Y = rng.normal(size=(100, 1))
        W = ridge(X, Y, Lambda=1e-12)
        assert np.isfinite(W).all()


class TestSolveSpd:
    def test_spd_solve(self):
        A = rng.normal(size=(10, 10))
        A = A @ A.T + np.eye(10)
        B = rng.normal(size=(10, 3))
        assert np.allclose(_solve_spd(A, B), np.linalg.solve(A, B))

    def test_singular_falls_back(self):
        A = np.ones((5, 5))  # rank 1, PSD
        B = rng.normal(size=(5, 2))
        W = _solve_spd(A, B)
        assert W.shape == (5, 2)
        assert np.isfinite(W).all()


class TestRidgePenaltyCheck:
    def test_scalar(self):
        assert ridge_penalty_check(1.5).shape == ()

    def test_vector(self):
        L = ridge_penalty_check([0.1, 0.2])
        assert L.shape == (2,)

    def test_matrix_psd(self):
        M = np.eye(4) * 2
        assert ridge_penalty_check(M).shape == (4, 4)

    def test_negative_raises(self):
        with pytest.raises(AssertionError):
            ridge_penalty_check(-1.0)
        with pytest.raises(AssertionError):
            ridge_penalty_check([-1.0, 0.5])
        with pytest.raises(AssertionError):
            ridge_penalty_check(-np.eye(3))


@pytest.fixture(scope="module")
def esn_and_data():
    N, T = 30, 120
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
    return esn, data


class TestRidgeFit:
    def test_fit_outputs(self, esn_and_data):
        esn, data = esn_and_data
        fit = esn.fit(data, ridgeFit(np.array(1e-3)))
        assert fit['W'].shape == (esn.N + 1, 1)
        assert np.isfinite(fit['MSE'])
        assert fit['Y_fit'].shape == fit['Y'].shape
        assert np.allclose((fit['Y'] - fit['residuals']).to_numpy(), fit['Y_fit'].to_numpy())

    def test_fit_step_must_be_positive(self, esn_and_data):
        esn, data = esn_and_data
        with pytest.raises(AssertionError):
            esn.fit(data, ridgeFit(np.array(1e-3)), step=0)

    def test_fit_direct_and_multistep(self, esn_and_data):
        esn, data = esn_and_data
        fdm = esn.fitDirectMultistep(data, ridgeFit(np.array(1e-3)), steps=3)
        assert [f['s'] for f in fdm['fits']] == [1, 2, 3]
        fms = esn.fitMultistep(data, ridgeFit(np.array(1e-3)), steps=3)
        assert [f['s'] for f in fms['fits']] == [1, 2, 3]
        assert fms['W_ar'].shape == (esn.N + 1, 2)


class TestRidgeCV:
    def test_grid_cv_deterministic_and_bounded(self, esn_and_data):
        esn, data = esn_and_data
        cv1 = ridgeCV().cv(esn, data, step=1, test_size=5, min_train_size=30)
        cv2 = ridgeCV().cv(esn, data, step=1, test_size=5, min_train_size=30)
        assert cv1['optim'] == 'grid'
        assert 1e-9 <= cv1['cvLambda'] <= 1e5
        assert cv1['cvLambda'] == cv2['cvLambda']

    def test_grid_cv_matches_manual_grid(self, esn_and_data):
        esn, data = esn_and_data
        cv = ridgeCV().cv(esn, data, step=1, test_size=5, min_train_size=30,
                          lam_lo=-6, lam_hi=3, lam_n=15)
        # recompute the grid RSS independently
        from libesn.esn_states import states
        from libesn.datautils import pd_data_prep
        Z, _ = pd_data_prep(data[0])
        Y, _ = pd_data_prep(data[1])
        X0 = states(Z, map=esn.pars.smap, A=esn.pars.A, C=esn.pars.C, zeta=esn.pars.zeta,
                    rho=esn.pars.rho, gamma=esn.pars.gamma, leak=esn.pars.leak)
        X0_cv, Y_cv = X0[:-1, :], Y[1:, :]
        tscv = ShiftTimeSeriesSplit(length=X0_cv.shape[0], test_size=5, min_train_size=30)
        folds = _cv_folds_prep(X0_cv, Y_cv, tscv)
        grid = np.logspace(-6, 3, 15)
        rss = np.array([_cv_rss_scalar(folds, g) for g in grid])
        i = int(np.argmin(rss))
        # refined value must be at least as good as the best grid point
        assert _cv_rss_scalar(folds, cv['cvLambda']) <= rss[i] + 1e-12

    def test_scipy_and_pymoo_options_run(self, esn_and_data):
        esn, data = esn_and_data
        cvs = ridgeCV().cv(esn, data, step=1, test_size=5, min_train_size=30, optim='scipy')
        assert 1e-9 <= cvs['cvLambda'] <= 1e5
        cvp = ridgeCV().cv(esn, data, step=1, test_size=5, min_train_size=30, optim='pymoo')
        assert 1e-9 <= cvp['cvLambda'] <= 1e5

    def test_unknown_optim_raises(self, esn_and_data):
        esn, data = esn_and_data
        with pytest.raises(ValueError):
            ridgeCV().cv(esn, data, step=1, test_size=5, min_train_size=30, optim='nope')

    def test_cv_direct_multistep(self, esn_and_data):
        esn, data = esn_and_data
        cv = ridgeCV().cvDirectMultistep(esn, data, steps=[1, 2], test_size=5, min_train_size=30)
        assert len(cv['cvLambda']) == 2
        assert all(1e-9 <= l <= 1e5 for l in cv['cvLambda'])


class TestQp:
    def test_qp_unconstrained_matches_lstsq(self):
        X = rng.normal(size=(60, 6))
        Y = rng.normal(size=(60, 2))
        W = qp(X, Y)
        V = np.hstack([np.ones((60, 1)), X])
        assert np.allclose(W, np.linalg.lstsq(V, Y, rcond=None)[0], atol=1e-6)

    def test_qp_inequality_constraint(self):
        X = rng.normal(size=(60, 4))
        Y = rng.normal(size=(60, 1))
        K = 5
        G = -np.eye(K)  # -w <= 0 i.e. w >= 0
        h = np.zeros(K)
        W = qp(X, Y, G=G, h=h)
        assert (W >= -1e-8).all()

    def test_qpfit_runs(self, esn_and_data):
        esn, data = esn_and_data
        fit = esn.fit(data, qpFit())
        assert fit['W'].shape == (esn.N + 1, 1)
        assert fit['Y_fit'].shape == (120, 1)
        assert np.isfinite(fit['MSE'])
        assert np.allclose(fit['Y'] - fit['residuals'], fit['Y_fit'])
