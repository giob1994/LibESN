from typing import Union

import numpy as np
from numpy import linalg as npLA
import scipy.linalg
import scipy.optimize
# from numba import njit
from cvxopt import matrix as cvx_matrix
from cvxopt import solvers as cvx_solvers
from cvxopt import matrix, solvers
from pymoo.algorithms.soo.nonconvex.pattern import PatternSearch
from pymoo.problems.functional import FunctionalProblem
from pymoo.optimize import minimize
# from pymoo.factory import get_termination

from libesn.datautils import * 
from libesn.validation import *
from libesn.esn import ESN
from libesn.esn_states import states, generate

"""Fitting methods for ESN models defined in `libesn.esn`."""

# PROTOTYPE
class esnFitMethod:
    """Prototype for fitting methods for ESN models."""
    def fit(self) -> None:
        """Fit an ESN model to training data."""
        pass

    def fitMultistep(self) -> None:
        """Fit an ESN model to training data using an **autonomous** multistep approach."""
        pass

    def fitDirectMultistep(self) -> None:
        """Fit an ESN model to training data using a **direct** multistep approach."""
        pass

# RIDGE
class ridgeFit(esnFitMethod):
    """Ridge regression."""

    Lambda: Union[float, np.ndarray]
    r"""
    Ridge penalty. Can be a scalar, a vector or a matrix. 
    If a vector, it must have length $N$, equal tot the number of states in the ESN model. 
    If a matrix, it must be square and have the shape $N \times N$.
    """

    def __init__(self, Lambda) -> None:
        """Initialize the ridge regression method with penalty `Lambda`."""
        # parameter check
        if type(Lambda) in [tuple, list]:
            L = []
            for i, L0 in enumerate(Lambda):
                try:
                    L.append(ridge_penalty_check(L0))
                except:
                    raise ValueError(f"Lambda failed check at index {i}")
        else:
            try:
                L = ridge_penalty_check(Lambda)
            except:
                raise ValueError("Lambda failed check")
            
        self.Lambda = L
        
    def fit(
        self, 
        model: ESN, 
        train_data: Union[tuple, list], 
        step=1,
        **kwargs
    ) -> dict:
        # unwrap
        inputs, targets = train_data

        # prepare data
        Z, Z_dates = pd_data_prep(inputs)
        Y, Y_dates = pd_data_prep(targets)

        # check penalty
        assert not type(self.Lambda) in [tuple, list], "Lambda can not be a tuple or list in method fit()"

        # handle kwargs
        init = None if not 'init' in kwargs.keys() else kwargs['init']
        burnin = 0 if not 'burnin' in kwargs.keys() else kwargs['burnin']
        assert burnin >= 0, "burnin must be a non-negative integer"

        # handle steps
        if not type(step) is int:
            raise ValueError("steps must be an integer or a tuple, list or range of integers")
        assert step >= 1, "step must be a positive integer"

        # collect states
        model_states = states(
            Z, 
            map=model.pars.smap, 
            A=model.pars.A, C=model.pars.C, zeta=model.pars.zeta, 
            rho=model.pars.rho, gamma=model.pars.gamma, leak=model.pars.leak, 
            init=init
        )

        # slice burn-in periods
        X0 = model_states[burnin:,]
        Y = Y[burnin:,]
        Y_dates = Y_dates[burnin:,]

        # fit
        W = ridge(X=X0[0:(-step),:], Y=Y[step:,:], Lambda=self.Lambda)

        # outputs
        T = X0.shape[0]-step
        X = np.hstack((np.ones((T, 1)), X0[0:(-step),:]))
        Y = pd.DataFrame(data=Y[step:,:], index=Y_dates[step:])
        Y_fit = pd.DataFrame(data=(X @ W), index=Y_dates[step:])
        residuals = Y - Y_fit
        MSE = np.mean(np.square(residuals.to_numpy()))

        return({
            'model': "ESN",
            'method': "ridgeFit",
            'W': W,
            'states': model_states,
            'X': X,
            'Y': Y,
            'Y_fit': Y_fit,
            'residuals': residuals,
            'MSE': MSE,
            # method info
            'Lambda': self.Lambda,
            # additional info
            'init': init,
            'burnin': burnin,
        })

    def fitMultistep(
        self, 
        model: ESN, 
        train_data: Union[tuple, list], 
        steps=1,
        **kwargs
    ) -> dict:
        # unwrap
        inputs, targets = train_data

        # prepare data
        Z, Z_dates = pd_data_prep(inputs)
        Y, Y_dates = pd_data_prep(targets)

        # handle kwargs
        init = None if not 'init' in kwargs.keys() else kwargs['init']
        burnin = 0 if not 'burnin' in kwargs.keys() else kwargs['burnin']
        assert burnin >= 0, "burnin must be a non-negative integer"

        Lambda_ar = None if not 'Lambda_ar' in kwargs.keys() else np.array(kwargs['Lambda_ar'])

        # handle steps
        if type(steps) is int:
            steps = range(1, steps+1)
        elif type(steps) in [tuple, list, range]:
            for s in steps:
                assert type(s) is int, "steps must be a tuple, list or range of integers"
        else:
            raise ValueError("steps must be an integer or a tuple, list or range of integers")

        # collect states
        model_states = states(
            Z, 
            map=model.pars.smap, 
            A=model.pars.A, C=model.pars.C, zeta=model.pars.zeta, 
            rho=model.pars.rho, gamma=model.pars.gamma, leak=model.pars.leak, 
            init=init
        )

        # slice burn-in periods
        X0 = model_states[burnin:,]
        Y = Y[burnin:,]

        # first-step fit
        if Lambda_ar is None:
            Lambda_ar = self.Lambda[0] if type(self.Lambda) in [tuple, list] else self.Lambda
        W_ar = ridge(X=X0[0:-1,:], Y=Z[(burnin+1):,:], Lambda=Lambda_ar)

        if int(max(steps)) > 1:
            # generate states 
            Xg = generate(
                states=X0,
                length=int(max(steps)),
                W=W_ar,
                map=model.pars.smap, 
                A=model.pars.A, C=model.pars.C, zeta=model.pars.zeta, 
                rho=model.pars.rho, gamma=model.pars.gamma, leak=model.pars.leak, 
            )

            # stack states (row-wise)
            X0g = np.dstack([X0[:,:,None], Xg])
        else:
            X0g = X0[:,:,None]

        fits = []
        for i, s in enumerate(steps):
            #X0g_s = X0g[0:(-s),:,i]
            if s == 1:
                X0g_s = X0[0:-1,:]
            else:
                X0g_s = Xg[0:(-s),:,i-1]

            # step lambda
            Lambda_s = self.Lambda[i] if type(self.Lambda) in [tuple, list] else self.Lambda
            
            # fit 
            W_s = ridge(
                X=X0g_s, 
                Y=Y[s:,:], 
                Lambda=Lambda_s
            )

            # outputs
            T = X0g_s.shape[0]
            X_s = np.hstack((np.ones((T, 1)), X0g_s))
            Y_s = pd.DataFrame(data=Y[s:,:], index=Y_dates[s:])
            Y_fit_s = pd.DataFrame(data=(X_s @ W_s), index=Y_dates[s:])
            residuals = Y_s - Y_fit_s
            MSE = np.mean(np.square(residuals.to_numpy()))

            # outputs
            fits.append({
                's': s,
                'W': W_s,
                'X': X_s,
                'Y': Y_s,
                'Y_fit': Y_fit_s,
                'residuals': residuals,
                'MSE': MSE,
            })

        return({
            'model': "ESN",
            'method': "ridgeFit.fitMultistep",
            'fits': fits,
            'states': model_states,
            'X': X0g,
            #'X_dates': X0_dates,
            'W_ar': W_ar,
            # method info
            'Lambda': self.Lambda,
            # additional info
            'steps': steps,
            'init': init,
            'burnin': burnin,
        })

    def fitDirectMultistep(
        self, 
        model: ESN, 
        train_data: Union[tuple, list], 
        steps=1,
        **kwargs
    ) -> dict:
        # unwrap
        inputs, targets = train_data

        # prepare data
        Z, Z_dates = pd_data_prep(inputs)
        Y, Y_dates = pd_data_prep(targets)

        # handle kwargs
        init = None if not 'init' in kwargs.keys() else kwargs['init']
        burnin = 0 if not 'burnin' in kwargs.keys() else kwargs['burnin']
        assert burnin >= 0, "burnin must be a non-negative integer"

        # handle steps
        if type(steps) is int:
            steps = range(1, steps+1)
        elif type(steps) in [tuple, list, range]:
            for s in steps:
                assert type(s) is int, "steps must be a tuple, list or range of integers"
        else:
            raise ValueError("steps must be an integer or a tuple, list or range of integers")

        # collect states
        model_states = states(
            Z, 
            map=model.pars.smap, 
            A=model.pars.A, C=model.pars.C, zeta=model.pars.zeta, 
            rho=model.pars.rho, gamma=model.pars.gamma, leak=model.pars.leak, 
            init=init
        )

        # slice burn-in periods
        X0 = model_states[burnin:,]
        Y = Y[burnin:,]

        fits = []
        for i, s in enumerate(steps):
            # step lambda
            Lambda_s = self.Lambda[i] if type(self.Lambda) in [tuple, list] else self.Lambda

            # fit target
            W_s = ridge(
                X=X0[0:(-s),:], 
                Y=Y[s:,:],
                Lambda=Lambda_s
            )

            # outputs
            T = X0.shape[0]-s
            X_s = np.hstack((np.ones((T, 1)), X0[0:(-s),:]))
            Y_s = pd.DataFrame(data=Y[s:,:], index=Y_dates[s:])
            Y_fit_s = pd.DataFrame(data=(X_s @ W_s), index=Y_dates[s:])
            residuals = Y_s - Y_fit_s
            MSE = np.mean(np.square(residuals.to_numpy()))

            # outputs
            fits.append({
                's': s,
                'W': W_s,
                'X': X_s,
                'Y': Y_s,
                'Y_fit': Y_fit_s,
                'residuals': residuals,
                'MSE': MSE,
            })

        return({
            'model': "ESN",
            'method': "ridgeFit.fitDirectMultistep",
            'fits': fits,
            'states': model_states,
            'X': X0,
            #'X_dates': X0_dates,
            # method info
            'Lambda': self.Lambda,
            # additional info
            'steps': steps,
            'init': init,
            'burnin': burnin,
        })
    
# non-negativity check function
def ridge_penalty_check(L) -> np.ndarray:
    """Check if the ridge penalty -- scalar, vector or matrix -- is nonnegative."""
    L = np.squeeze(np.copy(L))

    if L.shape == ():
        assert L >= 0, "L must be a nonnegative scalar"
    elif len(L.shape) == 1:
        assert np.min(L) >= 0, "L must be a nonnegative vector"
    else:
        assert np.min(npLA.eigvals(L)) >= 0, "L must be nonnegative definite"

    return L
    
def ridge(X: np.ndarray, Y: np.ndarray, Lambda=None):
    r"""
    Ridge regression. Will yield a matrix `W` of estimated regression coefficients.
    Note that this model adapts to the shape of the input Lambda.
    
    Assume that `X` is a $T \times N$ state matrix, where $T$ is the sample size, and 
    `Y` is a $T \times M$ matrix of targets/outputs, for $M \geq 1$. 
    The following cases are supported:

    + If `Lambda` is a scalar,
        $$ \tilde{W} = \left(\frac{X' X}{T} + \textnormal{Lambda} * I \right)^{-1} \frac{X' Y}{T} $$
    + If `Lambda` is a vector of length $N$,
        $$ \tilde{W} = \left(\frac{X' X}{T} + \textnormal{diag}(\textnormal{Lambda}) \right)^{-1} \frac{X' Y}{T} $$
    + If `Lambda` is a $N \times N$ matrix,
        $$ \tilde{W} = \left(\frac{X' X}{T} + \textnormal{Lambda} \right)^{-1} \frac{X' Y}{T} $$

    Finally, the intercept term is estimated as:
    $$ a = \bar{Y} - W' \bar{X} $$
    where $\bar{Y}$ and $\bar{X}$ are the column-wise means of `Y` and `X` (i.e. sample averages), respectively.

    The output `W` is a $(N+1) \times M$ matrix given by $W := (a, \tilde{W})$.
    """
    # sanity checks
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if Y.ndim == 1:
        Y = Y[:, None]
    Tx, Kx = X.shape
    Ty, _  = Y.shape
    assert Tx == Ty, "Shapes of X and Y non compatible"

    L = np.asarray(0.0) if Lambda is None else np.asarray(Lambda, dtype=float)

    # Regression matrices
    if L.shape == ():
        # Lambda is a scalar
        if L < 0:
            raise ValueError("Lambda must be nonnegative")
        if L < 1e-12:
            V = np.hstack((np.ones((Tx, 1)), X))
            res = np.linalg.lstsq(V, Y, rcond=None)
            W = res[0]
        else:
            G = (X.T @ X / Tx)
            G.flat[::Kx + 1] += float(L)  # in-place diagonal add, avoids materializing eye(Kx)
            W = _solve_spd(G, (X.T @ Y / Ty))
            a = np.mean(Y, axis=0) - np.mean(X, axis=0) @ W
            W = np.vstack((a, W))
    else:
        G = (X.T @ X / Tx)
        if len(L.shape) == 1:
            assert len(L) == Kx, f"Lambda is not scalar, vector or 2D matrix with Gram shape ({Kx},{Kx}), found shape {L.shape}"
            if np.min(L) < 0:
                raise ValueError("Lambda must be nonnegative")
            G.flat[::Kx + 1] += L  # in-place diagonal add, avoids materializing diag(L)
        else:
            assert L.shape == (Kx, Kx), f"Lambda is not scalar, vector or 2D matrix with Gram shape ({Kx},{Kx}), found shape {L.shape}"
            G = G + L
        W = _solve_spd(G, (X.T @ Y / Ty))
        a = np.mean(Y, axis=0) - np.mean(X, axis=0) @ W
        W = np.vstack((a, W))

    return W

def _solve_spd(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Solve A W = B for symmetric positive (semi-)definite A via Cholesky,
    falling back to SVD-based least squares if the Cholesky factorization fails.
    """
    try:
        c = scipy.linalg.cho_factor(A, lower=True)
        return scipy.linalg.cho_solve(c, B)
    except npLA.LinAlgError:
        return np.linalg.lstsq(A, B, rcond=None)[0]

def jit_ridge(X: np.ndarray, Y: np.ndarray, L) -> np.ndarray:
    """
    Ridge regression, thin wrapper around `ridge` supporting a scalar `L`.
    (Kept for backward compatibility; the solve is Cholesky-based, see `ridge`.)
    """
    return ridge(X, Y, Lambda=L)

## CV helpers ---------------------------------------------------------------
# Precompute per-fold sufficient statistics so that each penalty evaluation
# only requires assembling (Gram + Lambda) and solving, instead of rebuilding
# Gram matrices from the raw data at every objective call.

def _cv_folds_prep(X_cv: np.ndarray, Y_cv: np.ndarray, tscv) -> list:
    folds = []
    for train_idx, test_idx in iter(tscv):
        Xtr = X_cv[train_idx, :]
        Ytr = Y_cv[train_idx, :]
        Ttr = len(train_idx)
        folds.append((
            Xtr.T @ Xtr / Ttr,          # Gram / T
            Xtr.T @ Ytr / Ttr,          # cross / T
            Xtr.mean(axis=0),
            Ytr.mean(axis=0),
            np.hstack([np.ones((len(test_idx), 1)), X_cv[test_idx, :]]),
            Y_cv[test_idx, :],
        ))
    return folds

def _cv_rss_from_folds(folds: list, diag_penalty: np.ndarray) -> float:
    rss = 0.0
    for G, B, mx, my, Vte, Yte in folds:
        K = G.shape[0]
        G = G.copy()
        G.flat[::K + 1] += diag_penalty
        Ws = _solve_spd(G, B)
        W = np.vstack([my - mx @ Ws, Ws])
        r = Yte - Vte @ W
        rss += float(np.sum(r * r))
    return rss

def _cv_rss_scalar(folds: list, lam: float) -> float:
    lam = float(np.asarray(lam).squeeze())
    return _cv_rss_from_folds(folds, np.full(folds[0][0].shape[0], lam))

def _cv_rss_block(folds: list, lam_vec, N) -> float:
    N = np.asarray(N).astype(int)
    l = np.repeat(np.asarray(lam_vec, dtype=float).squeeze(), N)
    return _cv_rss_from_folds(folds, l)

def _grid_search_scalar(folds: list, lo=-9, hi=5, n=41, refine=True):
    """Deterministic log-grid search for a scalar ridge penalty, with optional
    bounded Brent refinement on the log10 scale around the best grid point."""
    grid = np.logspace(lo, hi, int(n))
    rss = np.array([_cv_rss_scalar(folds, g) for g in grid])
    i = int(np.argmin(rss))
    best_lam, best_rss = float(grid[i]), float(rss[i])
    result = {'grid': grid, 'rss': rss, 'i': i}
    if refine and 0 < i < len(grid) - 1:
        res = scipy.optimize.minimize_scalar(
            lambda z: _cv_rss_scalar(folds, 10.0 ** z),
            bounds=(np.log10(grid[i - 1]), np.log10(grid[i + 1])),
            method='bounded',
            options={'xatol': 1e-4},
        )
        result['refine'] = res
        if res.fun < best_rss:
            best_lam, best_rss = float(10.0 ** res.x), float(res.fun)
    result['rss_best'] = best_rss
    return best_lam, result

def _grid_search_block(folds: list, N, lo=-9, hi=5, n=41, sweeps=2):
    """Deterministic coordinate-wise log-grid search for a per-model (block) ridge
    penalty vector of length len(N)."""
    grid = np.logspace(lo, hi, int(n))
    N = np.asarray(N).astype(int)
    lam = np.full(len(N), 10.0 ** ((lo + hi) / 2.0))
    for _ in range(int(sweeps)):
        for j in range(len(N)):
            best_rss, best_v = np.inf, lam[j]
            for v in grid:
                lam[j] = v
                r = _cv_rss_block(folds, lam, N)
                if r < best_rss:
                    best_rss, best_v = r, v
            lam[j] = best_v
    return lam, {'grid': grid, 'sweeps': sweeps, 'rss_best': best_rss}

# @njit
# def jit_tikhonov(X: np.ndarray, Y: np.ndarray, L: np.ndarray):
#     T = X.shape[0]
#     W = np.linalg.solve(((X.T @ X / T) + L), (X.T @ Y / T))
#     a = np.mean(Y.T, axis=1) - W.T @ np.mean(X.T, axis=1).T
#     W = np.vstack((a, W))

#     return W

class ridgeCV:
    """Cross-validation for ridge regression fit."""

    def __init__(self) -> None:
        pass

    def cv(
        self,
        model: ESN, 
        train_data: Union[tuple, list], 
        step=1,
        **kwargs
    ) -> dict:
        r"""
        Cross-validation to estimate the ridge penalty for **single multistep** ridge fit. 
        The CV folds are contructed using `libesn.validation.ShiftTimeSeriesSplit`.

        + `model`: ESN model.
        + `train_data`: tuple or list of training data, where the first element is the input data 
            and the second element is the target data.
        + `step`: integer, step (prediction horizon) for the ridge fit. Default is 1.

        Optional keyword arguments:
        + `test_size`: float, size of the test split. Default is 1.
        + `min_train_size`: integer, *minimum* size of the training split. Default is 1.
        + `max_train_size`: integer, *maximum* size of the training split. Default is None.
        + `overlap`: boolean, whether to allow overlap between training and test splits
            when the cross-validation folds are built. Default is `False`.

        See `libesn.esn_fit.ridgeFit` for additional keyword arguments `init` and `burnin`.
        """

        # unwrap
        inputs, targets = train_data

        # prepare data
        Z, Z_dates = pd_data_prep(inputs)
        Y, Y_dates = pd_data_prep(targets)

        # handle kwargs
        init = None if not 'init' in kwargs.keys() else kwargs['init']
        burnin = 0 if not 'burnin' in kwargs.keys() else kwargs['burnin']
        assert burnin >= 0, "burnin must be a non-negative integer"

        test_size = 1 if not 'test_size' in kwargs.keys() else kwargs['test_size']
        min_train_size = 1 if not 'min_train_size' in kwargs.keys() else kwargs['min_train_size']
        max_train_size = None if not 'max_train_size' in kwargs.keys() else kwargs['max_train_size']
        overlap = False if not 'overlap' in kwargs.keys() else kwargs['overlap']

        # handle steps
        if not type(step) is int:
            raise ValueError("steps must be an integer or a tuple, list or range of integers")
        assert step >= 1, "step must be a positive integer"

        # collect states
        model_states = states(
            Z, 
            map=model.pars.smap, 
            A=model.pars.A, C=model.pars.C, zeta=model.pars.zeta, 
            rho=model.pars.rho, gamma=model.pars.gamma, leak=model.pars.leak, 
            init=init
        )

        # slice burn-in periods
        X0 = model_states[burnin:,]
        Y = Y[burnin:,]

        # slice step
        X0_cv = X0[0:(-step),:]
        Y_cv = Y[step:,:]

        # cv splits
        tscv = ShiftTimeSeriesSplit(
            length=X0_cv.shape[0],
            test_size=test_size,
            min_train_size=min_train_size,
            max_train_size=max_train_size,
            overlap=overlap,
        )

        # precompute per-fold sufficient statistics (Gram/cross products),
        # so each penalty evaluation only requires a solve
        folds = _cv_folds_prep(X0_cv, Y_cv, tscv)

        # objective function
        def cv_obj(cv_lambda):
            return _cv_rss_scalar(folds, cv_lambda)

        # optimization
        optim = 'grid' if not 'optim' in kwargs.keys() else kwargs['optim']
        lam_lo = kwargs.get('lam_lo', -9)
        lam_hi = kwargs.get('lam_hi', 5)
        lam_n = kwargs.get('lam_n', 41)

        if optim == 'grid':
            cvLambda, result = _grid_search_scalar(folds, lo=lam_lo, hi=lam_hi, n=lam_n)
        elif optim == 'scipy':
            res = scipy.optimize.minimize(
                fun=lambda z: cv_obj(10.0 ** z[0]),
                x0=np.array([np.log10(1e-2)]),
                bounds=[(lam_lo, lam_hi)],
                method='L-BFGS-B',
            )
            cvLambda = float(10.0 ** res.x[0])
            result = res
        elif optim == 'pymoo':
            problem = FunctionalProblem(
                1,
                cv_obj,
                x0=np.array([1e-2]),
                xl=np.array([10.0 ** lam_lo]),
                xu=np.array([10.0 ** lam_hi])
            )

            result = minimize(
                problem,
                PatternSearch(n_sample_points=50),
                verbose=False,
                seed=1203477
            )

            cvLambda = result.X[0]
        else:
            raise ValueError("Unknown optimization method selected")

        return({
            'model': "ESN",
            'method': "ridgeFit.cv",
            'cvLambda': cvLambda,
            'result': result,
            # additional info
            'optim': optim,
            'init': init,
            'burnin': burnin,
        })

    def cvDirectMultistep(
        self,
        model: ESN, 
        train_data: Union[tuple, list], 
        steps=1,
        **kwargs
    ) -> dict:
        r"""
        Cross-validation to estimate the ridge penalty for **direct multi-step** ridge fit. 
        This function is similar to `libesn.esn_fit.ridgeCV.cv`, but it estimates a penalty
        *for each step* $s = 1, \ldots, \textnormal{steps}$ sequentially.
        The CV folds are contructed using `libesn.validation.ShiftTimeSeriesSplit`.

        + `model`: ESN model.
        + `train_data`: tuple or list of training data, where the first element is the input data 
            and the second element is the target data.
        + `step`: integer, step (prediction horizon) for the ridge fit. Default is 1.

        Optional keyword arguments:
        + `test_size`: float, size of the test split. Default is 1.
        + `min_train_size`: integer, *minimum* size of the training split. Default is 1.
        + `max_train_size`: integer, *maximum* size of the training split. Default is None.
        + `overlap`: boolean, whether to allow overlap between training and test splits
            when the cross-validation folds are built. Default is `False`.

        See `libesn.esn_fit.ridgeFit` for additional keyword arguments `init` and `burnin`.
        """

        # unwrap
        inputs, targets = train_data

        # prepare data
        Z, Z_dates = pd_data_prep(inputs)
        Y, Y_dates = pd_data_prep(targets)

        # handle kwargs
        init = None if not 'init' in kwargs.keys() else kwargs['init']
        burnin = 0 if not 'burnin' in kwargs.keys() else kwargs['burnin']
        assert burnin >= 0, "burnin must be a non-negative integer"

        test_size = 1 if not 'test_size' in kwargs.keys() else kwargs['test_size']
        min_train_size = 1 if not 'min_train_size' in kwargs.keys() else kwargs['min_train_size']
        max_train_size = None if not 'max_train_size' in kwargs.keys() else kwargs['max_train_size']
        overlap = False if not 'overlap' in kwargs.keys() else kwargs['overlap']

        # handle steps
        if type(steps) is int:
            steps = range(1, steps+1)
        elif type(steps) in [tuple, list, range]:
            for s in steps:
                assert type(s) is int, "steps must be a tuple, list or range of integers"
        else:
            raise ValueError("steps must be an integer or a tuple, list or range of integers")

        # collect states
        model_states = states(
            Z, 
            map=model.pars.smap, 
            A=model.pars.A, C=model.pars.C, zeta=model.pars.zeta, 
            rho=model.pars.rho, gamma=model.pars.gamma, leak=model.pars.leak, 
            init=init
        )

        # slice burn-in periods
        X0 = model_states[burnin:,]
        Y = Y[burnin:,]

        optim = 'grid' if not 'optim' in kwargs.keys() else kwargs['optim']
        lam_lo = kwargs.get('lam_lo', -9)
        lam_hi = kwargs.get('lam_hi', 5)
        lam_n = kwargs.get('lam_n', 41)

        cv_lambdas = []
        cv_results = []
        for s in steps:
            # slice step
            X0_cv = X0[0:(-s),:]
            Y_cv = Y[s:,:]

            # cv splits
            tscv = ShiftTimeSeriesSplit(
                length=X0_cv.shape[0],
                test_size=test_size,
                min_train_size=min_train_size,
                max_train_size=max_train_size,
                overlap=overlap,
            )

            # precompute per-fold sufficient statistics
            folds = _cv_folds_prep(X0_cv, Y_cv, tscv)

            # objective function
            def cv_obj(cv_lambda):
                return _cv_rss_scalar(folds, cv_lambda)

            # optimization
            if optim == 'grid':
                cvLambda_s, result_s = _grid_search_scalar(folds, lo=lam_lo, hi=lam_hi, n=lam_n)
            elif optim == 'scipy':
                res = scipy.optimize.minimize(
                    fun=lambda z: cv_obj(10.0 ** z[0]),
                    x0=np.array([np.log10(1e-2)]),
                    bounds=[(lam_lo, lam_hi)],
                    method='L-BFGS-B',
                )
                cvLambda_s = float(10.0 ** res.x[0])
                result_s = res
            elif optim == 'pymoo':
                problem = FunctionalProblem(
                    1,
                    cv_obj,
                    x0=np.array([1e-2]),
                    xl=np.array([10.0 ** lam_lo]),
                    xu=np.array([10.0 ** lam_hi])
                )

                result_s = minimize(
                    problem,
                    PatternSearch(n_sample_points=50),
                    verbose=False,
                    seed=1203477
                )

                cvLambda_s = result_s.X[0]
            else:
                raise ValueError("Unknown optimization method selected")

            # output
            cv_lambdas.append(cvLambda_s)
            cv_results.append(result_s)

        return({
            'model': "ESN",
            'method': "ridgeFit.cvDirectMultistep",
            'cvLambda': cv_lambdas,
            'result': cv_results,
            # additional info
            'steps': steps,
            'init': init,
            'burnin': burnin,
        })


# QUADRATIC PROGRAMMING
class qpFit:
    def __init__(self, **kwargs) -> None:
        # optional QP constraints
        # NOTE: using the CVXOPT convention, see e.g.
        # https://cvxopt.org/userguide/coneprog.html#quadratic-programming

        G = None if not 'G' in kwargs.keys() else kwargs['G']
        h = None if not 'h' in kwargs.keys() else kwargs['h']
        A = None if not 'A' in kwargs.keys() else kwargs['A']
        b = None if not 'b' in kwargs.keys() else kwargs['b']

        # parameter check
        assert not ((not G is None and h is None) or (G is None and not h is None)), "Must provide both G and h for inequality constraints"
        assert not ((not A is None and b is None) or (A is None and not b is None)), "Must provide both A and b for equality constraints"

        self.G = G
        self.h = h
        self.A = A
        self.b = b

    def fit(
        self, 
        model: ESN, 
        train_data: Union[tuple, list], 
        step=1,
        **kwargs
    ) -> dict:
        # unwrap
        inputs, targets = train_data

        # prepare data
        Z, Z_dates = pd_data_prep(inputs)
        Y, Y_dates = pd_data_prep(targets)

        # handle kwargs
        init = None if not 'init' in kwargs.keys() else kwargs['init']
        burnin = 0 if not 'burnin' in kwargs.keys() else kwargs['burnin']
        assert burnin >= 0, "burnin must be a non-negative integer"

        # collect states
        model_states = states(
            Z, 
            map=model.pars.smap, 
            A=model.pars.A, C=model.pars.C, zeta=model.pars.zeta, 
            rho=model.pars.rho, gamma=model.pars.gamma, leak=model.pars.leak, 
            init=init
        )

        # slice burn-in periods
        X0 = model_states[burnin:,]
        Y = Y[burnin:,]

        # fit
        W = qp(X=X0, Y=Y, G=self.G, h=self.h, A=self.A, b=self.b)

        # outputs
        T = X0.shape[0]
        X = np.hstack((np.ones((T, 1)), X0))
        Y_fit = X @ W
        residuals = Y - Y_fit
        MSE = np.mean(np.square(residuals))

        return({
            'model': "ESN",
            'method': "qpFit",
            'W': W,
            'states': model_states,
            'X': X,
            'Y': Y,
            'Y_fit': Y_fit,
            'residuals': residuals,
            'MSE': MSE,
            # method info
            'G': self.G,
            'h': self.h,
            'A': self.A,
            'b': self.b,
            # additional info
            'init': init,
            'burnin': burnin,
        })

def qp(X: np.ndarray, Y: np.ndarray, G=None, h=None, A=None, b=None):
    # sanity checks
    Tx = X.shape[0]
    Ty = Y.shape[0]
    assert Tx == Ty, "Shapes of X and Y non compatible"

    cvx_solvers.options['show_progress'] = False

    Y = np.asarray(Y, dtype=float)
    if Y.ndim == 1:
        Y = Y[:, None]

    V = np.hstack((np.ones((Tx, 1)), X))
    P = cvx_matrix(V.T @ V)

    kwargs = {}
    if not G is None:
        kwargs['G'] = cvx_matrix(np.asarray(G, dtype=float))
        kwargs['h'] = cvx_matrix(np.asarray(h, dtype=float))
    if not A is None:
        kwargs['A'] = cvx_matrix(np.asarray(A, dtype=float))
        kwargs['b'] = cvx_matrix(np.asarray(b, dtype=float))

    # cvxopt qp minimizes (1/2) w' P w + q' w, so for least squares
    # min ||V w - Y||^2 we need q = -V' Y (P = V' V); solve column-wise for multi-output Y
    cols = []
    for m in range(Y.shape[1]):
        sol = cvx_solvers.qp(P, cvx_matrix(-(V.T @ Y[:, [m]])), **kwargs)
        if sol['status'] != 'optimal':
            raise RuntimeError(f"cvxopt qp failed with status '{sol['status']}'")
        cols.append(np.array(sol['x'])[:, 0])

    return np.column_stack(cols)