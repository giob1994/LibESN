# Practical usage (migrated from the legacy toolbox examples)

The `legacy/` folder has been removed. It contained the original
`newToolbox_ESN.py` / `newToolbox_ESN_Multi.py` scripts and the
`nb_Macro_data_(small).ipynb` notebook used for the UKRI funded project
*Reservoir Computing for Macroeconomic Modelling* (Ref: ES/V006347/1), i.e. the
codebase behind Ballarin et al. (2024), available at
[arXiv:2211.00363](https://arxiv.org/abs/2211.00363) and
[DOI: 10.1016/j.ijforecast.2023.10.009](https://doi.org/10.1016/j.ijforecast.2023.10.009).
This page preserves the practical workflows those scripts demonstrated, expressed
with the current `libesn` API. All examples assume data is in `pandas.DataFrame`
/ `pandas.Series` with a `DatetimeIndex`, which is the recommended format,
especially for MFESN models.

## 0. Data preparation for macro mixed-frequency setups

The legacy notebook prepared FRED-style macro panels before fitting. The same
recipes apply on top of `libesn`:

```python
# slice the sample period
def sample_dates(df, start="1990-01-01", end="2019-12-31"):
    return df.loc[start:end]

# aggregate daily series to month-end (average over the month)
def daily_to_monthly(data, end_of_month=True):
    s = data.squeeze() if isinstance(data, pd.DataFrame) else data
    out = s.resample("ME" if end_of_month else "MS").mean()
    return out.dropna()

# standardize using train statistics only (avoids look-ahead bias)
def normalize_train_test(train, test):
    mu, sig = train.mean(), train.std()
    return (train - mu) / sig, (test - mu) / sig
```

## 1. Single-frequency ESN: fit, CV, forecast

```python
import numpy as np
import pandas as pd
from libesn.matgen import matrixGenerator
from libesn.esn import ESN
from libesn.esn_fit import ridgeFit, ridgeCV
from libesn.esn_forecast import forecast, autonomousForecast

# --- data: pandas DataFrames with DatetimeIndex (or plain numpy arrays) ---
dates = pd.date_range("1990-03-31", periods=200, freq="QE")
Z = pd.DataFrame({"x1": ..., "x2": ...}, index=dates)   # inputs, shape T x K
Y = pd.DataFrame({"gdp": ...}, index=dates)              # target, shape T x 1

# --- model ---
N, K = 100, Z.shape[1]
esn = ESN(
    None,
    smap=np.tanh,
    A=matrixGenerator((N, N), dist="normal", sparsity=0.1, normalize="eigen", seed=1234),
    C=matrixGenerator((N, K), dist="uniform", sparsity=0.5, seed=12345),
    zeta=np.zeros(N),
    rho=0.5,      # spectral radius
    gamma=1.0,    # input scaling
    leak=0.1,     # leak rate
)

# --- cross-validate the ridge penalty, then fit ---
# (legacy: ESN.optim(mode='rho_lambda') / ridge_lambda_cv('-cv:5'))
cv = ridgeCV().cv(esn, (Z, Y), step=1, test_size=5, min_train_size=50)
Lambda = cv["cvLambda"]                    # deterministic log-grid search

fit = esn.fit((Z, Y), ridgeFit(Lambda), burnin=20)   # burnin = legacy washout_len

# --- multistep fits (direct and iterated/autonomous) ---
fit_direct = esn.fitDirectMultistep((Z, Y), ridgeFit(Lambda), steps=4)
fit_iter   = esn.fitMultistep((Z, Y), ridgeFit(Lambda), steps=4)

# --- forecasting ---
fc = forecast(esn, Z_test, fit)                          # 1-step ahead on new data
fc_ms = forecastMultistep(esn, Z_test, fit_iter)         # iterated multistep
af = autonomousForecast(esn, fit_selfdriven, steps=4)   # fully autonomous (needs W: N+1 x K)
```

Notes:

+ `burnin` in the current API corresponds to legacy `washout_len`.
+ Legacy `ESN.forecast(zf, fit, steps=1, init='cont')` (continuing from the last
  collected state) corresponds to `forecast(esn, Z_test, fit)`, which defaults
  `init` to `fit['states'][-1, :]`.
+ Legacy hyperparameter scans (`optim(mode='rho_lambda'|'rho_gamma')`,
  `plot_rho_lambda_loss`) map to a plain loop: rebuild the ESN with
  `matrixGenerator(..., seed=...)` for each `(rho, gamma)`, run `ridgeCV().cv`,
  and keep the combination with the lowest CV RSS.

## 2. Multi-frequency MFESN: nowcasting and forecasting (monthly -> quarterly)

```python
from libesn.mfesn import MFESN
from libesn.mfesn_fit import mfRidgeFit, mfRidgeCV
from libesn.mfesn_forecast import mfForecast, mfNowcast, mfDirectHighFreqForecast

# monthly input series and quarterly target
m_idx = pd.date_range("1990-01-31", periods=3 * 200, freq="ME")
q_idx = pd.date_range("1990-03-31", periods=200, freq="QE")
Z_m = pd.DataFrame({"x1": ..., "x2": ...}, index=m_idx)   # high frequency
Y_q = pd.DataFrame({"gdp": ...}, index=q_idx)              # low frequency target

esn_m = ESN(None, smap=np.tanh, A=matrixGenerator((100, 100), "normal", sparsity=0.1, normalize="eigen", seed=1),
            C=matrixGenerator((100, 2), "uniform", sparsity=0.5, seed=2), zeta=np.zeros(100),
            rho=0.5, gamma=1.0, leak=0.1)
esn_q = ESN(None, smap=np.tanh, A=matrixGenerator((30, 30), "normal", sparsity=0.1, normalize="eigen", seed=3),
            C=matrixGenerator((30, 1), "uniform", sparsity=0.5, seed=4), zeta=np.zeros(30),
            rho=0.5, gamma=1.0, leak=0.1)

mfesn = MFESN((esn_m, esn_q), states_join="align")   # or "lagstack", states_lags=[1, 2]

train_data = ((Z_m_train, Y_q_train), Y_q_train)    # one input per component model

# --- low-frequency fit with CV-selected per-model penalties ---
cv = mfRidgeCV().cv(mfesn, train_data, step=1, test_size=5, min_train_size=50)
fit = mfesn.fit(train_data, mfRidgeFit(cv["cvLambda"]))

# --- high-frequency (nowcasting) fits: one ridge per HF sub-step of the quarter ---
freqratio = 3                                        # months per quarter
cv_hf = mfRidgeCV().cvHighFreq(mfesn, train_data, freqratio=freqratio, steps=[0, 1],
                               test_size=5, min_train_size=50)
Lambda_hf = [cv_hf["cvLambda"][0]["L"], cv_hf["cvLambda"][1]["L"]]
fit_hf = mfesn.fitDirectHighFreq(train_data, mfRidgeFit(Lambda_hf), freqratio=freqratio, steps=[0, 1])

# --- nowcast / forecast on new data ---
nowcast = mfNowcast(mfesn, (Z_m_test, Y_q_test), fit_hf, freqs=["ME"], terminal=True)
hf_fc   = mfDirectHighFreqForecast(mfesn, (Z_m_test, Y_q_test), fit_hf, freqs=["ME"], terminal=True)
fc      = mfForecast(mfesn, (Z_m_test, Y_q_test), fit)
```

Notes:

+ Legacy `ESNMultiFrequency.fit_now()` (nowcasting) corresponds to
  `fitDirectHighFreq(..., steps=0)` + `mfNowcast(..., terminal=True)`.
+ Legacy `ESNMultiFrequency.ridge_lambda_cv()` corresponds to
  `mfRidgeCV().cv()` / `mfRidgeCV().cvHighFreq()`.
+ Legacy `states_join='lag_stack'` corresponds to `states_join='lagstack'` with
  `states_lags=[...]`.
+ Legacy `ESNMultiFrequency.fitKF` (Kalman-filter readout estimation) has no
  direct equivalent in the current library; use ridge/QP readouts instead.

## 3. Legacy -> current API mapping

| Legacy (`legacy/newToolbox_*.py`, removed) | Current `libesn` |
|---|---|
| `ESN(N, A, C, rho, zeta, gamma, leak_rate, activation)` | `ESN(None, smap=..., A=..., C=..., zeta=..., rho=..., gamma=..., leak=...)` |
| `stateMatrixGenerator(...)` | `libesn.matgen.matrixGenerator(...)` |
| `esn_data_to_nparray(data)` | `libesn.datautils.pd_data_prep(data)` |
| `ESN.generate_states(z, ..., washout_len=k)` | `esn.states(input, burnin=k)` / `libesn.esn_states.states(...)` |
| `ESN.base_generate_autostates(T, W, init)` | `libesn.esn_states.generate(...)` / `autonomousForecast` |
| `ls_ridge(Y, X, Lambda)` | `libesn.esn_fit.ridge(X, Y, Lambda)` (note swapped arg order) |
| `jack_ridge`, `r_ls` (recursive LS) | not ported; use `ridge` / `qp` |
| `ESN.fit(Y, z, method='ridge', Lambda=...)` | `esn.fit((z, Y), ridgeFit(Lambda))` |
| `ESN.fit_ar(Y, ...)` | `esn.fit((Y, Y), ridgeFit(Lambda))` |
| `ESN.forecast(zf, fit, steps, init='cont')` | `libesn.esn_forecast.forecast(esn, zf, fit)` |
| `ESN.optim(mode='rho_lambda', ...)` grid search | loop over `matrixGenerator` seeds + `ridgeCV().cv` |
| `ESNMultiFrequency(models, ar, states_join, states_lags)` | `MFESN(tuple(models), states_join='align'/'lagstack', states_lags=[...])` |
| `multifreq_states(...)` / `multifreq_states_to_matrix(...)` | `libesn.mfesn_states.mf_dt_states` / `mf_dt_states_to_matrix` |
| `ESNMultiFrequency.fit(Y, z, steps, Lambda)` | `mfesn.fit((z..., Y), mfRidgeFit(Lambda))` |
| `ESNMultiFrequency.fit_multistep(...)` | `mfesn.fitMultistep` / `fitDirectMultistep` |
| `ESNMultiFrequency.fit_now(...)` | `mfesn.fitDirectHighFreq(..., steps=0)` + `mfNowcast` |
| `ESNMultiFrequency.ridge_lambda_cv(...)` | `mfRidgeCV().cv` / `cvHighFreq` |
| `ShiftTimeSeriesSplit` (legacy copy) | `libesn.validation.ShiftTimeSeriesSplit` |
| `closest_past_date` / `closest_future_date` | `libesn.datetime.closest_past_date` / `closest_future_date` |
| plotting helpers (`plotFitted`, `plotStates`, ...) | use `matplotlib` directly on the fit dict (`fit['Y_fit']`, `fit['residuals']`, `fit['states']`) |
