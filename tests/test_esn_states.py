import numpy as np
import pytest

from libesn.matgen import matrixGenerator
from libesn.ufuncs import identity, nb_identity
from libesn.esn_states import (
    states, collect_states, generate, iter_state, iterate_state,
    nb_collect_states_tanh, nb_collect_states_linear,
    nb_iterate_state_tanh, nb_iterate_state_linear,
)

N, K, T = 25, 3, 60


@pytest.fixture
def pars():
    rng = np.random.default_rng(0)
    A = matrixGenerator((N, N), dist='normal', sparsity=0.3, normalize='eigen', seed=1)
    C = matrixGenerator((N, K), dist='uniform', sparsity=0.5, seed=2)
    zeta = rng.normal(size=N) * 0.1
    inp = rng.normal(size=(T, K))
    return A, C, zeta, inp


class TestStates:
    def test_2d_input(self, pars):
        A, C, zeta, inp = pars
        X = states(inp, np.tanh, A, C, zeta, rho=0.9, gamma=1.0, leak=0.3)
        assert X.shape == (T, N)

    def test_1d_input_accepted(self, pars):
        A, C, zeta, _ = pars
        inp1d = np.sin(np.arange(T) / 5)
        X = states(inp1d, np.tanh, A, C[:, :1], zeta, rho=0.9, gamma=1.0, leak=0.3)
        assert X.shape == (T, N)

    def test_nb_tanh_matches_generic(self, pars):
        A, C, zeta, inp = pars
        init = np.zeros(N)
        ref = collect_states(inp, np.tanh, A, C, zeta, 0.9, 1.3, 0.4, init)
        out = nb_collect_states_tanh(inp, A, C, zeta, 0.9, 1.3, 0.4, init)
        assert np.allclose(ref, out)

    def test_nb_linear_matches_generic(self, pars):
        A, C, zeta, inp = pars
        init = np.zeros(N)
        ref = collect_states(inp, identity, A, C, zeta, 0.9, 1.3, 0.4, init)
        out = nb_collect_states_linear(inp, A, C, zeta, 0.9, 1.3, 0.4, init)
        assert np.allclose(ref, out)

    def test_states_dispatch(self, pars):
        A, C, zeta, inp = pars
        X1 = states(inp, np.tanh, A, C, zeta, rho=0.9, gamma=1.0, leak=0.0)
        X2 = states(inp, identity, A, C, zeta, rho=0.9, gamma=1.0, leak=0.0)
        assert X1.shape == X2.shape == (T, N)
        assert not np.allclose(X1, X2)

    def test_invalid_params(self, pars):
        A, C, zeta, inp = pars
        with pytest.raises(AssertionError):
            states(inp, np.tanh, A, C, zeta, rho=-0.5)
        with pytest.raises(AssertionError):
            states(inp, np.tanh, A, C, zeta, leak=1.5)


class TestIterateGenerate:
    @pytest.fixture
    def W(self):
        rng = np.random.default_rng(7)
        return rng.normal(size=(N + 1, K)) * 0.5  # ridge-style W with intercept row

    def test_nb_iterate_tanh_matches_generic(self, pars, W):
        A, C, zeta, _ = pars
        D = C @ W.T
        state = np.zeros(N)
        ref = iterate_state(state, 10, np.tanh, A, D, zeta, 0.8, 1.7, 0.2)
        out = nb_iterate_state_tanh(state, 10, A, D, zeta, 0.8, 1.7, 0.2)
        assert np.allclose(ref, out)

    def test_nb_iterate_linear_matches_generic(self, pars, W):
        # regression: this used to raise ValueError (D is N x (N+1))
        A, C, zeta, _ = pars
        D = C @ W.T
        state = np.zeros(N)
        ref = iterate_state(state, 10, identity, A, D, zeta, 0.8, 1.7, 0.2)
        out = nb_iterate_state_linear(state, 10, A, D, zeta, 0.8, 1.7, 0.2)
        assert out.shape == (10, N)
        assert np.allclose(ref, out)

    def test_iter_state_dispatch_linear(self, pars, W):
        A, C, zeta, _ = pars
        D = C @ W.T
        state = np.zeros(N)
        out = iter_state(state, 6, identity, A, D, zeta, rho=0.8, gamma=1.7, leak=0.2)
        assert out.shape == (6, N)

    def test_generate_shape(self, pars, W):
        A, C, zeta, inp = pars
        X = states(inp, np.tanh, A, C, zeta, rho=0.9, gamma=1.0, leak=0.2)
        Xg = generate(X, length=5, W=W, map=np.tanh, A=A, C=C, zeta=zeta,
                      rho=0.9, gamma=1.0, leak=0.2, start=2, stride=3)
        n_idx = len(range(2, T, 3))
        assert Xg.shape == (n_idx, N, 5)

    def test_generate_states_slice_validation(self, pars, W):
        A, C, zeta, inp = pars
        X = states(inp, np.tanh, A, C, zeta, rho=0.9, gamma=1.0, leak=0.2)
        with pytest.raises(AssertionError):
            generate(X, length=3, W=W, map=np.tanh, A=A, C=C, zeta=zeta,
                     states_slice="bad")
        # valid slice works
        Xg = generate(X, length=3, W=W, map=np.tanh, A=A, C=C, zeta=zeta,
                      states_slice=[0, 5, 10])
        assert Xg.shape == (3, N, 3)

    def test_generate_matches_manual(self, pars, W):
        A, C, zeta, inp = pars
        X = states(inp, np.tanh, A, C, zeta, rho=0.9, gamma=1.0, leak=0.2)
        length = 4
        Xg = generate(X, length=length, W=W, map=np.tanh, A=A, C=C, zeta=zeta,
                      rho=0.9, gamma=1.0, leak=0.2, states_slice=[3])
        D = C @ W.T
        manual = iterate_state(X[3, :], length, np.tanh, A, D, zeta, 0.9, 1.0, 0.2)
        assert np.allclose(Xg[0].T, manual)

    def test_generate_batched_tanh_matches_iter_state(self, pars, W):
        # tanh path now uses the batched nb_generate_tanh; must equal per-start iter_state
        A, C, zeta, inp = pars
        X = states(inp, np.tanh, A, C, zeta, rho=0.9, gamma=1.3, leak=0.2)
        length = 6
        starts = [0, 5, 17, 40]
        Xg = generate(X, length=length, W=W, map=np.tanh, A=A, C=C, zeta=zeta,
                      rho=0.9, gamma=1.3, leak=0.2, states_slice=starts)
        D = C @ W.T
        for i, t in enumerate(starts):
            manual = iterate_state(X[t, :], length, np.tanh, A, D, zeta, 0.9, 1.3, 0.2)
            assert np.allclose(Xg[i].T, manual)

    def test_generate_batched_linear_matches_iter_state(self, pars, W):
        A, C, zeta, inp = pars
        X = states(inp, identity, A, C, zeta, rho=0.9, gamma=1.3, leak=0.2)
        length = 5
        starts = [2, 9, 30]
        Xg = generate(X, length=length, W=W, map=identity, A=A, C=C, zeta=zeta,
                      rho=0.9, gamma=1.3, leak=0.2, states_slice=starts)
        D = C @ W.T
        for i, t in enumerate(starts):
            manual = iterate_state(X[t, :], length, identity, A, D, zeta, 0.9, 1.3, 0.2)
            assert np.allclose(Xg[i].T, manual)

    def test_generate_stride_start(self, pars, W):
        A, C, zeta, inp = pars
        X = states(inp, np.tanh, A, C, zeta, rho=0.9, gamma=1.0, leak=0.2)
        Xg = generate(X, length=3, W=W, map=np.tanh, A=A, C=C, zeta=zeta,
                      rho=0.9, gamma=1.0, leak=0.2, start=1, stride=7)
        assert Xg.shape == (len(range(1, T, 7)), N, 3)
