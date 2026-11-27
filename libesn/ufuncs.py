import numpy as np
from numba import njit

# Base

def identity(A):
    return A

def radbas(A):
    return np.exp(-A**2)

def retanh(A):
    return np.tanh(np.maximum(A, 0))

def softplus(A):
    # numerically stable softplus: max(A,0) + log1p(exp(-|A|))
    return np.maximum(A, 0) + np.log1p(np.exp(-np.abs(A)))

def _tril_colmajor_indices(N):
    # lower-triangle indices in column-major order (the vech convention)
    r, c = np.tril_indices(N)
    order = np.lexsort((r, c))
    return r[order], c[order]

def vech(V):
    assert type(V) is np.ndarray
    N1, N2 = np.atleast_2d(V).shape
    assert N1 == N2
    r, c = _tril_colmajor_indices(N1)
    return V[r, c]

def matrh(v, N):
    assert type(v) is np.ndarray
    M = len(v)
    assert N*(N+1)//2 == M
    V = np.zeros((N, N))
    r, c = _tril_colmajor_indices(N)
    V[r, c] = v
    return V


# Numba
# NOTE: these JITs time very close to 'base' functions;
#   see 'time_base_functions.py' for comparison

@njit
def nb_identity(A):
    return A

@njit
def nb_radbas(A):
    return np.exp(-A**2)

@njit
def nb_retanh(A):
    return np.tanh(np.maximum(A, 0))

@njit
def nb_softplus(A):
    # numerically stable softplus: max(A,0) + log1p(exp(-|A|))
    return np.maximum(A, 0) + np.log1p(np.exp(-np.abs(A)))

@njit
def nb_vech(V):
    # assert type(V) is np.ndarray
    N1, N2 = np.atleast_2d(V).shape
    # assert N1 == N2
    v = np.zeros(N1*(N1+1)//2)
    j = 0
    for n in range(N1):
        v[j:(j+N1-n)] = V[n:,n]
        j += N1-n
    return v

@njit
def nb_matrh(v, N):
    # assert type(v) is np.ndarray
    M = len(v)
    # assert N*(N+1)//2 == M
    V = np.zeros((N, N))
    j = 0
    for n in range(N):
        V[n:,n] = v[j:(j+N-n)]
        j += N-n
    return V
