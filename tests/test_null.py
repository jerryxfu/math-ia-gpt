import itertools

import numpy as np
import pytest

from mathia.features import MODELS, linear, trig
from mathia.fit import analytic_null, orthonormal_basis, shuffle_null


@pytest.mark.parametrize("name", ["linear", "period_10", "helix_linear"])
def test_null_mean_matches_k_over_m_minus_1(noise, name):
    n, Y = noise
    X = MODELS[name](n)
    k = {"linear": 1, "period_10": 2, "helix_linear": 8}[name]
    null = shuffle_null(X, Y, trials=200, seed=0)
    expected = analytic_null(k, len(n))
    assert abs(null.mean() - expected) / expected < 0.25
    assert np.percentile(null, 99) > null.mean()


def test_null_is_reproducible(noise):
    n, Y = noise
    X = MODELS["period_5"](n)
    a = shuffle_null(X, Y, trials=10, seed=7)
    b = shuffle_null(X, Y, trials=10, seed=7)
    assert np.array_equal(a, b)


@pytest.mark.parametrize(
    "X_of_n",
    [MODELS["linear"], MODELS["log"], MODELS["period_5"], lambda n: np.column_stack([linear(n), trig(n, 5)])],
    ids=["linear k=1", "log k=1", "period_5 k=2", "n + period_5 k=3"],
)
def test_null_mean_is_exactly_k_over_m_minus_1_over_all_permutations(X_of_n):
    """Averaged over every one of the m! shuffles, the null VE is exactly k/(m − 1), whatever the data.

    The random draw in ``shuffle_null`` only estimates this average; here all 8! = 40 320 permutations are used,
    on deliberately non-Gaussian data, with the same computation as a null trial (rows of U permuted).
    """
    m = 8
    n = np.arange(m, dtype=np.float64)
    Y = np.random.default_rng(3).normal(size=(m, 5)) ** 3
    Yc = Y - Y.mean(axis=0)
    U = orthonormal_basis(X_of_n(n))  # includes the constant column, so k = rank − 1
    k = U.shape[1] - 1
    perms = np.array(list(itertools.permutations(range(m))))
    fitted = np.einsum("pir,id->prd", U[perms], Yc)  # Uᵀ P Y_c for every permutation P at once
    ve = (fitted**2).sum(axis=(1, 2)) / (Yc**2).sum()
    assert ve.mean() == pytest.approx(analytic_null(k, m), abs=1e-12)
