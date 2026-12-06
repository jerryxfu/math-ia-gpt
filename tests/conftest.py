"""Synthetic fixtures: a toy vocabulary, a planted helix, pure noise. All offline."""

from __future__ import annotations

import numpy as np
import pytest

from mathia.features import trig


def make_toy_vocab(max_n: int = 129, gap: int = 118) -> dict[str, int]:
    """Numbers 0..max_n in bare and space form, with ``gap`` missing in both; a few word tokens too."""
    vocab: dict[str, int] = {"The": 0, "Ġnumber": 1, "x": 2, "Ġ=": 3, "Ġthe": 4}
    for n in range(max_n + 1):
        if n == gap:
            continue
        vocab[str(n)] = len(vocab)
        vocab["Ġ" + str(n)] = len(vocab)
    return vocab


@pytest.fixture
def toy_vocab() -> dict[str, int]:
    return make_toy_vocab()


def make_planted(m: int = 100, d: int = 60, seed: int = 0, share: float = 0.8, period: int = 10):
    """Y = X_true β + noise with X_true = {n} ∪ period_10 and a known signal share of the variance.

    Returns ``(n, Y, share)``; the share is the fraction of total (centred) variance carried by the signal.
    """
    rng = np.random.default_rng(seed)
    n = np.arange(m, dtype=np.float64)
    X = np.column_stack([n, trig(n, period)])
    X = (X - X.mean(axis=0)) / X.std(axis=0)  # every feature carries the same variance
    beta = rng.normal(size=(X.shape[1], d))
    beta /= np.linalg.norm(beta, axis=0)  # every coordinate gets the same signal variance (isotropic)
    signal = X @ beta
    noise = rng.normal(size=(m, d))
    signal_var = (signal**2).sum()
    noise_var = (noise**2).sum()
    scale = np.sqrt(share / (1 - share) * noise_var / signal_var)
    Y = scale * signal + noise
    return n, Y, share


@pytest.fixture
def planted():
    return make_planted()


def make_noise(m: int = 200, d: int = 50, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return np.arange(m, dtype=np.float64), rng.normal(size=(m, d))


@pytest.fixture
def noise():
    return make_noise()
