"""The pre-registered feature sets — the models (docs/PROTOCOL.md §3.2).

Each model is a function of n only, returning an m×k matrix. Nothing else enters the tables;
period scans live in ``validation`` (wpe only) and ``experiments/exploratory/``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

PERIODS: tuple[int, ...] = (2, 5, 10, 100)


def _n(n) -> np.ndarray:
    return np.asarray(n, dtype=np.float64).reshape(-1)


def linear(n) -> np.ndarray:
    """Column n — the straight number line."""
    return _n(n)[:, None]


def log(n) -> np.ndarray:
    """Column ln(n + 1) — the compressed number line (n starts at 0, hence the +1)."""
    return np.log(_n(n) + 1.0)[:, None]


def digits(n) -> np.ndarray:
    """Indicator columns, one per digit count present in n (the staircase control, docs/PROTOCOL.md §3.2)."""
    counts = np.array([len(str(int(round(x)))) for x in _n(n)])
    levels = sorted(set(counts.tolist()))
    return np.stack([(counts == k).astype(np.float64) for k in levels], axis=1)


def trig(n, T: float) -> np.ndarray:
    """[cos(2πn/T), sin(2πn/T)] — one circle of period T (docs/PROTOCOL.md §3.2, §3.4)."""
    x = 2.0 * np.pi * _n(n) / float(T)
    return np.column_stack([np.cos(x), np.sin(x)])


def _period_model(T: int) -> Callable[[np.ndarray], np.ndarray]:
    def f(n) -> np.ndarray:
        return trig(n, T)

    f.__name__ = f"period_{T}"
    f.__doc__ = f"cos and sin at period {T}."
    return f


def helix_linear(n) -> np.ndarray:
    """n plus the four circles — the helix basis of Kantamneni & Tegmark (k = 8 after the rank count)."""
    return np.column_stack([linear(n)] + [trig(n, T) for T in PERIODS])


def helix_log(n) -> np.ndarray:
    """ln(n + 1) plus the four circles — our compressed-axis variant."""
    return np.column_stack([log(n)] + [trig(n, T) for T in PERIODS])


MODELS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "linear": linear,
    "log": log,
    "digits": digits,
    **{f"period_{T}": _period_model(T) for T in PERIODS},
    "helix_linear": helix_linear,
    "helix_log": helix_log,
}
MODEL_ORDER: tuple[str, ...] = tuple(MODELS)
PERIOD_OF: dict[str, int] = {f"period_{T}": T for T in PERIODS}


def effective_k(X: np.ndarray) -> int:
    """The number of independent columns beyond the intercept: rank([X, 1]) − 1 (docs/PROTOCOL.md §3.2).

    sin(πn) = 0 for every integer n, so ``period_2`` has k = 1 and the helices k = 8; the digit
    indicators sum to the intercept, so ``digits`` on three digit counts has k = 2. This is the
    k that enters the analytic anchor k/(m − 1).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    Xc = np.column_stack([X, np.ones(len(X))])
    return int(np.linalg.matrix_rank(Xc)) - 1


def period_note(name: str, n_span: float) -> str:
    """``"one cycle or less"`` when a period model's T ≥ the span of n (see ``fit_all``)."""
    T = PERIOD_OF.get(name)
    if T is not None and T >= n_span:
        return "one cycle or less"
    return ""
