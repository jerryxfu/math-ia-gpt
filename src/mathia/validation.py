"""Step 1 — validation on ``wpe``, a known answer (docs/PROTOCOL.md §4).

Yedidia (2023): for GPT-2-small the top-3 PCA subspace explains ≈ 90 % of ``wpe``'s variance and the
positions trace a helix in it; positions 0 and 1023 are outliers and are excluded.

PCA is used here only as the *ceiling* — the best any 3-column feature set could do (docs/PROTOCOL.md §4.1).
"""

from __future__ import annotations

import numpy as np

from mathia.features import trig
from mathia.fit import (
    fit,
    fit_all,
    magnitude_direction,
    null_summary,
    period_plane,
    project,
    shuffle_null,
    variance_explained,
)
from mathia.vectors import centre

VALID_ROWS = (1, 1022)  # positions kept: 1..1022 (0 and 1023 are documented outliers)
CEILING_FRACTION = 0.6  # pass if VE(T*) ≥ 0.6 · VE_PCA3 ...
WIDE_MARGIN = 0.10  # ... and VE(T*) exceeds the null's 99th percentile by at least 0.10 (ten points of VE)


def pca_ceiling(Yc: np.ndarray, k: int = 3) -> float:
    """VE of the best rank-k linear description: (λ₁ + … + λ_k)/Σλ from the covariance eigenvalues (§4.1)."""
    Yc = np.asarray(Yc, dtype=np.float64)
    s = np.linalg.svd(Yc, compute_uv=False)
    lam = s**2
    return float(lam[:k].sum() / lam.sum())


def helix_1(n, T: float) -> np.ndarray:
    """{n, cos(2πn/T), sin(2πn/T)} — one turn per T positions plus a drift (k = 3)."""
    n = np.asarray(n, dtype=np.float64)
    return np.column_stack([n, trig(n, T)])


def log_grid(lo: float = 4, hi: float = 2048, num: int = 60) -> np.ndarray:
    """≈ 60 log-spaced periods from 4 to 2048 (§4.2)."""
    return np.geomspace(lo, hi, num)


def period_scan(n, Yc: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """VE(T) of helix_1(T) for every T on the grid (§4.2, validation only)."""
    ve = np.array([variance_explained(helix_1(n, T), Yc) for T in grid])
    return np.asarray(grid, dtype=np.float64), ve


def validate(wpe: np.ndarray, trials: int = 200, seed: int = 0, grid: np.ndarray | None = None) -> dict:
    """The whole of docs/PROTOCOL.md §4 on one matrix; returns the payload of ``wpe.json`` plus fitted arrays.

    Pass criterion (pre-registered): VE(T*) ≥ 0.6 · VE_PCA3 and VE(T*) − null_p99 ≥ 0.10.
    The negative-control rows are the number model set fitted on positions (§4.4).
    """
    lo, hi = VALID_ROWS
    n = np.arange(lo, hi + 1)
    Y = np.asarray(wpe, dtype=np.float64)[lo : hi + 1]
    Yc, stats = centre(Y)
    grid = log_grid() if grid is None else np.asarray(grid, dtype=np.float64)

    ve_pca3 = pca_ceiling(Yc, 3)
    T_values, ve_values = period_scan(n, Yc, grid)
    best = int(np.argmax(ve_values))
    T_star, ve_star = float(T_values[best]), float(ve_values[best])

    X_star = helix_1(n, T_star)
    null = shuffle_null(X_star, Yc, trials=trials, seed=seed)
    summary = null_summary(null)
    k_star, m = 3, len(n)
    analytic = k_star / (m - 1)
    ratio = ve_star / ve_pca3 if ve_pca3 > 0 else 0.0
    margin = ve_star - summary["null_p99"]
    passed = bool(ratio >= CEILING_FRACTION and margin >= WIDE_MARGIN)

    controls = fit_all(n, Yc, trials=trials, seed=seed, include_digits=True)

    # fitted quantities for Fig. 1: the plane at T* and the linear axis
    beta, _, _ = fit(X_star, Yc)
    plane = period_plane(beta[1:3])
    axis = magnitude_direction(beta[0])
    fitted = {
        "n": n.astype(np.float64),
        "T_star": np.asarray(T_star),
        "wheel": project(Yc, plane),
        "axis": project(Yc, axis),
        "plane": plane,
        "direction": axis,
    }
    payload = {
        "rows": [lo, hi],
        "m": m,
        "centring": stats,
        "ve_pca3": ve_pca3,
        "scan": {"T": T_values.tolist(), "ve": ve_values.tolist()},
        "T_star": T_star,
        "ve_star": ve_star,
        "k_star": k_star,
        "analytic_null_star": analytic,
        "null_star": summary,
        "criterion": {
            "ceiling_fraction": CEILING_FRACTION,
            "wide_margin": WIDE_MARGIN,
            "ratio_to_ceiling": ratio,
            "margin_over_p99": margin,
            "passed": passed,
        },
        "models": controls,
    }
    return {"payload": payload, "fitted": fitted}
