"""One fit, used identically for every source (docs/PROTOCOL.md §3).

Least squares of every coordinate against the same features (§3.2), variance explained (§3.3),
the amplitude/phase identity and the circle's plane (§3.4), the magnitude direction (§3.5),
the shuffle null (§3.6) and the analytic anchor k/(m − 1) (§3.7).

Implementation note (it can be checked line by line). With an intercept, the fitted values of a
least-squares fit are the orthogonal projection of each coordinate onto the column space of
[X, 1]. If U is an orthonormal basis of that space (from the SVD, keeping only the non-zero
singular values, so a zero column such as sin(πn) adds nothing), then for centred data

    SS_fit = ‖Uᵀ Y_c‖²   and   VE = SS_fit / ‖Y_c‖²  = 1 − SS_res / SS_tot.

This is the same number as 1 − ‖E‖²/‖Y_c‖² from the explicit residual E (a test checks the two
agree), only cheaper — which is what makes 200 shuffle trials per model take a fraction of a
second. Permuting the labels n permutes the rows of X, and the column space of the permuted
[X, 1] is the row-permuted U, so a null trial is just ‖Uᵀ P Y_c‖² for a random permutation P.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from mathia.features import MODELS, effective_k, period_note

_RANK_TOL = 1e-10


def _design(X: np.ndarray, add_constant: bool = True) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    if add_constant:
        X = np.column_stack([X, np.ones(len(X))])
    return X


def _centre(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, dtype=np.float64)
    return Y - Y.mean(axis=0)


def orthonormal_basis(X: np.ndarray, add_constant: bool = True) -> np.ndarray:
    """Orthonormal basis U (m×r) of the column space of [X, 1], r = rank."""
    D = _design(X, add_constant)
    u, s, _ = np.linalg.svd(D, full_matrices=False)
    keep = s > _RANK_TOL * max(s[0], 1.0)
    return u[:, keep]


def fit(X: np.ndarray, Y: np.ndarray, add_constant: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least squares y_j ≈ Xβ_j + c_j for every coordinate j at once (docs/PROTOCOL.md §3.2).

    Returns ``(beta, c, residual)``: beta is k×d (one column of coefficients per coordinate),
    c is the d intercepts, residual is m×d. ``np.linalg.lstsq`` solves the 768 small systems.
    """
    D = _design(X, add_constant)
    Y = np.asarray(Y, dtype=np.float64)
    coef, *_ = np.linalg.lstsq(D, Y, rcond=None)
    if add_constant:
        beta, c = coef[:-1], coef[-1]
    else:
        beta, c = coef, np.zeros(Y.shape[1])
    residual = Y - D @ coef
    return beta, c, residual


def variance_explained(X: np.ndarray, Y: np.ndarray) -> float:
    """VE = 1 − Σ E² / Σ Y_c² over all coordinates, intercept included (docs/PROTOCOL.md §3.3).

    Y is centred here again (a no-op on centred data) so that SS_tot is always about the mean.
    """
    Yc = _centre(Y)
    ss_tot = float((Yc**2).sum())
    if ss_tot == 0.0:
        return 0.0
    U = orthonormal_basis(X)
    ss_fit = float(((U.T @ Yc) ** 2).sum())
    return ss_fit / ss_tot


def variance_explained_residual(X: np.ndarray, Y: np.ndarray) -> float:
    """The textbook form 1 − SS_res/SS_tot from an explicit residual (used by the tests as a cross-check)."""
    Yc = _centre(Y)
    _, _, E = fit(X, Yc)
    return 1.0 - float((E**2).sum()) / float((Yc**2).sum())


def standardise(Y: np.ndarray) -> np.ndarray:
    """Centre and divide every coordinate by its standard deviation (zero-variance columns stay zero)."""
    Yc = _centre(Y)
    sd = Yc.std(axis=0)
    sd[sd == 0] = 1.0
    return Yc / sd


def variance_explained_std(X: np.ndarray, Y: np.ndarray) -> float:
    """VE_std — the robustness variant on standardised coordinates (docs/PROTOCOL.md §3.3, stored, not headline)."""
    return variance_explained(X, standardise(Y))


def shuffle_null(X: np.ndarray, Y: np.ndarray, trials: int = 200, seed: int = 0) -> np.ndarray:
    """The shuffle null: permute the labels n, refit, record VE; ``trials`` times (docs/PROTOCOL.md §3.6)."""
    rng = np.random.default_rng(seed)
    Yc = _centre(Y)
    ss_tot = float((Yc**2).sum())
    U = orthonormal_basis(X)
    out = np.empty(trials)
    for t in range(trials):
        perm = rng.permutation(len(Yc))
        # permuting the rows of U (m×r) is the same fit as permuting the rows of Y_c, and far cheaper
        out[t] = float(((U[perm].T @ Yc) ** 2).sum()) / ss_tot
    return out


def analytic_null(k: int, m: int) -> float:
    """Expected R² of k arbitrary features with intercept on m points: k/(m − 1) (docs/PROTOCOL.md §3.7)."""
    return float(k) / float(m - 1)


def null_summary(null: np.ndarray) -> dict[str, float]:
    return {
        "null_mean": float(null.mean()),
        "null_sd": float(null.std(ddof=1)) if len(null) > 1 else 0.0,
        "null_p95": float(np.percentile(null, 95)),
        "null_p99": float(np.percentile(null, 99)),
    }


def fit_one(name: str, X: np.ndarray, n: np.ndarray, Y: np.ndarray, trials: int, seed: int) -> dict:
    """Everything the tables need for one model on one source (docs/PROTOCOL.md §3.3–3.7)."""
    n = np.asarray(n, dtype=np.float64)
    k = effective_k(X)
    m = len(n)
    ve = variance_explained(X, Y)
    null = shuffle_null(X, Y, trials=trials, seed=seed)
    summary = null_summary(null)
    return {
        "k": k,
        "m": m,
        "ve": float(ve),
        "ve_std": float(variance_explained_std(X, Y)),
        **summary,
        "analytic_null": analytic_null(k, m),
        "above_chance": bool(ve > summary["null_p99"]),
        "note": period_note(name, float(n.max() - n.min())),
    }


def fit_all(
    n: np.ndarray,
    Y: np.ndarray,
    trials: int = 200,
    seed: int = 0,
    models: dict[str, Callable[[np.ndarray], np.ndarray]] | None = None,
    include_digits: bool = True,
) -> dict[str, dict]:
    """The whole pre-registered model set on one centred source (docs/PROTOCOL.md §3).

    ``include_digits=False`` drops the staircase control inside a band (it is constant there).
    The null seed is the same for every model so that results are reproducible run to run.
    """
    models = MODELS if models is None else models
    n = np.asarray(n, dtype=np.float64)
    Yc = _centre(Y)
    out: dict[str, dict] = {}
    for name, make in models.items():
        if name == "digits" and not include_digits:
            continue
        X = make(n)
        out[name] = fit_one(name, X, n, Yc, trials, seed)
    return out


# --- §3.4 amplitude, phase, planes; §3.5 the magnitude direction ------------------------------


def amplitude_phase(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """a cos x + b sin x = A cos(x − φ) with A = √(a² + b²), φ = atan2(b, a) (docs/PROTOCOL.md §3.4)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return np.hypot(a, b), np.arctan2(b, a)


def _complete_with_orthogonal(u1: np.ndarray) -> np.ndarray:
    """A unit vector orthogonal to u1 (used only when the sin coefficients vanish, i.e. T = 2)."""
    d = len(u1)
    for i in range(d):
        e = np.zeros(d)
        e[i] = 1.0
        v = e - (e @ u1) * u1
        if np.linalg.norm(v) > 1e-8:
            return v / np.linalg.norm(v)
    raise ValueError("cannot complete the basis")


def period_plane(beta_T: np.ndarray) -> np.ndarray:
    """Orthonormal basis (2×d) of the plane spanned by the cos and sin coefficient vectors (docs/PROTOCOL.md §3.4).

    Gram–Schmidt on a = beta_T[0], b = beta_T[1]. When b is (numerically) zero — period 2, where
    sin(πn) = 0 — the second direction is completed by an arbitrary orthogonal unit vector so the
    wheel figure still has two axes; the points then lie on the first axis.
    """
    a = np.asarray(beta_T[0], dtype=np.float64)
    b = np.asarray(beta_T[1], dtype=np.float64)
    u1 = a / np.linalg.norm(a)
    v2 = b - (b @ u1) * u1
    if np.linalg.norm(v2) < 1e-10 * max(np.linalg.norm(a), 1.0):
        u2 = _complete_with_orthogonal(u1)
    else:
        u2 = v2 / np.linalg.norm(v2)
    return np.stack([u1, u2])


def magnitude_direction(beta_lin: np.ndarray) -> np.ndarray:
    """β_lin normalised — the direction along which the vectors move as n grows (docs/PROTOCOL.md §3.5)."""
    v = np.asarray(beta_lin, dtype=np.float64).reshape(-1)
    return v / np.linalg.norm(v)


def project(Yc: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Coordinates of each row of Y_c on an orthonormal basis (d, or r×d): the projections of §3.4–3.5."""
    basis = np.asarray(basis, dtype=np.float64)
    if basis.ndim == 1:
        return np.asarray(Yc, dtype=np.float64) @ basis
    return np.asarray(Yc, dtype=np.float64) @ basis.T


def per_coordinate_r2(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """R² of each coordinate separately against X (with intercept) — used to pick the coordinates of Fig. 2."""
    Yc = _centre(Y)
    U = orthonormal_basis(X)
    ss_fit = ((U.T @ Yc) ** 2).sum(axis=0)
    ss_tot = (Yc**2).sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(ss_tot > 0, ss_fit / ss_tot, 0.0)
    return r2


def fitted_quantities(n: np.ndarray, Yc: np.ndarray) -> dict[str, np.ndarray]:
    """The projections the figures need (docs/PROTOCOL.md §3.4–3.5) for one centred source.

    Returns arrays: ``n``; ``proj_linear`` / ``proj_log`` (m,) on the fitted magnitude direction with the
    fitted lines ``fit_linear`` / ``fit_log``; and for each period T ``plane_T`` (2×d), ``wheel_T`` (m×2),
    ``amplitude_T`` (d,), ``phase_T`` (d,). VE values are stored as 0-d arrays under ``ve_<model>``.
    """
    from mathia.features import PERIODS, linear, log, trig

    n = np.asarray(n, dtype=np.float64)
    out: dict[str, np.ndarray] = {"n": n}
    for name, make in (("linear", linear), ("log", log)):
        X = make(n)
        beta, c, _ = fit(X, Yc)
        direction = magnitude_direction(beta[0])
        p = project(Yc, direction)
        # the fitted line in the projected coordinate: least squares of p on the same feature
        coef = np.polyfit(X[:, 0], p, 1)
        out[f"proj_{name}"] = p
        out[f"fit_{name}"] = np.polyval(coef, X[:, 0])
        out[f"direction_{name}"] = direction
        out[f"ve_{name}"] = np.asarray(variance_explained(X, Yc))
    for T in PERIODS:
        X = trig(n, T)
        beta, _, _ = fit(X, Yc)
        plane = period_plane(beta)
        A, phi = amplitude_phase(beta[0], beta[1])
        out[f"plane_{T}"] = plane
        out[f"wheel_{T}"] = project(Yc, plane)
        out[f"amplitude_{T}"] = A
        out[f"phase_{T}"] = phi
        out[f"ve_period_{T}"] = np.asarray(variance_explained(X, Yc))
    return out
