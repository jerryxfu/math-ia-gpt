"""Rows for numbers, centring, bands (docs/PROTOCOL.md §1 sources, §3.1 centring, §3.8 bands)."""

from __future__ import annotations

import numpy as np

from mathia.inventory import token_ids


def rows_for_numbers(wte: np.ndarray, vocab: dict[str, int], numbers, form: str = "bare") -> np.ndarray:
    """The dictionary rows of ``numbers`` in ``form`` as float64, one row per number, *not* centred."""
    return wte[token_ids(vocab, numbers, form)].astype(np.float64)


def centre(Y: np.ndarray) -> tuple[np.ndarray, dict]:
    """Y_c = Y − 1·ȳᵀ (docs/PROTOCOL.md §3.1) plus the two norms that measure the common component.

    ``mean_vector_norm`` is ‖ȳ‖ (the size of the shared component); ``mean_row_norm`` is the
    average ‖y_i‖ before centring; ``mean_centred_row_norm`` the same after.
    """
    Y = np.asarray(Y, dtype=np.float64)
    ybar = Y.mean(axis=0)
    Yc = Y - ybar
    stats = {
        "mean_vector_norm": float(np.linalg.norm(ybar)),
        "mean_row_norm": float(np.linalg.norm(Y, axis=1).mean()),
        "mean_centred_row_norm": float(np.linalg.norm(Yc, axis=1).mean()),
    }
    return Yc, stats


def bands_for(lo: int, hi: int) -> dict[str, tuple[int, int]]:
    """The pre-registered bands inside a clean range [lo, hi] (docs/PROTOCOL.md §3.8).

    ``full`` always; ``band10-99`` when the range covers 10..99; ``band100-hi`` when hi ≥ 199
    (at least 100 numbers with three digits); ``band0-99`` is for the figures only (never a table).
    """
    bands: dict[str, tuple[int, int]] = {"full": (lo, hi)}
    if lo <= 10 and hi >= 99:
        bands["band10-99"] = (10, 99)
    if lo <= 100 and hi >= 199:
        bands["band100-hi"] = (100, hi)
    if lo <= 0 and hi >= 99:
        bands["band0-99"] = (0, 99)
    return bands


def band_mask(n: np.ndarray, band: tuple[int, int]) -> np.ndarray:
    """Boolean mask selecting the numbers of a band."""
    lo, hi = band
    return (n >= lo) & (n <= hi)
