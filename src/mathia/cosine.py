"""Cosine similarity by gap — the fit-free look (docs/PROTOCOL.md §5).

c(g) = mean over valid i of cos(y_i, y_{i+g}) on the *centred* rows; a pair counts only when both
n and n + g are present. Spikes at multiples of 10 (and 5, 2, 100) are the circles' signature
without any regression.
"""

from __future__ import annotations

import numpy as np


def cosine_by_gap(Yc: np.ndarray, n, max_gap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(gaps, mean_cos, counts)`` for g = 1..max_gap."""
    Yc = np.asarray(Yc, dtype=np.float64)
    n = np.asarray(n).astype(int).reshape(-1)
    norms = np.linalg.norm(Yc, axis=1)
    norms[norms == 0] = 1.0
    unit = Yc / norms[:, None]
    index = {int(v): i for i, v in enumerate(n)}
    gaps = np.arange(1, max_gap + 1)
    mean_cos = np.full(len(gaps), np.nan)
    counts = np.zeros(len(gaps), dtype=int)
    for j, g in enumerate(gaps):
        pairs = [(index[v], index[v + g]) for v in n.tolist() if (v + g) in index]
        if pairs:
            a, b = np.array(pairs).T
            mean_cos[j] = float((unit[a] * unit[b]).sum(axis=1).mean())
            counts[j] = len(pairs)
    return gaps, mean_cos, counts


def default_max_gap(hi: int) -> int:
    """max(50, hi/5) as in docs/PROTOCOL.md §5."""
    return int(max(50, hi // 5))
