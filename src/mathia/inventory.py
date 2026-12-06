"""Step 0 — which integers are a single token (docs/PROTOCOL.md §2, the design constraint).

``"42"`` is the bare form; ``" 42"`` (stored as ``"Ġ42"`` in ``vocab.json``) is the space form,
the one that appears mid-sentence. All dictionary fits use the *clean range*: the longest
run of single-token integers starting at 0.
"""

from __future__ import annotations

import numpy as np

SPACE = "Ġ"  # the byte-level BPE marker for a leading space ("Ġ")
FORMS = ("bare", "space")


def token_string(n: int, form: str) -> str:
    """The vocabulary key of integer ``n`` in the given form."""
    if form == "bare":
        return str(n)
    if form == "space":
        return SPACE + str(n)
    raise ValueError(f"form must be 'bare' or 'space', got {form!r}")


def single_token_numbers(vocab: dict[str, int], max_n: int = 1000, form: str = "bare") -> list[int]:
    """Sorted integers in 0..max_n that are one token in ``form`` (``"both"`` = in both forms)."""
    if form == "both":
        return [
            n
            for n in range(max_n + 1)
            if token_string(n, "bare") in vocab and token_string(n, "space") in vocab
        ]
    return [n for n in range(max_n + 1) if token_string(n, form) in vocab]


def contiguous_runs(xs) -> list[tuple[int, int]]:
    """``[0, 1, 2, 5, 6] -> [(0, 2), (5, 6)]``; the first run starting at 0 is the clean range."""
    runs: list[list[int]] = []
    for x in xs:
        x = int(x)
        if runs and x == runs[-1][1] + 1:
            runs[-1][1] = x
        else:
            runs.append([x, x])
    return [(a, b) for a, b in runs]


def clean_range(vocab: dict[str, int], form: str, max_n: int = 1000) -> tuple[int, int]:
    """The run of single-token integers that starts at 0, as ``(lo, hi)`` (docs/PROTOCOL.md §2 decision rule)."""
    runs = contiguous_runs(single_token_numbers(vocab, max_n, form))
    if not runs or runs[0][0] != 0:
        raise ValueError(f"no run starting at 0 for form {form!r}")
    return runs[0]


def token_ids(vocab: dict[str, int], numbers, form: str = "bare") -> np.ndarray:
    """Token ids of ``numbers`` in ``form``, in the order given."""
    return np.array([vocab[token_string(int(n), form)] for n in numbers], dtype=np.int64)


def inventory_report(vocab: dict[str, int], max_n: int = 1000, n_gaps: int = 5) -> dict:
    """What ``inventory.json`` stores (docs/PROTOCOL.md §2, Table 1): per form the count, clean range and first gaps."""
    report: dict = {"max_n": max_n, "forms": {}}
    for form in FORMS:
        ns = single_token_numbers(vocab, max_n, form)
        runs = contiguous_runs(ns)
        lo, hi = runs[0]
        gaps = []
        for (_, a), (b, _) in zip(runs[:-1], runs[1:], strict=False):
            gaps.append([a + 1, b - 1])
        report["forms"][form] = {
            "count": len(ns),
            "clean_range": [lo, hi],
            "first_gaps": gaps[:n_gaps],
            "n_runs": len(runs),
        }
    both = single_token_numbers(vocab, max_n, "both")
    both_runs = contiguous_runs(both)
    report["both"] = {"count": len(both), "clean_range": list(both_runs[0])}
    return report
