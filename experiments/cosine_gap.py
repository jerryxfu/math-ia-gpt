"""Cosine similarity by gap on the centred wte rows (docs/PROTOCOL.md §5) → results/cosine_gap_wte_{form}.json; Fig. 6."""

from __future__ import annotations

import argparse

import numpy as np

from mathia.cosine import cosine_by_gap, default_max_gap
from mathia.inventory import clean_range
from mathia.results import SCHEMA, provenance, result_path, write_result
from mathia.vectors import centre, rows_for_numbers
from mathia.weights import MODEL_ID, load_wte_wpe_vocab


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--form", choices=["bare", "space"], required=True)
    ap.add_argument("--max-gap", type=int, default=None, help="default max(50, hi/5)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)

    wte, _, vocab = load_wte_wpe_vocab()
    lo, hi = clean_range(vocab, a.form)
    n = np.arange(lo, hi + 1)
    Yc, stats = centre(rows_for_numbers(wte, vocab, n, a.form))
    max_gap = a.max_gap or default_max_gap(hi)
    gaps, c, counts = cosine_by_gap(Yc, n, max_gap)
    print(f"form {a.form}: numbers {lo}..{hi}, gaps 1..{max_gap}")
    top = np.argsort(-np.nan_to_num(c, nan=-9))[:8]
    print("largest mean cosines at gaps:", ", ".join(f"{int(gaps[i])} ({c[i]:.3f})" for i in sorted(top)))
    payload = {
        "schema": SCHEMA,
        "kind": "cosine",
        "source": "wte",
        "form": a.form,
        "band": "full",
        "model_id": MODEL_ID,
        "range": [int(lo), int(hi)],
        "m": int(len(n)),
        "d": int(Yc.shape[1]),
        "centring": stats,
        "smoke": a.smoke,
        "provenance": provenance(),
        "gaps": gaps.tolist(),
        "mean_cos": [None if np.isnan(x) else float(x) for x in c],
        "counts": counts.tolist(),
    }
    path = write_result(result_path(f"cosine_gap_wte_{a.form}", smoke=a.smoke), payload)
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
