"""Step 2 — the dictionary (docs/PROTOCOL.md §5) → results/wte_{form}_{band}.json, data/fitted/wte_{form}_{band}.npz; Table 2, Figs. 3–5.

For each band of the clean range: take the wte rows, centre, fit the pre-registered model set, run the
shuffle null. The digits control is fitted on `full` only (constant inside a band).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from mathia.fit import fit_all, fitted_quantities
from mathia.inventory import clean_range
from mathia.results import base_payload, result_path, write_result
from mathia.vectors import band_mask, bands_for, centre, rows_for_numbers
from mathia.weights import MODEL_ID, ROOT, load_wte_wpe_vocab

FITTED_DIR = ROOT / "data" / "fitted"
TABLE_BANDS = ("full", "band10-99", "band100-hi")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--form", choices=["bare", "space"], required=True)
    ap.add_argument(
        "--bands", nargs="*", default=None, help="subset of full band10-99 band100-hi (default: all that fit)"
    )
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    trials = 20 if a.smoke else a.trials

    wte, _, vocab = load_wte_wpe_vocab()
    lo, hi = clean_range(vocab, a.form)
    n_all = np.arange(lo, hi + 1)
    Y_all = rows_for_numbers(wte, vocab, n_all, a.form)
    bands = bands_for(lo, hi)
    wanted = a.bands or [b for b in TABLE_BANDS if b in bands]
    print(f"form {a.form}: clean range {lo}..{hi} ({len(n_all)} numbers); bands {wanted}")

    for band in wanted:
        if band not in bands:
            raise SystemExit(f"band {band!r} does not fit inside the clean range {lo}..{hi}")
        mask = band_mask(n_all, bands[band])
        n = n_all[mask]
        Yc, stats = centre(Y_all[mask])
        t0 = time.time()
        res = fit_all(n, Yc, trials=trials, seed=a.seed, include_digits=(band == "full"))
        print(
            f"\n=== wte {a.form} {band}  (n = {n.min()}..{n.max()}, m = {len(n)}; mean-vector norm {stats['mean_vector_norm']:.3f}; {time.time() - t0:.1f} s)"
        )
        print(
            f"{'model':14s} {'k':>2s} {'VE %':>7s} {'VEstd %':>8s} {'null mean':>10s} {'p99':>7s} {'k/(m-1)':>8s}  verdict"
        )
        for name, s in res.items():
            verdict = ("above chance" if s["above_chance"] else "chance") + (
                f"  [{s['note']}]" if s["note"] else ""
            )
            print(
                f"{name:14s} {s['k']:2d} {100 * s['ve']:7.2f} {100 * s['ve_std']:8.2f} {100 * s['null_mean']:10.2f} {100 * s['null_p99']:7.2f} {100 * s['analytic_null']:8.2f}  {verdict}"
            )
        header = base_payload(
            kind="fits",
            source="wte",
            form=a.form,
            band=band,
            template=None,
            layer=None,
            layers=None,
            model_id=MODEL_ID,
            rng=bands[band],
            m=int(len(n)),
            d=int(Yc.shape[1]),
            centring=stats,
            trials=trials,
            seed=a.seed,
            smoke=a.smoke,
        )
        path = write_result(result_path(f"wte_{a.form}_{band}", smoke=a.smoke), dict(header, models=res))
        print("wrote", path)

    if not a.smoke:
        FITTED_DIR.mkdir(parents=True, exist_ok=True)
        for band in ("full", "band0-99"):
            if band not in bands:
                continue
            mask = band_mask(n_all, bands[band])
            Yc, _ = centre(Y_all[mask])
            q = fitted_quantities(n_all[mask], Yc)
            fp = FITTED_DIR / f"wte_{a.form}_{band}.npz"
            np.savez_compressed(fp, **q)
            print("wrote", fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
