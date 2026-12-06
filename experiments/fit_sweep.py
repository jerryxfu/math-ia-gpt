"""Step 3b — the layer sweep (docs/PROTOCOL.md §6) → results/sweep_{template}_{band}.json, data/fitted/sweep_{template}_band0-99.npz; Table 4, Figs. 7–8.

For each layer: centre across n, fit the model set, run the null — exactly docs/PROTOCOL.md §3, nothing layer-specific.
The layer-0 = dictionary check is repeated here and its max |diff| is stored in the result file.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from mathia.fit import fit_all, fitted_quantities
from mathia.inventory import clean_range
from mathia.results import base_payload, result_path, write_result
from mathia.sweep import TEMPLATES, layer0_matches_dictionary, load_capture
from mathia.vectors import band_mask, bands_for, centre, rows_for_numbers
from mathia.weights import MODEL_ID, ROOT, load_wte_wpe_vocab

HIDDEN_DIR = ROOT / "data" / "hidden"
FITTED_DIR = ROOT / "data" / "fitted"
SWEEP_BANDS = ("full", "band10-99")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", choices=list(TEMPLATES), required=True)
    ap.add_argument("--bands", nargs="*", default=None)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    trials = 20 if a.smoke else a.trials

    H, numbers, template = load_capture(HIDDEN_DIR / f"{a.template}_space.npz")
    assert template == TEMPLATES[a.template], (
        f"capture was made with {template!r}, expected {TEMPLATES[a.template]!r}"
    )
    wte, _, vocab = load_wte_wpe_vocab()
    lo, hi = clean_range(vocab, "space")
    assert numbers[0] == lo and numbers[-1] == hi and len(numbers) == hi - lo + 1, (
        "capture does not cover the space-form clean range"
    )
    rows = rows_for_numbers(wte, vocab, numbers, "space")
    diff = layer0_matches_dictionary(H[0], rows, tol=1e-6)
    print(
        f"template {a.template} = {template!r}: H {H.shape}; layer-0 = dictionary check max|diff| = {diff:.2e} (≤ 1e-6)"
    )

    bands = bands_for(lo, hi)
    wanted = a.bands or [b for b in SWEEP_BANDS if b in bands]
    layers = list(range(H.shape[0]))
    for band in wanted:
        mask = band_mask(numbers, bands[band])
        n = numbers[mask]
        t0 = time.time()
        layer_results = {}
        print(f"\n=== sweep {a.template} {band}  (n = {n.min()}..{n.max()}, m = {len(n)})")
        names = None
        for layer in layers:
            Yc, stats = centre(H[layer][mask].astype(np.float64))
            res = fit_all(n, Yc, trials=trials, seed=a.seed, include_digits=(band == "full"))
            layer_results[str(layer)] = {"centring": stats, "models": res}
            names = names or list(res)
            print(
                f"layer {layer:2d}  "
                + "  ".join(
                    f"{k}={100 * v['ve']:5.1f}{'*' if v['above_chance'] else ' '}" for k, v in res.items()
                )
            )
        print(f"({time.time() - t0:.1f} s)")
        header = base_payload(
            kind="fits",
            source="hidden",
            form="space",
            band=band,
            template=a.template,
            layer=None,
            layers=layers,
            model_id=MODEL_ID,
            rng=bands[band],
            m=int(len(n)),
            d=int(H.shape[2]),
            centring=None,
            trials=trials,
            seed=a.seed,
            smoke=a.smoke,
        )
        payload = dict(
            header,
            models=names,
            layer_results=layer_results,
            layer0_check_max_abs_diff=diff,
            template_text=template,
        )
        path = write_result(result_path(f"sweep_{a.template}_{band}", smoke=a.smoke), payload)
        print("wrote", path)

    if not a.smoke and "band0-99" in bands:
        mask = band_mask(numbers, bands["band0-99"])
        arrays = {"n": numbers[mask].astype(np.float64)}
        for layer in layers:
            Yc, _ = centre(H[layer][mask].astype(np.float64))
            q = fitted_quantities(numbers[mask], Yc)
            for key in ("wheel_10", "ve_period_10", "proj_linear", "ve_linear"):
                arrays[f"{key}_L{layer}"] = q[key]
        FITTED_DIR.mkdir(parents=True, exist_ok=True)
        fp = FITTED_DIR / f"sweep_{a.template}_band0-99.npz"
        np.savez_compressed(fp, **arrays)
        print("wrote", fp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
