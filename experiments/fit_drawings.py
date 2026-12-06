"""The drawing data of the headline figures on 10–99 (docs/PROTOCOL.md §3.4–3.5) → data/fitted/wte_space_band10-99.npz, data/fitted/sweep_A_band10-99.npz

The number line and the wheel of the headline figures are drawn on 10–99, the range of the scores. The full run
saved the directions and the planes of its fits for 0–99 and for the full range only. This step
computes them for 10–99 from the cached dictionary and the cached layer vectors, with the code of the
run: the same centring and the same least-squares fit (``mathia.fit.fitted_quantities``).

Nothing goes through the model, no shuffle is run and no result file is written. Before anything is
saved, the variance explained recomputed here is compared with the one stored in
``experiments/results/`` (tolerance 1e-9). So each drawing is the picture of a fit whose score is in the
tables, and not a new fit.

For the wheel, each layer also gets its ``scale``: the typical length of a centred vector at that layer
(the root mean square of the lengths). Dividing a wheel by its scale lets two layers be drawn with the
same axes, although the vectors are much longer in the late layers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mathia.fit import fitted_quantities
from mathia.headline import MAIN_DRAWING_BAND, MAIN_FORM, MAIN_LAYERS, MAIN_MODELS, MAIN_TEMPLATE
from mathia.inventory import clean_range
from mathia.results import RESULTS_DIR, load_result, result_path
from mathia.sweep import TEMPLATES, load_capture
from mathia.vectors import band_mask, bands_for, centre, rows_for_numbers
from mathia.weights import ROOT, load_wte_wpe_vocab

HIDDEN_DIR = ROOT / "data" / "hidden"
FITTED_DIR = ROOT / "data" / "fitted"
TOLERANCE = 1e-9


def typical_length(Yc: np.ndarray) -> float:
    """The root mean square of the lengths of the centred vectors: √(Σ_j |v_j|² / m)."""
    return float(np.sqrt((np.asarray(Yc, dtype=np.float64) ** 2).sum(axis=1).mean()))


def dictionary_arrays(n: np.ndarray, Y: np.ndarray) -> dict[str, np.ndarray]:
    """The size directions, the planes and the scores of the dictionary rows ``Y`` of the numbers ``n``."""
    Yc, _ = centre(Y)
    return fitted_quantities(n, Yc)


def layer_arrays(n: np.ndarray, H: np.ndarray, layers) -> dict[str, np.ndarray]:
    """For each layer: the period-10 wheel, its score, the linear and log scores, and the scale."""
    arrays: dict[str, np.ndarray] = {"n": np.asarray(n, dtype=np.float64)}
    for layer in layers:
        Yc, _ = centre(np.asarray(H[layer], dtype=np.float64))
        q = fitted_quantities(n, Yc)
        arrays[f"wheel_10_L{layer}"] = q["wheel_10"]
        arrays[f"scale_L{layer}"] = np.asarray(typical_length(Yc))
        for model in MAIN_MODELS:
            arrays[f"ve_{model}_L{layer}"] = q[f"ve_{model}"]
    return arrays


def largest_gap_to_results(
    dictionary: dict[str, np.ndarray],
    layers: dict[str, np.ndarray],
    stored_dictionary: dict,
    stored_layers: dict,
) -> float:
    """The largest |recomputed VE − stored VE| over the three rules, the dictionary and every layer."""
    gaps = [
        abs(float(dictionary[f"ve_{model}"]) - stored_dictionary["models"][model]["ve"])
        for model in MAIN_MODELS
    ]
    for key in layers:
        if not key.startswith("ve_"):
            continue
        model, layer = key[3:].rsplit("_L", 1)
        stored = stored_layers["layer_results"][layer]["models"][model]["ve"]
        gaps.append(abs(float(layers[key]) - stored))
    return max(gaps)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--smoke", action="store_true", help="check against the smoke result files; write nothing"
    )
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    results_dir = RESULTS_DIR if a.results_dir is None else Path(a.results_dir)
    out_dir = FITTED_DIR if a.out_dir is None else Path(a.out_dir)

    wte, _, vocab = load_wte_wpe_vocab()
    lo, hi = clean_range(vocab, MAIN_FORM)
    band = bands_for(lo, hi)[MAIN_DRAWING_BAND]
    n_all = np.arange(lo, hi + 1)
    mask = band_mask(n_all, band)
    n = n_all[mask]
    dictionary = dictionary_arrays(n, rows_for_numbers(wte, vocab, n, MAIN_FORM))

    H, numbers, template = load_capture(HIDDEN_DIR / f"{MAIN_TEMPLATE}_{MAIN_FORM}.npz")
    assert template == TEMPLATES[MAIN_TEMPLATE], f"capture was made with {template!r}"
    assert numbers[0] == lo and numbers[-1] == hi, "capture does not cover the clean range"
    layers = layer_arrays(n, H[:, band_mask(numbers, band)], MAIN_LAYERS)

    gap = largest_gap_to_results(
        dictionary,
        layers,
        load_result(result_path(f"wte_{MAIN_FORM}_{MAIN_DRAWING_BAND}", a.smoke, results_dir)),
        load_result(result_path(f"sweep_{MAIN_TEMPLATE}_{MAIN_DRAWING_BAND}", a.smoke, results_dir)),
    )
    print(
        f"n = {n.min()}..{n.max()} (m = {len(n)}); largest gap to the stored VE: {gap:.1e} (≤ {TOLERANCE:g})"
    )
    if gap > TOLERANCE:
        raise SystemExit("the recomputed fits are not the fits of the result files; nothing written")
    if a.smoke:
        print("smoke: nothing written")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, arrays in (
        (f"wte_{MAIN_FORM}_{MAIN_DRAWING_BAND}", dictionary),
        (f"sweep_{MAIN_TEMPLATE}_{MAIN_DRAWING_BAND}", layers),
    ):
        path = out_dir / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
