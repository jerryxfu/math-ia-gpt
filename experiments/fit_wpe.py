"""Step 1 — validation on wpe, the known helix (docs/PROTOCOL.md §4) → results/wpe.json, data/fitted/wpe_Tstar.npz, Table 3, Fig. 1.

Exits non-zero when the pre-registered pass criterion fails, which stops `make baseline` after this step.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from mathia.results import base_payload, result_path, write_result
from mathia.validation import validate
from mathia.weights import MODEL_ID, ROOT, load_wte_wpe_vocab

FITTED_DIR = ROOT / "data" / "fitted"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--smoke", action="store_true", help="20 null trials; output flagged and excluded from tables"
    )
    a = ap.parse_args(argv)
    trials = 20 if a.smoke else a.trials

    _, wpe, _ = load_wte_wpe_vocab()
    t0 = time.time()
    out = validate(wpe, trials=trials, seed=a.seed)
    v = out["payload"]
    crit = v["criterion"]
    print(f"wpe rows {v['rows'][0]}..{v['rows'][1]} (m = {v['m']}), {time.time() - t0:.1f} s")
    print(f"VE_PCA3 = {v['ve_pca3']:.4f}   T* = {v['T_star']:.1f}   VE(T*) = {v['ve_star']:.4f}")
    print(
        f"null at T*: mean {v['null_star']['null_mean']:.4f}  p99 {v['null_star']['null_p99']:.4f}  analytic {v['analytic_null_star']:.4f}"
    )
    print(
        f"ratio to ceiling {crit['ratio_to_ceiling']:.3f} (≥ {crit['ceiling_fraction']})   margin over p99 {crit['margin_over_p99']:.3f} (≥ {crit['wide_margin']})"
    )
    print("VALIDATION", "PASS" if crit["passed"] else "FAIL")
    print(f"{'model':14s} {'k':>2s} {'VE %':>7s} {'null mean':>10s} {'p99':>7s} {'k/(m-1)':>8s}")
    for name, s in v["models"].items():
        print(
            f"{name:14s} {s['k']:2d} {100 * s['ve']:7.2f} {100 * s['null_mean']:10.2f} {100 * s['null_p99']:7.2f} {100 * s['analytic_null']:8.2f}"
        )

    header = base_payload(
        kind="validation",
        source="wpe",
        form=None,
        band="pos1-1022",
        template=None,
        layer=None,
        layers=None,
        model_id=MODEL_ID,
        rng=v["rows"],
        m=v["m"],
        d=int(wpe.shape[1]),
        centring=v["centring"],
        trials=trials,
        seed=a.seed,
        smoke=a.smoke,
    )
    validation = {
        k: v[k]
        for k in (
            "ve_pca3",
            "scan",
            "T_star",
            "ve_star",
            "k_star",
            "analytic_null_star",
            "null_star",
            "criterion",
        )
    }
    payload = dict(header, models=v["models"], validation=validation)
    path = write_result(result_path("wpe", smoke=a.smoke), payload)
    print("wrote", path)
    if not a.smoke:
        FITTED_DIR.mkdir(parents=True, exist_ok=True)
        fp = Path(FITTED_DIR / "wpe_Tstar.npz")
        np.savez_compressed(fp, **out["fitted"])
        print("wrote", fp)
    return 0 if crit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
