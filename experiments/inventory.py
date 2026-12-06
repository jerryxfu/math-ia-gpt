"""Step 0 — inventory of single-token integers (docs/PROTOCOL.md §2) → experiments/results/inventory.json, Table 1."""

from __future__ import annotations

import argparse

from mathia.inventory import inventory_report
from mathia.results import SCHEMA, provenance, result_path, write_result
from mathia.weights import MODEL_ID, load_wte_wpe_vocab


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-n", type=int, default=1000)
    ap.add_argument(
        "--smoke", action="store_true", help="flag the output (the inventory itself is identical)"
    )
    a = ap.parse_args(argv)

    wte, wpe, vocab = load_wte_wpe_vocab()
    print(f"wte {wte.shape}   wpe {wpe.shape}   vocab {len(vocab)}")
    rep = inventory_report(vocab, max_n=a.max_n)
    for form, f in rep["forms"].items():
        lo, hi = f["clean_range"]
        print(
            f"{form:6s}  single tokens: {f['count']:4d} of {a.max_n + 1}   clean range {lo}..{hi}   first gaps {f['first_gaps']}"
        )
    lo, hi = rep["both"]["clean_range"]
    print(f"both    {rep['both']['count']} numbers, contiguous from {lo} to {hi}")

    payload = {
        "schema": SCHEMA,
        "kind": "inventory",
        "model_id": MODEL_ID,
        "smoke": a.smoke,
        "provenance": provenance(),
        "inventory": rep,
    }
    out = write_result(result_path("inventory", smoke=a.smoke), payload)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
