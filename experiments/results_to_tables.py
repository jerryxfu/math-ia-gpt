"""Regenerate Tables 1–4, the headline tables and all_results_flat.csv from experiments/results/*.json (docs/PROTOCOL.md §8): python -m experiments.results_to_tables

Smoke runs are never included. No number in outputs/ is typed by hand.
"""

from __future__ import annotations

import argparse

from mathia.tables import build_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    written = build_all(a.results_dir, a.out_dir)
    for name, path in written.items():
        print(f"{name:28s} → {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
