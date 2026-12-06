"""Step 3a — hidden-state capture at the number's position (docs/PROTOCOL.md §6) → data/hidden/{template}_space.npz.

One forward pass per number (batched), all 13 states, the vector at index 2. The tokenisation assertion
runs first and refuses to capture if any number is not one token at that index. The layer-0 = dictionary
check (docs/PROTOCOL.md §6) runs right after the capture.
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from mathia.inventory import clean_range
from mathia.sweep import TEMPLATES, capture, check_tokenisation, layer0_matches_dictionary, save_capture
from mathia.vectors import rows_for_numbers
from mathia.weights import ROOT, load_model_and_tokenizer, load_wte_wpe_vocab

HIDDEN_DIR = ROOT / "data" / "hidden"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--template", choices=[*TEMPLATES, "all"], default="all")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None, help="cpu or mps (default: mps if available)")
    a = ap.parse_args(argv)

    wte, _, vocab = load_wte_wpe_vocab()
    lo, hi = clean_range(vocab, "space")
    numbers = np.arange(lo, hi + 1)
    model, tok = load_model_and_tokenizer(a.device)
    print(
        f"model on {next(model.parameters()).device}; space-form clean range {lo}..{hi} ({len(numbers)} numbers)"
    )
    rows = rows_for_numbers(wte, vocab, numbers, "space")
    for key in TEMPLATES if a.template == "all" else [a.template]:
        template = TEMPLATES[key]
        length = check_tokenisation(tok, template, numbers)
        t0 = time.time()
        H = capture(model, tok, template, numbers, batch_size=a.batch_size)
        diff = layer0_matches_dictionary(H[0], rows, tol=1e-6)
        path = save_capture(HIDDEN_DIR / f"{key}_space.npz", H, numbers, template)
        print(
            f"template {key} = {template!r}: sequence length {length}, H {H.shape}, {time.time() - t0:.1f} s; layer-0 check max|diff| = {diff:.2e} (≤ 1e-6) → {path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
