import numpy as np
import pytest


@pytest.mark.model
def test_layer0_equals_centred_space_dictionary():
    from mathia.inventory import clean_range
    from mathia.sweep import TEMPLATES, capture, layer0_matches_dictionary
    from mathia.vectors import rows_for_numbers
    from mathia.weights import load_model_and_tokenizer, load_wte_wpe_vocab

    wte, _, vocab = load_wte_wpe_vocab()
    model, tok = load_model_and_tokenizer("cpu")
    lo, hi = clean_range(vocab, "space")
    numbers = np.arange(lo, min(hi, lo + 40) + 1)
    H = capture(model, tok, TEMPLATES["A"], numbers, batch_size=16)
    rows = rows_for_numbers(wte, vocab, numbers, "space")
    assert layer0_matches_dictionary(H[0], rows, tol=1e-6) < 1e-6
