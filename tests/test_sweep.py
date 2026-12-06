import numpy as np
import pytest

from mathia.sweep import (
    NUMBER_INDEX,
    TEMPLATES,
    check_tokenisation,
    layer0_matches_dictionary,
    load_capture,
    save_capture,
)


class StubTokenizer:
    """Fixed id lists: prefix tokens then the space-form number token (or a broken variant)."""

    def __init__(self, vocab, broken=None):
        self.vocab = vocab
        self.broken = broken or {}

    def get_vocab(self):
        return self.vocab

    def encode(self, text):
        prefix, _, num = text.rpartition(" ")
        n = int(num)
        if n in self.broken:
            return self.broken[n]
        words = ["The", "Ġnumber"] if prefix == "The number" else ["x", "Ġ="]
        return [self.vocab[w] for w in words] + [self.vocab["Ġ" + str(n)]]


def test_check_tokenisation_passes(toy_vocab):
    tok = StubTokenizer(toy_vocab)
    for template in TEMPLATES.values():
        assert check_tokenisation(tok, template, range(0, 50)) == NUMBER_INDEX + 1


def test_check_tokenisation_rejects_split_numbers(toy_vocab):
    tok = StubTokenizer(toy_vocab, broken={7: [0, 1, 5, 6]})
    with pytest.raises(ValueError, match="n=7"):
        check_tokenisation(tok, TEMPLATES["A"], range(0, 10))


def test_check_tokenisation_rejects_wrong_index(toy_vocab):
    tok = StubTokenizer(toy_vocab, broken={3: [0, toy_vocab["Ġ3"], 1]})
    with pytest.raises(ValueError, match="index 2"):
        check_tokenisation(tok, TEMPLATES["A"], range(0, 10))


def test_capture_round_trip(tmp_path):
    H = np.random.default_rng(0).normal(size=(13, 5, 8)).astype(np.float32)
    p = save_capture(tmp_path / "A_space.npz", H, [0, 1, 2, 3, 4], "The number {n}")
    H2, numbers, template = load_capture(p)
    assert np.array_equal(H, H2) and numbers.tolist() == [0, 1, 2, 3, 4] and template == "The number {n}"


def test_layer0_check():
    rng = np.random.default_rng(0)
    rows = rng.normal(size=(20, 6))
    H0 = rows + rng.normal(size=6)  # plus a constant positional vector
    assert layer0_matches_dictionary(H0, rows) < 1e-12
    with pytest.raises(AssertionError):
        layer0_matches_dictionary(H0 + rng.normal(size=(20, 6)) * 1e-3, rows)


@pytest.mark.model
def test_real_tokeniser_puts_the_number_at_index_2():
    from mathia.inventory import clean_range
    from mathia.weights import load_model_and_tokenizer, load_wte_wpe_vocab

    _, _, vocab = load_wte_wpe_vocab()
    _, tok = load_model_and_tokenizer("cpu")
    lo, hi = clean_range(vocab, "space")
    for template in TEMPLATES.values():
        assert check_tokenisation(tok, template, range(lo, hi + 1)) == 3
