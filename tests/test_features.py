import numpy as np

from mathia.features import MODELS, PERIODS, digits, effective_k, helix_linear, period_note, trig

n = np.arange(0, 200)


def test_column_counts():
    assert MODELS["linear"](n).shape == (200, 1)
    assert MODELS["log"](n).shape == (200, 1)
    for T in PERIODS:
        assert MODELS[f"period_{T}"](n).shape == (200, 2)
    assert helix_linear(n).shape == (200, 9)
    assert MODELS["helix_log"](n).shape == (200, 9)
    assert list(MODELS) == [
        "linear",
        "log",
        "digits",
        "period_2",
        "period_5",
        "period_10",
        "period_100",
        "helix_linear",
        "helix_log",
    ]


def test_effective_k():
    assert effective_k(MODELS["period_2"](n)) == 1
    assert effective_k(MODELS["period_10"](n)) == 2
    assert effective_k(helix_linear(n)) == 8
    assert effective_k(MODELS["helix_log"](n)) == 8
    assert effective_k(MODELS["linear"](n)) == 1
    assert effective_k(digits(n)) == 2  # three indicators summing to the intercept


def test_digits_indicators_sum_to_one():
    D = digits(n)
    assert D.shape == (200, 3)
    assert np.allclose(D.sum(axis=1), 1.0)
    assert D[:10, 0].all() and D[10:100, 1].all() and D[100:, 2].all()


def test_trig_is_a_circle():
    X = trig(n, 10)
    assert np.allclose((X**2).sum(axis=1), 1.0)
    assert np.allclose(X[0], X[10])


def test_period_note():
    assert period_note("period_100", 89) == "one cycle or less"
    assert period_note("period_10", 89) == ""
    assert period_note("linear", 5) == ""
