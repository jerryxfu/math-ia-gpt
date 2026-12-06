import numpy as np

from mathia.features import MODELS, trig
from mathia.fit import (
    analytic_null,
    fit,
    fit_all,
    per_coordinate_r2,
    variance_explained,
    variance_explained_residual,
    variance_explained_std,
)


def test_exact_data_gives_ve_one():
    rng = np.random.default_rng(0)
    n = np.arange(50, dtype=float)
    X = trig(n, 10)
    Y = X @ rng.normal(size=(2, 7)) + rng.normal(size=7)
    assert abs(variance_explained(X, Y) - 1.0) < 1e-12
    beta, c, resid = fit(X, Y)
    assert beta.shape == (2, 7) and c.shape == (7,)
    assert np.abs(resid).max() < 1e-10


def test_projection_form_equals_residual_form(planted):
    n, Y, _ = planted
    for name in ("linear", "log", "period_10", "period_2", "helix_linear"):
        X = MODELS[name](n)
        assert abs(variance_explained(X, Y) - variance_explained_residual(X, Y)) < 1e-10


def test_planted_period_is_found(planted):
    n, Y, share = planted
    res = fit_all(n, Y, trials=50, seed=0, include_digits=False)
    assert res["period_10"]["ve"] > 5 * res["period_5"]["ve"]
    assert res["period_10"]["above_chance"]
    assert not res["period_5"]["above_chance"]
    assert abs(res["helix_linear"]["ve"] - share) < 0.06
    assert res["helix_linear"]["k"] == 8 and res["period_2"]["k"] == 1


def test_ve_std_close_to_ve_on_isotropic_data(planted):
    n, Y, _ = planted
    X = MODELS["helix_linear"](n)
    assert abs(variance_explained(X, Y) - variance_explained_std(X, Y)) < 0.05


def test_fit_all_keys_and_note():
    rng = np.random.default_rng(3)
    n = np.arange(10, 100, dtype=float)
    Y = rng.normal(size=(90, 20))
    res = fit_all(n, Y, trials=20, seed=1, include_digits=False)
    assert "digits" not in res
    assert res["period_100"]["note"] == "one cycle or less"
    for stats in res.values():
        for key in (
            "k",
            "m",
            "ve",
            "ve_std",
            "null_mean",
            "null_sd",
            "null_p95",
            "null_p99",
            "analytic_null",
            "above_chance",
            "note",
        ):
            assert key in stats
        assert stats["analytic_null"] == analytic_null(stats["k"], 90)


def test_per_coordinate_r2(planted):
    n, Y, _ = planted
    r2 = per_coordinate_r2(MODELS["helix_linear"](n), Y)
    assert r2.shape == (Y.shape[1],)
    assert (r2 >= 0).all() and (r2 <= 1).all()
    assert abs(r2.mean() - 0.8) < 0.1  # isotropic planting: every coordinate shares the signal
