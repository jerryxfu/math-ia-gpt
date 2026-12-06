import numpy as np

from mathia.validation import helix_1, log_grid, pca_ceiling, validate


def synthetic_helix(period: float = 150.0, seed: int = 0, noise: float = 0.1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = np.arange(1024, dtype=float)
    X = helix_1(n, period)
    X = (X - X.mean(0)) / X.std(0)
    Q, _ = np.linalg.qr(rng.normal(size=(64, 3)))
    return X @ Q.T + noise * rng.normal(size=(1024, 64))


def test_synthetic_helix_passes():
    wpe = synthetic_helix()
    out = validate(wpe, trials=30, seed=0, grid=log_grid(4, 2048, 40))
    p = out["payload"]
    assert abs(np.log(p["T_star"] / 150.0)) < 0.15
    assert p["criterion"]["passed"]
    assert p["ve_pca3"] > 0.7
    assert "period_10" in p["models"] and "digits" in p["models"]
    assert out["fitted"]["wheel"].shape == (1022, 2)


def test_pure_noise_fails():
    rng = np.random.default_rng(5)
    wpe = rng.normal(size=(1024, 64))
    out = validate(wpe, trials=30, seed=0, grid=log_grid(4, 2048, 20))
    assert not out["payload"]["criterion"]["passed"]


def test_pca_ceiling_bounds():
    rng = np.random.default_rng(2)
    Y = rng.normal(size=(200, 10))
    v = pca_ceiling(Y - Y.mean(0), 3)
    assert 0.3 <= v <= 1.0
    assert pca_ceiling(Y - Y.mean(0), 10) > 0.999999
