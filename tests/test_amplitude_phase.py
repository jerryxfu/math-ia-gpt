import numpy as np

from mathia.features import trig
from mathia.fit import amplitude_phase, fit, fitted_quantities, magnitude_direction, period_plane, project


def test_identity_holds():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5), rng.normal(size=5)
    A, phi = amplitude_phase(a, b)
    x = np.linspace(0, 2 * np.pi, 50)[:, None]
    lhs = a * np.cos(x) + b * np.sin(x)
    rhs = A * np.cos(x - phi)
    assert np.allclose(lhs, rhs)


def test_period_plane_is_orthonormal_and_recovers_the_circle():
    rng = np.random.default_rng(1)
    n = np.arange(100, dtype=float)
    T = 10
    d = 30
    # an exact circle in a random plane of R^d
    Q, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    Y = trig(n, T) @ Q.T * 3.0
    beta, _, _ = fit(trig(n, T), Y)
    plane = period_plane(beta)
    assert np.allclose(plane @ plane.T, np.eye(2), atol=1e-10)
    W = project(Y, plane)
    radius = np.linalg.norm(W, axis=1)
    assert np.allclose(radius, radius[0])
    angle = np.arctan2(W[:, 1], W[:, 0])
    expected = 2 * np.pi * n / T
    # angles agree up to a fixed rotation of the plane
    delta = np.angle(np.exp(1j * (angle - expected)))
    assert np.allclose(delta, delta[0], atol=1e-8)


def test_period_2_plane_is_completed():
    n = np.arange(50, dtype=float)
    beta, _, _ = fit(trig(n, 2), np.outer(np.cos(np.pi * n), np.ones(4)))
    plane = period_plane(beta)
    assert np.allclose(plane @ plane.T, np.eye(2), atol=1e-10)


def test_magnitude_direction_and_fitted_quantities():
    n = np.arange(60, dtype=float)
    d = 12
    direction = np.zeros(d)
    direction[3] = 1.0
    Y = np.outer(n - n.mean(), direction) * 2.0
    beta, _, _ = fit(n[:, None], Y)
    u = magnitude_direction(beta[0])
    assert np.allclose(np.abs(u), direction)
    q = fitted_quantities(n, Y)
    assert q["proj_linear"].shape == (60,)
    assert q["wheel_10"].shape == (60, 2)
    assert float(q["ve_linear"]) > 0.999
