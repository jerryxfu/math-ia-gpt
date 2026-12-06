import numpy as np

from mathia.cosine import cosine_by_gap, default_max_gap


def test_planted_period_peaks_at_multiples_of_ten(planted):
    n, Y, _ = planted
    Yc = Y - Y.mean(axis=0)
    gaps, c, counts = cosine_by_gap(Yc, n, max_gap=30)
    assert gaps[0] == 1 and gaps[-1] == 30
    assert counts[0] == 99 and counts[-1] == 70
    assert (np.diff(counts) <= 0).all()
    assert c[9] > c[4] and c[9] > c[6]  # gap 10 beats gaps 5 and 7
    assert c[19] > c[14] and c[19] > c[16]  # gap 20 beats gaps 15 and 17


def test_holes_are_skipped():
    rng = np.random.default_rng(0)
    n = np.array([0, 1, 2, 5, 6])
    Yc = rng.normal(size=(5, 4))
    gaps, c, counts = cosine_by_gap(Yc, n, max_gap=4)
    assert counts.tolist() == [3, 1, 1, 2]
    assert np.isfinite(c).all()


def test_default_max_gap():
    assert default_max_gap(100) == 50
    assert default_max_gap(1000) == 200
