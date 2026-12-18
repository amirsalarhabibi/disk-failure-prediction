import numpy as np

from src.train import signed_log1p, undersample


def test_undersample_keeps_all_positives_and_ratio_and_is_seeded():
    y = np.array([1] * 20 + [0] * 5000)
    a = undersample(y, 10, seed=3)
    b = undersample(y, 10, seed=3)
    c = undersample(y, 10, seed=4)
    assert (a == b).all() and not (a == c).all()
    assert y[a].sum() == 20 and (y[a] == 0).sum() == 200
    assert set(np.flatnonzero(y == 1)) <= set(a)


def test_undersample_with_few_negatives():
    y = np.array([1] * 5 + [0] * 20)
    assert len(undersample(y, 10, seed=0)) == 25


def test_signed_log1p_handles_negative_deltas():
    x = np.array([-3.0, 0.0, 3.0])
    out = signed_log1p(x)
    assert np.isfinite(out).all() and out[0] == -out[2] and out[1] == 0
