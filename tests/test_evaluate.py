import numpy as np
import pandas as pd

from src.evaluate import disk_table, far_threshold, paired_bootstrap_diff, threshold_metrics


def test_disk_table_max_score_and_any_positive():
    df = pd.DataFrame({"serial_number": ["b", "b", "a", "a", "a"], "y": [0, 1, 0, 0, 0],
                       "p": [0.1, 0.9, 0.3, 0.2, 0.5]})
    t = disk_table(df)
    assert list(t["serial_number"]) == ["a", "b"]
    assert list(t["p"]) == [0.5, 0.9] and list(t["y"]) == [0, 1]


def test_far_threshold_respects_rate_even_with_ties():
    neg = np.concatenate([np.full(50, 0.7), np.linspace(0, 0.5, 950)])
    thr = far_threshold(neg, 0.01)       # k = 10 -> 11th largest = 0.7 (tie) -> strict > alarms none
    assert (neg > thr).mean() <= 0.01
    neg2 = np.linspace(0, 1, 1000)
    thr2 = far_threshold(neg2, 0.01)
    assert (neg2 > thr2).sum() == 10


def test_threshold_metrics_and_no_alarm_convention():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1])
    m = threshold_metrics(y, s, 0.5)
    assert m["recall"] == 0.5 and m["precision"] == 0.5 and m["far"] == 0.25
    z = threshold_metrics(y, s, 2.0)
    assert z["recall"] == 0 and z["precision"] == 0 and z["f1"] == 0


def test_paired_bootstrap_detects_better_score():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    good = y + rng.normal(0, 0.5, 2000)
    bad = rng.normal(0, 1, 2000)
    point, bm, lo, hi = paired_bootstrap_diff(y, good, bad, 200, 1, 0.95)
    assert point > 0 and lo > 0 and lo <= bm <= hi
