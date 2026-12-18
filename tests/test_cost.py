import numpy as np

from src.cost import cost_at, optimal_threshold


def brute(y, s, r, cfp):
    cands = list(np.unique(s)) + [np.inf]
    best = min(cost_at(y, s, t, r, cfp)[0] for t in cands)
    return best


def test_optimal_matches_bruteforce_random():
    rng = np.random.default_rng(0)
    for _ in range(50):
        n = 200
        y = (rng.random(n) < 0.1).astype(int)
        s = np.round(rng.random(n) * 0.5 + 0.4 * y, 1)      # coarse -> many ties
        for r in (5, 20, 100):
            thr, c = optimal_threshold(y, s, r, 1)
            assert c == cost_at(y, s, thr, r, 1)[0] == brute(y, s, r, 1)


def test_no_alarm_chosen_when_scores_useless_and_r_small():
    y = np.array([1] + [0] * 99)
    s = np.full(100, 0.5)
    thr, c = optimal_threshold(y, s, 5, 1)          # alarming everyone costs 99 > 5
    assert thr == float("inf") and c == 5


def test_perfect_separation_cost_zero_and_highest_threshold_on_ties():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.2, 0.1, 0.1])
    thr, c = optimal_threshold(y, s, 10, 1)
    assert c == 0 and thr == 0.8          # highest threshold among zero-cost cuts (0.8, not 0.2.. none worse)


def test_all_alarm_when_r_huge():
    y = np.array([1, 0, 0, 0])
    s = np.array([0.1, 0.9, 0.8, 0.7])
    thr, c = optimal_threshold(y, s, 100, 1)        # catch the positive: alarm all, cost 3
    assert c == 3 and thr == 0.1
