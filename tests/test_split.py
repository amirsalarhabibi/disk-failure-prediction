from datetime import date, timedelta

import duckdb

from src.split import SPLITS, bucket_cutoffs, build_split, compute_windows

FR = {"train": 0.5, "val": 0.2, "test": 0.2}
SH = {"train": 0.70, "val": 0.15, "test": 0.15}


def test_windows_add_up_no_overlap_and_gaps():
    for last_off in (515, 516, 520, 400):
        start = date(2025, 1, 1)
        last = start + timedelta(days=last_off)
        w = compute_windows(start, last, FR, 30)
        lens = {s: (w[s][1] - w[s][0]).days + 1 for s in SPLITS}
        total = (last - start).days + 1
        assert lens["train"] + lens["val"] + lens["test"] + 60 == total
        assert w["train"][0] == start and w["test"][1] == last
        assert (w["val"][0] - w["train"][1]).days - 1 == 30      # excluded days between windows
        assert (w["test"][0] - w["val"][1]).days - 1 == 30
        assert w["train"][1] < w["val"][0] and w["val"][1] < w["test"][0]
        assert all(l > 0 for l in lens.values())


def test_gap_at_least_label_horizon():
    w = compute_windows(date(2025, 1, 1), date(2026, 5, 31), FR, 30)
    horizon = 30
    assert (w["val"][0] - w["train"][1]).days > horizon
    assert (w["test"][0] - w["val"][1]).days > horizon


def test_cutoffs_and_group_shares_deterministic():
    cut = bucket_cutoffs(SH, 100)
    assert cut == {"train": 70, "val": 85, "test": 100}
    start = date(2025, 1, 1)
    last = start + timedelta(days=515)
    w = compute_windows(start, last, FR, 30)
    con = duckdb.connect()
    con.execute("CREATE TABLE f AS SELECT 'SER' || i::VARCHAR AS serial_number, "
                "DATE '2025-01-01' + (d * 5)::INT AS date, 0 AS y "
                "FROM range(10000) t(i), range(104) u(d)")
    build_split(con, "f", w, cut, 100)
    build_split_again = con.execute("SELECT serial_number, split FROM split_rows GROUP BY ALL").fetchall()
    # a serial belongs to exactly one split
    assert len({s for s, _ in build_split_again}) == len(build_split_again)
    build_split(con, "f", w, cut, 100)
    assert con.execute("SELECT serial_number, split FROM split_rows GROUP BY ALL").fetchall().__len__() \
        == len(build_split_again)
    shares = {s: n / 10000 for s, n in con.execute("SELECT split, count(DISTINCT serial_number) FROM split_rows GROUP BY 1").fetchall()}
    for s in SPLITS:
        assert abs(shares[s] - SH[s]) < 0.03, shares
    # rows respect each group's window
    for s in SPLITS:
        a, b = con.execute(f"SELECT min(date), max(date) FROM split_rows WHERE split='{s}'").fetchone()
        assert w[s][0] <= a and b <= w[s][1]
    # no serial in two splits
    n, = con.execute("SELECT count(*) FROM (SELECT serial_number FROM split_rows GROUP BY 1 HAVING count(DISTINCT split) > 1)").fetchone()
    assert n == 0
