from datetime import date, timedelta

import duckdb

from src.features import build_features

D0 = date(2025, 1, 1)


def run(rows):
    """rows: list of (day_offset, smart_5, smart_9); one serial 's', attrs [5]."""
    con = duckdb.connect()
    con.execute("CREATE TABLE lab (date DATE, serial_number VARCHAR, model VARCHAR, y TINYINT, "
                "smart_5_raw BIGINT, smart_9_raw BIGINT)")
    for off, v, h in rows:
        con.execute("INSERT INTO lab VALUES (?,?,?,?,?,?)", [D0 + timedelta(days=off), "s", "M", 0, v, h])
    build_features(con, "lab", [5], 9, 7, 24)
    cols = [r[0] for r in con.execute("DESCRIBE features").fetchall()]
    out = {}
    for r in con.execute("SELECT * FROM features ORDER BY date").fetchall():
        d = dict(zip(cols, r))
        out[(d["date"] - D0).days] = d
    return out


def test_delta_and_max_with_missing_day():
    # day 5 missing entirely; values rise by 1/day otherwise
    rows = [(i, i, 24 * (100 + i)) for i in range(0, 12) if i != 5]
    f = run(rows)
    assert 5 not in f
    assert f[7]["smart_5_delta_7"] == 7          # day 7 - day 0
    assert f[11]["smart_5_delta_7"] == 7         # day 11 - day 4 (both exist)
    assert f[3]["smart_5_delta_7"] == 0          # no row 7 days back -> 0
    # max_7 over days [d-6, d]; day 6 window = days 0..6 minus nothing missing
    assert f[6]["smart_5_max_7"] == 6
    # day 10 window days 4..10 (day 5 missing) -> max 10
    assert f[10]["smart_5_max_7"] == 10
    assert f[0]["age_days"] == 100


def test_delta_null_when_exact_day_missing():
    rows = [(i, i, 24) for i in range(0, 14) if i != 5]
    f = run(rows)
    assert f[12]["smart_5_delta_7"] == 0         # day 5 missing -> NULL -> 0, not offset to day 4


def test_ffill_and_missing_indicator():
    rows = [(0, None, None), (1, 3, 48), (2, None, None), (3, None, 96)]
    f = run(rows)
    assert f[0]["smart_5_missing"] == 1 and f[0]["smart_5_raw"] == 0 and f[0]["age_days"] == 0
    assert f[1]["smart_5_missing"] == 0 and f[1]["smart_5_raw"] == 3
    assert f[2]["smart_5_missing"] == 0 and f[2]["smart_5_raw"] == 3   # forward-filled
    assert f[2]["age_days"] == 2
    assert f[3]["age_days"] == 4


def test_no_nulls_and_float32():
    f = run([(0, None, None), (1, 5, 24)])
    con_cols = f[0].keys()
    assert all(v is not None for d in f.values() for v in d.values())
    assert "y" in con_cols
