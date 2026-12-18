from datetime import date, timedelta

import duckdb
import pytest

from src.label import build_labeled

END = date(2025, 12, 31)
H = 30
KEEP = ["date", "serial_number", "model", "smart_5_raw"]


def days(start, end):
    d = start
    while d <= end:
        yield d
        d += timedelta(days=1)


def run(disks):
    """disks: {serial: (list_of_dates, failure_date_or_None)} -> {serial: {date: y}}"""
    con = duckdb.connect()
    con.execute("CREATE TABLE src (date DATE, serial_number VARCHAR, model VARCHAR, failure INT, smart_5_raw BIGINT)")
    for s, (ds, f) in disks.items():
        for d in ds:
            con.execute("INSERT INTO src VALUES (?,?,?,?,?)", [d, s, "M", 1 if d == f else 0, 0])
    con.execute("INSERT INTO src VALUES (?,?,?,?,?)", [date(2025, 1, 1), "other", "OTHER", 0, 0])
    build_labeled(con, "src", ["M"], KEEP, END.isoformat(), H)
    out = {}
    for s, d, y in con.execute("SELECT serial_number, date, y FROM labeled").fetchall():
        out.setdefault(s, {})[d] = y
    cols = [r[0] for r in con.execute("DESCRIBE labeled").fetchall()]
    return out, cols


def test_failure_mid_range_and_boundary_and_rows_after():
    F = date(2025, 6, 30)
    # serial redeployed: rows continue after F
    out, cols = run({"a": (list(days(date(2025, 1, 1), date(2025, 8, 1))), F)})
    a = out["a"]
    assert max(a) == F                                   # rows after F dropped
    assert a[F] == 1 and a[F - timedelta(days=29)] == 1  # boundary inside
    assert a[F - timedelta(days=30)] == 0                # boundary outside
    assert sum(a.values()) == 30
    assert "failure" not in cols and "OTHER" not in str(out)
    assert "other" not in out


def test_healthy_disk_to_end_of_range_censors_last_30_days():
    out, _ = run({"h": (list(days(date(2025, 1, 1), END)), None)})
    assert max(out["h"]) == END - timedelta(days=H)
    assert sum(out["h"].values()) == 0


def test_failure_inside_last_30_days_keeps_positive_rows_before_cutoff():
    F = END - timedelta(days=10)
    out, _ = run({"f": (list(days(date(2025, 1, 1), F)), F)})
    f = out["f"]
    cutoff = END - timedelta(days=H)
    assert max(f) == cutoff
    # positives are [F-29, cutoff]: labelled 1 despite F itself being censored
    assert f[F - timedelta(days=29)] == 1
    assert f[cutoff] == 1
    assert f[F - timedelta(days=30)] == 0
    assert sum(f.values()) == (cutoff - (F - timedelta(days=29))).days + 1


def test_disappearing_disk_drops_last_30_calendar_days_with_gap():
    last = date(2025, 7, 31)
    ds = [d for d in days(date(2025, 1, 1), last) if not (date(2025, 7, 10) <= d <= date(2025, 7, 20))]
    out, _ = run({"g": (ds, None)})
    assert max(out["g"]) == last - timedelta(days=H)
    assert sum(out["g"].values()) == 0
    assert date(2025, 7, 1) in out["g"]  # not shifted by the gap


def test_failed_disk_not_treated_as_disappeared():
    F = date(2025, 5, 31)
    out, _ = run({"x": (list(days(date(2025, 1, 1), F)), F)})
    assert max(out["x"]) == F and out["x"][F] == 1


def test_disk_failing_on_first_row():
    F = date(2025, 3, 1)
    out, _ = run({"y": ([F], F)})
    assert out["y"] == {F: 1}
