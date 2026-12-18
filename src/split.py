"""Phase 5: disk-disjoint, time-aware split (train -> gap -> val -> gap -> test).

Run: uv run python -m src.split
A serial's group is a stable md5 hash bucket; each group keeps only rows inside its own time window.
"""
from __future__ import annotations

from datetime import date, timedelta

import duckdb

from src.common import get_path, load_config, setup_logging

SPLITS = ["train", "val", "test"]


def compute_windows(start: date, last: date, fractions: dict, gap: int) -> dict[str, tuple[date, date]]:
    """Inclusive (start, end) per split. Weights apply to the days left after the two gaps;
    the rounding remainder goes to train, and test ends exactly on `last`."""
    total = (last - start).days + 1
    avail = total - 2 * gap
    if avail <= 0:
        raise ValueError("range too short for the gaps")
    wsum = sum(fractions[s] for s in SPLITS)
    val_len = int(avail * fractions["val"] / wsum)
    test_len = int(avail * fractions["test"] / wsum)
    train_len = avail - val_len - test_len
    tr = (start, start + timedelta(days=train_len - 1))
    va0 = tr[1] + timedelta(days=gap + 1)
    va = (va0, va0 + timedelta(days=val_len - 1))
    te0 = va[1] + timedelta(days=gap + 1)
    te = (te0, te0 + timedelta(days=test_len - 1))
    assert te[1] == last, (te[1], last)
    return {"train": tr, "val": va, "test": te}


def bucket_cutoffs(shares: dict, buckets: int) -> dict[str, int]:
    """Upper (exclusive) bucket bound per split from cumulative shares."""
    cum, out = 0.0, {}
    for s in SPLITS:
        cum += shares[s]
        out[s] = round(cum * buckets)
    out["test"] = buckets
    return out


def assign_split_sql(cutoffs: dict[str, int], buckets: int) -> str:
    b = f"(md5_number_lower(serial_number) % {buckets})"
    return (f"CASE WHEN {b} < {cutoffs['train']} THEN 'train' "
            f"WHEN {b} < {cutoffs['val']} THEN 'val' ELSE 'test' END")


def build_split(con: duckdb.DuckDBPyConnection, src: str, windows: dict, cutoffs: dict, buckets: int) -> None:
    """Create table `split_rows` (src columns + split) keeping only in-window rows."""
    w = " ".join(f"WHEN split = '{s}' THEN date BETWEEN DATE '{a}' AND DATE '{b}'" for s, (a, b) in windows.items())
    con.execute(f"""
        CREATE OR REPLACE TABLE split_rows AS
        SELECT * FROM (SELECT *, {assign_split_sql(cutoffs, buckets)} AS split FROM {src})
        WHERE CASE {w} END
    """)


def report(con, windows, cutoffs, buckets, log, out_csv=None) -> list[str]:
    n_all, d_all = con.execute("SELECT count(*), count(DISTINCT serial_number) FROM features").fetchone()
    n_kept, = con.execute("SELECT count(*) FROM split_rows").fetchone()
    log.info("rows dropped outside own window or in gaps: %d of %d", n_all - n_kept, n_all)
    for s in SPLITS:
        a, b = windows[s]
        log.info("window %-5s %s .. %s (%d days)", s, a, b, (b - a).days + 1)
    for s in SPLITS:
        disks, = con.execute(
            f"SELECT count(DISTINCT serial_number) FROM features WHERE {assign_split_sql(cutoffs, buckets)} = '{s}'"
        ).fetchone()
        log.info("group share %-5s disks=%d (%.3f)", s, disks, disks / d_all)
    lines, table = [], []
    q = """SELECT split, {m} count(*) rows, count(DISTINCT serial_number) disks, sum(y) pos_rows,
                  count(DISTINCT CASE WHEN y=1 THEN serial_number END) failed_disks
           FROM split_rows GROUP BY ALL ORDER BY ALL"""
    for m_expr in ["", "model,"]:
        for r in con.execute(q.format(m=m_expr)).fetchall():
            *key, rows, disks, pos, fd = r
            a, b = windows[key[0]]
            table.append({"split": key[0], "model": key[1] if len(key) > 1 else "ALL", "window_start": a,
                          "window_end": b, "rows": rows, "disks": disks, "positive_rows": int(pos),
                          "positive_rate": pos / rows, "failed_disks": fd})
            line = f"{' / '.join(map(str, key)):<28} rows={rows:>10,} disks={disks:>6,} pos_rows={pos:>7,} " \
                   f"pos_rate={pos / rows:.5f} failed_disks={fd:>4,}"
            log.info(line)
            lines.append(line)
    if out_csv is not None:
        import pandas as pd
        pd.DataFrame(table).to_csv(out_csv, index=False, float_format="%.6g")
    return lines


def main() -> None:
    cfg = load_config()
    log = setup_logging("split", cfg)
    sp = cfg["split"]
    horizon = cfg["label"]["horizon_days"]
    assert sp["gap_days"] >= horizon, "gap_days must be >= label horizon"
    processed = get_path(cfg, "processed", create=True)
    src = processed / cfg["features"]["output"]
    con = duckdb.connect()
    con.execute(f"CREATE VIEW features AS SELECT * FROM read_parquet('{src.as_posix()}')")
    dmin, dmax = con.execute("SELECT min(date), max(date) FROM features").fetchone()
    start = date.fromisoformat(cfg["data"]["start_date"])
    last = date.fromisoformat(cfg["data"]["end_date"]) - timedelta(days=horizon)
    assert (dmin, dmax) == (start, last), f"data range {dmin}..{dmax} != config {start}..{last}"
    windows = compute_windows(start, last, sp["window_fractions"], sp["gap_days"])
    buckets = sp["hash_buckets"]
    cut = bucket_cutoffs(sp["group_shares"], buckets)
    log.info("bucket cutoffs: %s", cut)
    build_split(con, "features", windows, cut, buckets)
    report(con, windows, cut, buckets, log, get_path(cfg, "results", create=True) / "split_counts.csv")
    for s in SPLITS:
        out = processed / f"{s}.parquet"
        tmp = out.with_suffix(".parquet.tmp")
        con.execute(f"COPY (SELECT * EXCLUDE (split) FROM split_rows WHERE split='{s}' "
                    f"ORDER BY serial_number, date) TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        tmp.replace(out)
        log.info("wrote %s", out)
    # verify the written files
    parts = {s: (processed / f"{s}.parquet").as_posix() for s in SPLITS}
    for s, p in parts.items():
        a, b = con.execute(f"SELECT min(date), max(date) FROM read_parquet('{p}')").fetchone()
        assert windows[s][0] <= a and b <= windows[s][1], (s, a, b)
    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        n, = con.execute(f"SELECT count(*) FROM (SELECT DISTINCT serial_number FROM read_parquet('{parts[x]}') "
                         f"INTERSECT SELECT DISTINCT serial_number FROM read_parquet('{parts[y]}'))").fetchone()
        assert n == 0, f"{n} serials in both {x} and {y}"
    log.info("verified: files inside windows, no serial in two splits")


if __name__ == "__main__":
    main()
