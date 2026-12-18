"""Phase 3: labels (failure within `horizon` days) with censoring.

Run: uv run python -m src.label
Order matters: F and last_date are computed on the model-filtered data BEFORE any censoring,
otherwise a disk failing near the end of the range would lose its failure date.
"""
from __future__ import annotations

import duckdb

from src.common import get_path, load_config, setup_logging


def build_labeled(con: duckdb.DuckDBPyConnection, src: str, models: list[str], keep: list[str],
                  end_date: str, horizon: int) -> None:
    """Create table `labeled` (keep columns + y) from table/view `src`.

    src needs: date, serial_number, model, failure, and the `keep` columns.
    """
    mlist = ", ".join("'" + m.replace("'", "''") + "'" for m in models)
    cols = ", ".join(f"r.{c}" for c in keep)
    h1 = horizon - 1
    con.execute(f"""
        CREATE OR REPLACE TABLE _rows AS
        SELECT * FROM {src} WHERE model IN ({mlist})
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE _disk AS
        SELECT serial_number,
               min(CASE WHEN failure = 1 THEN date END) AS f_date,
               max(date) AS last_date
        FROM _rows GROUP BY serial_number
    """)
    # 1) drop rows after F, 2) label, 3) censor end of range, 4) censor tail of disappearing serials
    con.execute(f"""
        CREATE OR REPLACE TABLE labeled AS
        SELECT {cols},
               CASE WHEN d.f_date IS NOT NULL
                         AND r.date BETWEEN d.f_date - {h1} AND d.f_date THEN 1 ELSE 0 END::TINYINT AS y
        FROM _rows r JOIN _disk d USING (serial_number)
        WHERE (d.f_date IS NULL OR r.date <= d.f_date)
          AND r.date <= DATE '{end_date}' - {horizon}
          AND (d.f_date IS NOT NULL
               OR d.last_date >= DATE '{end_date}'
               OR r.date <= d.last_date - {horizon})
        ORDER BY r.serial_number, r.date
    """)


def log_stats(con: duckdb.DuckDBPyConnection, end_date: str, horizon: int, log) -> None:
    one = lambda q: con.execute(q).fetchone()
    for (m,) in con.execute("SELECT DISTINCT model FROM _rows ORDER BY 1").fetchall():
        fr, fd, multi = one(f"""
            SELECT coalesce(sum(failure),0), count(DISTINCT CASE WHEN failure=1 THEN serial_number END),
                   count(*) FILTER (WHERE n > 1)
            FROM (SELECT serial_number, failure, count(*) FILTER (WHERE failure=1) OVER (PARTITION BY serial_number) n
                  FROM _rows WHERE model='{m}')""")
        log.info("%s raw: failure rows=%d failed serials=%d rows of serials with >1 failure row=%d", m, fr, fd, multi)
    after_f, = one("SELECT count(*) FROM _rows r JOIN _disk d USING (serial_number) WHERE r.date > d.f_date")
    n_raw, = one("SELECT count(*) FROM _rows")
    n_lab, = one("SELECT count(*) FROM labeled")
    end_cut, = one(f"""SELECT count(*) FROM _rows r JOIN _disk d USING (serial_number)
        WHERE (d.f_date IS NULL OR r.date <= d.f_date) AND r.date > DATE '{end_date}' - {horizon}""")
    disappearing, = one(f"SELECT count(*) FROM _disk WHERE f_date IS NULL AND last_date < DATE '{end_date}'")
    tail_cut, = one(f"""SELECT count(*) FROM _rows r JOIN _disk d USING (serial_number)
        WHERE d.f_date IS NULL AND d.last_date < DATE '{end_date}'
          AND r.date <= DATE '{end_date}' - {horizon} AND r.date > d.last_date - {horizon}""")
    log.info("rows: raw=%d dropped_after_F=%d dropped_end_of_range=%d dropped_disappearing_tail=%d labeled=%d",
             n_raw, after_f, end_cut, tail_cut, n_lab)
    log.info("disappearing serials (no failure, last_date < end): %d", disappearing)
    n_failed, = one("SELECT count(*) FROM _disk WHERE f_date IS NOT NULL")
    surv, pos, maxpos = one("""SELECT count(*) FILTER (WHERE p > 0), coalesce(sum(p),0), coalesce(max(p),0)
        FROM (SELECT serial_number, sum(y) p FROM labeled GROUP BY serial_number)""")
    log.info("failed serials in raw=%d; with >=1 positive row after censoring=%d; positive rows=%d; max per disk=%d",
             n_failed, surv, pos, maxpos)
    multi_model, = one("SELECT count(*) FROM (SELECT serial_number FROM _rows GROUP BY 1 HAVING count(DISTINCT model)>1)")
    log.info("serials mapping to >1 model: %d", multi_model)
    for m, rows, disks, prow in con.execute(
            "SELECT model, count(*), count(DISTINCT serial_number), sum(y) FROM labeled GROUP BY model ORDER BY model").fetchall():
        fdisks, = one(f"SELECT count(DISTINCT serial_number) FROM labeled WHERE model='{m}' AND y=1")
        log.info("%s labeled: rows=%d disks=%d positive rows=%d failed disks=%d", m, rows, disks, prow, fdisks)


def main() -> None:
    cfg = load_config()
    log = setup_logging("label", cfg)
    interim = get_path(cfg, "interim")
    processed = get_path(cfg, "processed", create=True)
    out = processed / cfg["label"]["output"]
    horizon = cfg["label"]["horizon_days"]
    end_date = cfg["data"]["end_date"]
    con = duckdb.connect()
    glob = (interim / "*.parquet").as_posix()
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{glob}', union_by_name=true)")
    dmax, = con.execute("SELECT max(date) FROM raw").fetchone()
    assert str(dmax) == end_date, f"config end_date {end_date} != data max date {dmax}"
    if not cfg["disk_models"]:
        raise SystemExit("config.disk_models is empty")
    build_labeled(con, "raw", cfg["disk_models"], cfg["label"]["keep_columns"], end_date, horizon)
    log_stats(con, end_date, horizon, log)
    tmp = out.with_suffix(".parquet.tmp")
    con.execute(f"COPY labeled TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    tmp.replace(out)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
