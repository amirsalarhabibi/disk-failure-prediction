"""Phase 4: features from labeled rows (DuckDB window functions, past-only).

Run: uv run python -m src.features
Per attribute a: smart_a_raw (forward-filled), smart_a_delta_7, smart_a_max_7, smart_a_missing.
Plus age_days = smart_9_raw / hours_per_day.
"""
from __future__ import annotations

import duckdb

from src.common import get_path, load_config, setup_logging


def feature_columns(attrs: list[int], w: int) -> list[str]:
    cols = []
    for a in attrs:
        cols += [f"smart_{a}_raw", f"smart_{a}_delta_{w}", f"smart_{a}_max_{w}", f"smart_{a}_missing"]
    return cols + ["age_days"]


def build_features(con: duckdb.DuckDBPyConnection, src: str, attrs: list[int], age_attr: int,
                   w: int, hours_per_day: int) -> list[str]:
    """Create table `features` from table/view `src` (date, serial_number, model, y, smart_*_raw)."""
    ff = ", ".join(
        f"last_value(smart_{a}_raw IGNORE NULLS) OVER (PARTITION BY serial_number ORDER BY date "
        f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS v{a}" for a in attrs)
    ff += (f", last_value(smart_{age_attr}_raw IGNORE NULLS) OVER (PARTITION BY serial_number ORDER BY date "
           f"ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS vage")
    mx = ", ".join(
        f"max(v{a}) OVER (PARTITION BY serial_number ORDER BY date "
        f"RANGE BETWEEN INTERVAL {w - 1} DAYS PRECEDING AND CURRENT ROW) AS m{a}" for a in attrs)
    con.execute(f"CREATE OR REPLACE TABLE _ff AS SELECT date, serial_number, model, y, {ff} FROM {src}")
    con.execute(f"CREATE OR REPLACE TABLE _mx AS SELECT *, {mx} FROM _ff")
    sel = []
    for a in attrs:
        sel += [
            f"coalesce(c.v{a}, 0)::FLOAT AS smart_{a}_raw",
            f"coalesce(c.v{a} - p.v{a}, 0)::FLOAT AS smart_{a}_delta_{w}",
            f"coalesce(c.m{a}, 0)::FLOAT AS smart_{a}_max_{w}",
            f"(c.v{a} IS NULL)::FLOAT AS smart_{a}_missing",
        ]
    sel.append(f"(coalesce(c.vage, 0) / {hours_per_day})::FLOAT AS age_days")
    con.execute(f"""
        CREATE OR REPLACE TABLE features AS
        SELECT c.serial_number, c.date, c.model, c.y, {", ".join(sel)}
        FROM _mx c LEFT JOIN _ff p
          ON p.serial_number = c.serial_number AND p.date = c.date - {w}
        ORDER BY c.serial_number, c.date
    """)
    return feature_columns(attrs, w)


def main() -> None:
    cfg = load_config()
    log = setup_logging("features", cfg)
    processed = get_path(cfg, "processed", create=True)
    out = processed / cfg["features"]["output"]
    src = processed / cfg["label"]["output"]
    con = duckdb.connect()
    con.execute(f"CREATE VIEW lab AS SELECT * FROM read_parquet('{src.as_posix()}')")
    cols = build_features(con, "lab", cfg["data"]["smart_attributes"], cfg["data"]["age_attribute"],
                          cfg["features"]["window_days"], cfg["features"]["hours_per_day"])
    log.info("feature list (%d): %s", len(cols), cols)
    nulls = con.execute("SELECT " + ", ".join(f"count(*) FILTER (WHERE {c} IS NULL)" for c in cols)
                        + " FROM features").fetchone()
    assert sum(nulls) == 0, f"NULLs in features: {dict(zip(cols, nulls))}"
    n_rows, n_lab = con.execute("SELECT (SELECT count(*) FROM features), (SELECT count(*) FROM lab)").fetchone()
    assert n_rows == n_lab, (n_rows, n_lab)
    log.info("rows=%d, no NULLs in feature columns", n_rows)
    for a in cfg["data"]["smart_attributes"]:
        r, = con.execute(f"SELECT avg(smart_{a}_missing) FROM features").fetchone()
        log.info("smart_%d_missing rate=%.6f", a, r)
    age0, = con.execute("SELECT avg((age_days = 0)::INT) FROM features").fetchone()
    log.info("age_days == 0 rate=%.6f", age0)
    tmp = out.with_suffix(".parquet.tmp")
    con.execute(f"COPY features TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    tmp.replace(out)
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
