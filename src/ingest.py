"""Phase 1: raw quarterly zips -> one parquet per quarter (all disk models).

Run: uv run python -m src.ingest
Resumable: quarters whose parquet already exists are skipped.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import duckdb

from src.common import get_path, load_config, setup_logging

INT_COLS = {"capacity_bytes", "failure"}
STR_COLS = {"serial_number", "model"}


def select_sql(keep: list[str], available: set[str]) -> str:
    parts = []
    for c in keep:
        if c not in available:
            parts.append(f"CAST(NULL AS BIGINT) AS {c}")
        elif c == "date":
            parts.append("CAST(date AS DATE) AS date")
        elif c in STR_COLS:
            parts.append(f"{c}")
        else:
            parts.append(f"TRY_CAST({c} AS BIGINT) AS {c}")
    return ", ".join(parts)


def extract_csvs(zpath: Path, dest: Path) -> int:
    """Extract only *.csv members, flattened to their basename (no path traversal)."""
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".csv"):
                continue
            target = dest / Path(info.filename).name
            with z.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, 1024 * 1024)
            n += 1
    return n


def ingest_zip(zpath: Path, out_path: Path, tmp_root: Path, keep: list[str], log) -> None:
    quarter = zpath.stem
    tmp = tmp_root / quarter
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    try:
        n = extract_csvs(zpath, tmp)
        log.info("%s: extracted %d csv files", quarter, n)
        glob = (tmp / "*.csv").as_posix()
        con = duckdb.connect()
        src = f"read_csv('{glob}', union_by_name=true, all_varchar=true, header=true)"
        available = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM {src}").fetchall()}
        missing = [c for c in keep if c not in available]
        if missing:
            log.warning("%s: columns missing, filled with NULL: %s", quarter, missing)
        tmp_out = out_path.with_suffix(".parquet.tmp")
        con.execute(
            f"COPY (SELECT {select_sql(keep, available)} FROM {src}) "
            f"TO '{tmp_out.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        tmp_out.replace(out_path)
        rows, serials, fails, dmin, dmax, ndays = con.execute(
            f"SELECT count(*), count(DISTINCT serial_number), sum(failure), min(date), max(date), "
            f"count(DISTINCT date) FROM read_parquet('{out_path.as_posix()}')"
        ).fetchone()
        log.info("%s: rows=%d serials=%d failures=%s dates=%s..%s (%d days)",
                 quarter, rows, serials, fails, dmin, dmax, ndays)
        con.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    cfg = load_config()
    log = setup_logging("ingest", cfg)
    raw = get_path(cfg, "raw")
    interim = get_path(cfg, "interim", create=True)
    tmp_root = get_path(cfg, "tmp", create=True)
    keep = cfg["data"]["keep_columns"]
    zips = sorted(raw.glob("*.zip"))
    if not zips:
        log.error("no zip files in %s", raw)
        raise SystemExit(1)
    for z in zips:
        out = interim / f"{z.stem}.parquet"
        if out.exists():
            log.info("%s: parquet exists, skipping", z.stem)
            continue
        ingest_zip(z, out, tmp_root, keep, log)
    shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
