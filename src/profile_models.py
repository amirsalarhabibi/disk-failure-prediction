"""Phase 2: per disk-model profile (drives, failures, drive-days, SMART NULL rates).

Run: uv run python -m src.profile_models
Writes results/model_profile.csv sorted by failures and logs a proposal.
"""
from __future__ import annotations

import duckdb

from src.common import get_path, load_config, setup_logging


def build_profile(con: duckdb.DuckDBPyConnection, glob: str, attrs: list[int]) -> "duckdb.DuckDBPyRelation":
    null_cols = ", ".join(
        f"avg(CASE WHEN smart_{a}_raw IS NULL THEN 1.0 ELSE 0.0 END) AS null_rate_{a}" for a in attrs
    )
    return con.sql(
        f"""
        SELECT model,
               count(DISTINCT serial_number) AS drives,
               coalesce(sum(failure), 0)::BIGINT AS failures,
               count(*) AS drive_days,
               {null_cols}
        FROM read_parquet('{glob}', union_by_name=true)
        GROUP BY model
        ORDER BY failures DESC, drive_days DESC
        """
    )


def main() -> None:
    cfg = load_config()
    log = setup_logging("profile_models", cfg)
    interim = get_path(cfg, "interim")
    results = get_path(cfg, "results", create=True)
    attrs = cfg["data"]["smart_attributes"]
    sel = cfg["model_selection"]
    glob = (interim / "*.parquet").as_posix()

    con = duckdb.connect()
    df = build_profile(con, glob, attrs).df()
    out = results / "model_profile.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    log.info("wrote %s (%d models)", out, len(df))

    null_cols = [f"null_rate_{a}" for a in attrs]
    ok = df[(df[null_cols] < sel["max_null_rate"]).all(axis=1) & (df["failures"] > 0)]
    log.info("%d models with all NULL rates < %.0f%%", len(ok), sel["max_null_rate"] * 100)
    for _, r in ok.head(sel["n_propose"]).iterrows():
        weak = " WEAK" if r["failures"] < sel["weak_min_failures"] else ""
        log.info("PROPOSE %s: drives=%d failures=%d drive_days=%d%s",
                 r["model"], r["drives"], r["failures"], r["drive_days"], weak)
    log.info("top 10 by failures:\n%s", df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
