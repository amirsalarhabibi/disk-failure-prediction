"""Phase 9b: error analysis on test at the val-chosen 1%-FAR threshold.

Run: uv run python -m src.errors
Lists the most-missed failed disks (FN) and the worst false alarms (FP) for the best RF and LR,
with their SMART trajectories, and counts failed disks whose SMART raw values stayed all zero
for their whole window (cf. Pinheiro et al., 2007).
"""
from __future__ import annotations

import duckdb
import pandas as pd

from src.common import get_path, load_config, setup_logging
from src.evaluate import disk_table, far_threshold
from src.explain import best_runs


def main() -> None:
    cfg = load_config()
    log = setup_logging("errors", cfg)
    ex, ev = cfg["explain"], cfg["evaluation"]
    pred_dir, processed = get_path(cfg, "predictions"), get_path(cfg, "processed")
    res = get_path(cfg, "results", create=True)
    attrs = cfg["data"]["smart_attributes"]
    raw = [f"smart_{a}_raw" for a in attrs]
    con = duckdb.connect()
    test_pq = (processed / "test.parquet").as_posix()

    # per-disk window summary on test: flat = all five raw SMART values zero in every row
    flat_expr = " AND ".join(f"max({c}) = 0 AND min({c}) = 0" for c in raw)
    summ_cols = ", ".join(f"max({c}) AS {c}_max, arg_max({c}, date) AS {c}_last" for c in raw)
    con.execute(f"""CREATE TABLE win AS SELECT serial_number, any_value(model) AS drive_model, count(*) AS n_rows,
        min(date) AS first_date, max(date) AS last_date, max(age_days) AS age_days_last,
        ({flat_expr}) AS flat, {summ_cols} FROM read_parquet('{test_pq}') GROUP BY serial_number""")
    win = con.execute("SELECT * FROM win").df().set_index("serial_number")

    cases, summary, traj_serials = [], [], []
    for name, (imb, seed) in best_runs(cfg).items():
        cfgname = f"{imb}_{seed}"
        val = disk_table(pd.read_parquet(pred_dir / f"{name}_{imb}_{seed}_val.parquet", columns=["serial_number", "y", "p"]))
        test = disk_table(pd.read_parquet(pred_dir / f"{name}_{imb}_{seed}_test.parquet", columns=["serial_number", "y", "p"]))
        thr = far_threshold(val.loc[val["y"] == 0, "p"].to_numpy(), ev["false_alarm_rate"])
        test["alarm"] = test["p"] > thr
        test["flat"] = win.loc[test["serial_number"], "flat"].to_numpy()
        fail, heal = test[test["y"] == 1], test[test["y"] == 0]
        fn, fp = fail[~fail["alarm"]], heal[heal["alarm"]]
        nonflat = fail[~fail["flat"]]
        summary.append({
            "model": name, "config": cfgname, "threshold": thr, "failed_disks": len(fail),
            "failed_flat": int(fail["flat"].sum()), "tp": int(fail["alarm"].sum()), "fn": len(fn),
            "fn_flat": int(fn["flat"].sum()), "fn_nonflat": int((~fn["flat"]).sum()),
            "recall": fail["alarm"].mean(), "recall_nonflat_only": nonflat["alarm"].mean(),
            "healthy_disks": len(heal), "fp": len(fp), "fp_rate": len(fp) / len(heal)})
        log.info("%s %s: %s", name, cfgname, summary[-1])
        for kind, d, asc in (("FN", fn, True), ("FP", fp, False)):
            top = d.sort_values("p", ascending=asc).head(ex["top_n_cases"]).reset_index(drop=True)
            for i, r in top.iterrows():
                cases.append({"model": name, "config": cfgname, "kind": kind, "rank": i + 1,
                              "serial_number": r["serial_number"], "score": r["p"], "threshold": thr,
                              **win.loc[r["serial_number"]].to_dict()})
                if i < ex["trajectory_cases"]:
                    traj_serials.append((name, kind, i + 1, r["serial_number"]))

    cdf = pd.DataFrame(cases)
    cdf.to_csv(res / ex["outputs"]["error_cases"], index=False, float_format="%.6g")
    pd.DataFrame(summary).to_csv(res / ex["outputs"]["error_summary"], index=False, float_format="%.6g")

    keys = pd.DataFrame(traj_serials, columns=["model", "kind", "rank", "serial_number"])
    con.register("keys", keys)
    cols = ", ".join(f"t.{c}" for c in ["date", "y", "age_days"] + raw)
    con.execute(f"""CREATE TABLE traj AS SELECT k.model, k.kind, k.rank, t.serial_number, {cols}
        FROM keys k JOIN read_parquet('{test_pq}') t USING (serial_number) ORDER BY k.model, k.kind, k.rank, t.date""")
    n = con.execute(f"COPY traj TO '{(res / ex['outputs']['error_trajectories']).as_posix()}' (HEADER, DELIMITER ',')").fetchone()
    log.info("wrote error_cases (%d), error_summary, error_trajectories (%s rows)", len(cdf), n[0])


if __name__ == "__main__":
    main()
