"""Phase 11: build a self-contained HTML monitoring dashboard (test-period replay).

Run: uv run python -m src.dashboard
Reads saved predictions and processed test data only; no training, no network.
The page embeds seed-averaged disk scores (val and test) for every model x imbalance
condition, per-disk summaries and SMART trajectories, and computes thresholds/costs in the browser.
"""
from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd

from src.common import ROOT, get_path, load_config, setup_logging
from src.evaluate import disk_table


def seed_avg_disk_scores(cfg: dict, split: str) -> tuple[pd.Series, np.ndarray, dict[str, np.ndarray]]:
    """Return (serials, y, {"model|imb": seed-averaged disk score}) for a split. Disk order is identical across runs."""
    pred_dir = get_path(cfg, "predictions")
    scores, serials, y = {}, None, None
    for m in cfg["train"]["model_names"]:
        for imb in cfg["imbalance"]["strategies"]:
            ds = [disk_table(pd.read_parquet(pred_dir / f"{m}_{imb}_{s}_{split}.parquet",
                                             columns=["serial_number", "y", "p"])) for s in cfg["seeds"]]
            if serials is None:
                serials, y = ds[0]["serial_number"], ds[0]["y"].to_numpy()
            assert all((d["serial_number"].to_numpy() == serials.to_numpy()).all() for d in ds)
            scores[f"{m}|{imb}"] = np.mean([d["p"].to_numpy() for d in ds], axis=0)
    return serials, y, scores


def traj_payload(df: pd.DataFrame, attrs: list[int]) -> dict:
    """df: serial_number, date, y, smart_<a>_raw rows sorted by serial,date -> compact per-serial trajectories."""
    out = {}
    for serial, g in df.groupby("serial_number", sort=False):
        d0 = g["date"].min()
        out[serial] = {"d0": str(d0.date() if hasattr(d0, "date") else d0),
                       "d": [int((x - d0).days) for x in g["date"]],
                       "y": [int(v) for v in g["y"]],
                       "a": {str(a): [int(v) for v in g[f"smart_{a}_raw"]] for a in attrs}}
    return out


def main() -> None:
    cfg = load_config()
    log = setup_logging("dashboard", cfg)
    dc = cfg["dashboard"]
    dec = dc["score_decimals"]
    attrs = cfg["data"]["smart_attributes"]
    processed = get_path(cfg, "processed")
    test_pq = (processed / "test.parquet").as_posix()

    s_test, y_test, sc_test = seed_avg_disk_scores(cfg, "test")
    s_val, y_val, sc_val = seed_avg_disk_scores(cfg, "val")
    log.info("test disks=%d (failed %d); val disks=%d (failed %d)", len(y_test), y_test.sum(), len(y_val), y_val.sum())

    con = duckdb.connect()
    raw = [f"smart_{a}_raw" for a in attrs]
    flat_expr = " AND ".join(f"max({c}) = 0 AND min({c}) = 0" for c in raw)
    maxes = ", ".join(f"max({c}) AS m{a}" for c, a in zip(raw, attrs))
    win = con.execute(f"""SELECT serial_number, any_value(model) AS drive, count(*) AS n_rows,
        min(date)::VARCHAR AS first_date, max(date)::VARCHAR AS last_date, max(age_days) AS age_days,
        ({flat_expr}) AS flat, {maxes} FROM read_parquet('{test_pq}') GROUP BY serial_number""").df().set_index("serial_number")
    win = win.loc[s_test]
    drives = sorted(win["drive"].unique())

    # trajectories: every failed disk + top-N risk disks per reference condition
    pick = set(s_test[y_test == 1])
    for m, imb in dc["trajectory_reference"]:
        order = np.argsort(-sc_test[f"{m}|{imb}"])[: dc["trajectory_top_n"]]
        pick |= set(s_test.iloc[order])
    keys = pd.DataFrame({"serial_number": sorted(pick)})
    con.register("keys", keys)
    traj_df = con.execute(f"""SELECT t.serial_number, t.date, t.y, {", ".join("t." + c for c in raw)}
        FROM read_parquet('{test_pq}') t JOIN keys USING (serial_number) ORDER BY t.serial_number, t.date""").df()
    traj = traj_payload(traj_df, attrs)

    sp = pd.read_csv(get_path(cfg, "results") / "split_counts.csv")
    sp = sp[sp.model == "ALL"].set_index("split")
    payload = {
        "meta": {
            "title": dc["title"], "models": cfg["train"]["model_names"], "imbalances": cfg["imbalance"]["strategies"],
            "attrs": attrs, "cfp": cfg["cost"]["cfp"], "ratios": cfg["cost"]["cfn_ratios"],
            "fixed_threshold": cfg["evaluation"]["fixed_threshold"], "far": cfg["evaluation"]["false_alarm_rate"],
            "per_n": cfg["cost"]["per_n_disks"], "horizon": cfg["label"]["horizon_days"],
            "test_window": [sp.loc["test", "window_start"], sp.loc["test", "window_end"]],
            "val_window": [sp.loc["val", "window_start"], sp.loc["val", "window_end"]],
        },
        "drives": drives,
        "val": {"y": [int(v) for v in y_val], "scores": {k: [round(float(x), dec) for x in v] for k, v in sc_val.items()}},
        "test": {
            "serial": list(s_test), "y": [int(v) for v in y_test],
            "drive": [drives.index(d) for d in win["drive"]], "n_rows": [int(v) for v in win["n_rows"]],
            "first": list(win["first_date"]), "last": list(win["last_date"]),
            "age": [round(float(v) / 365.25, 2) for v in win["age_days"]], "flat": [int(v) for v in win["flat"]],
            "max": {str(a): [int(v) for v in win[f"m{a}"]] for a in attrs},
            "scores": {k: [round(float(x), dec) for x in v] for k, v in sc_test.items()},
        },
        "traj": traj,
    }
    html = (ROOT / dc["template"]).read_text(encoding="utf-8")
    assert "__DASHBOARD_DATA__" in html and "__DASHBOARD_TITLE__" in html
    blob = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    html = html.replace("__DASHBOARD_TITLE__", dc["title"]).replace("__DASHBOARD_DATA__", blob)
    out_dir = get_path(cfg, "dashboard", create=True)
    out = out_dir / dc["output"]
    out.write_text(html, encoding="utf-8")
    log.info("wrote %s (%.2f MB; %d trajectories)", out, out.stat().st_size / 2**20, len(traj))


if __name__ == "__main__":
    main()
