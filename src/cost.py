"""Phase 8: cost-based threshold (H3), disk level.

Run: uv run python -m src.cost
Threshold minimising cost on val (over observed scores, or "no alarms"), applied to test.
Alarm rule everywhere in this module: score >= threshold (src.evaluate uses > ; negligible for float scores).
saving_pct_* in the summary is the mean over seeds of per-run percentages, not the percentage of mean costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common import get_path, load_config, setup_logging
from src.evaluate import disk_table


def cost_at(y: np.ndarray, s: np.ndarray, thr: float, r: float, cfp: float) -> tuple[float, int, int]:
    alarm = s >= thr
    fn = int((~alarm & (y == 1)).sum())
    fp = int((alarm & (y == 0)).sum())
    return r * fn + cfp * fp, fn, fp


def optimal_threshold(y: np.ndarray, s: np.ndarray, r: float, cfp: float) -> tuple[float, float]:
    """Return (threshold, cost) minimising r*FN + cfp*FP. Candidates: each distinct score, or +inf (no alarms).
    Ties in cost -> highest threshold (fewest alarms)."""
    P = int(y.sum())
    order = np.argsort(-s, kind="stable")
    ss, yy = s[order], y[order]
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    last = np.flatnonzero(np.append(ss[1:] != ss[:-1], True))   # last index of each tie group
    costs = r * (P - tp[last]) + cfp * fp[last]
    best_cost = r * P                                           # no alarms
    best_thr = float("inf")
    i = int(np.argmin(costs))                                   # first min = highest threshold
    if costs[i] < best_cost:
        best_cost, best_thr = float(costs[i]), float(ss[last[i]])
    return best_thr, best_cost


def main() -> None:
    cfg = load_config()
    log = setup_logging("cost", cfg)
    pred_dir = get_path(cfg, "predictions")
    res = get_path(cfg, "results", create=True)
    cc, ev = cfg["cost"], cfg["evaluation"]
    cfp, per = cc["cfp"], cc["per_n_disks"]
    rows = []
    for name in cfg["train"]["model_names"]:
        for imb in cfg["imbalance"]["strategies"]:
            for seed in cfg["seeds"]:
                d = {sp: disk_table(pd.read_parquet(pred_dir / f"{name}_{imb}_{seed}_{sp}.parquet",
                                                    columns=["serial_number", "y", "p"])) for sp in ("val", "test")}
                yv, sv = d["val"]["y"].to_numpy(), d["val"]["p"].to_numpy()
                yt, st = d["test"]["y"].to_numpy(), d["test"]["p"].to_numpy()
                scale = per / len(yt)
                for r in cc["cfn_ratios"]:
                    thr, c_val_opt = optimal_threshold(yv, sv, r, cfp)
                    c_val_05, _, _ = cost_at(yv, sv, ev["fixed_threshold"], r, cfp)
                    assert c_val_opt <= c_val_05 + 1e-9, "val-optimal cost must not exceed fixed 0.5 on val"
                    t_theory = 1.0 / (1.0 + r)
                    c_opt, fn_o, fp_o = cost_at(yt, st, thr, r, cfp)
                    c_05, fn_5, fp_5 = cost_at(yt, st, ev["fixed_threshold"], r, cfp)
                    c_th, fn_t, fp_t = cost_at(yt, st, t_theory, r, cfp)
                    c_none = r * int(yt.sum())
                    rows.append({
                        "model": name, "imbalance": imb, "seed": seed, "r": r,
                        "thr_opt": thr, "thr_theory": t_theory,
                        "val_cost_opt": c_val_opt, "val_cost_0.5": c_val_05,
                        "test_cost_opt": c_opt, "test_cost_0.5": c_05, "test_cost_theory": c_th,
                        "test_cost_nothing": c_none,
                        "test_fn_opt": fn_o, "test_fp_opt": fp_o, "test_fn_0.5": fn_5, "test_fp_0.5": fp_5,
                        "test_fn_theory": fn_t, "test_fp_theory": fp_t,
                        f"opt_per{per}": c_opt * scale, f"0.5_per{per}": c_05 * scale,
                        f"theory_per{per}": c_th * scale, f"nothing_per{per}": c_none * scale,
                        "saving_pct_opt_vs_0.5": 100 * (c_05 - c_opt) / c_05 if c_05 else np.nan,
                        "saving_pct_theory_vs_0.5": 100 * (c_05 - c_th) / c_05 if c_05 else np.nan,
                        "saving_pct_opt_vs_nothing": 100 * (c_none - c_opt) / c_none if c_none else np.nan,
                    })
    runs = pd.DataFrame(rows)
    runs.to_csv(res / cc["outputs"]["runs"], index=False, float_format="%.6g")
    keys = ["model", "imbalance", "r"]
    cols = [c for c in runs.columns if c not in keys + ["seed"]]
    g = runs.groupby(keys)[cols]
    summ = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).reset_index()
    expected = len(cfg["train"]["model_names"]) * len(cfg["imbalance"]["strategies"]) * len(cc["cfn_ratios"])
    assert len(summ) == expected, (len(summ), expected)
    summ.to_csv(res / cc["outputs"]["summary"], index=False, float_format="%.6g")
    log.info("wrote %s (%d runs) and %s (%d rows)", cc["outputs"]["runs"], len(runs), cc["outputs"]["summary"], len(summ))
    show = summ[keys + [f"opt_per{per}_mean", f"0.5_per{per}_mean", f"theory_per{per}_mean",
                        f"nothing_per{per}_mean", "saving_pct_opt_vs_0.5_mean"]].round(2)
    log.info("\n%s", show.to_string(index=False))


if __name__ == "__main__":
    main()
