"""Phase 7: disk-level and row-level evaluation (H1, H2).

Run: uv run python -m src.evaluate
Thresholds are chosen on val only and applied to test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.common import get_path, load_config, setup_logging


def disk_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per serial: score = max p in the window, y = 1 if any label-1 row. Sorted by serial."""
    g = df.groupby("serial_number", sort=True).agg(p=("p", "max"), y=("y", "max"))
    return g.reset_index()


def far_threshold(neg_scores: np.ndarray, far: float) -> float:
    """Smallest-alarm-set threshold: alarm iff score > thr, with at most floor(far * n_neg) negatives alarmed."""
    s = np.sort(neg_scores)[::-1]
    k = int(np.floor(far * len(s)))
    return float(s[k]) if k < len(s) else float("-inf")


def threshold_metrics(y: np.ndarray, s: np.ndarray, thr: float) -> dict:
    alarm = s > thr
    tp = int((alarm & (y == 1)).sum())
    fp = int((alarm & (y == 0)).sum())
    fn = int((~alarm & (y == 1)).sum())
    tn = int((~alarm & (y == 0)).sum())
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0   # no alarms -> 0 by convention
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"recall": recall, "precision": precision, "f1": f1, "far": fp / (fp + tn) if fp + tn else 0.0}


def paired_bootstrap_diff(y, s_a, s_b, reps, seed, level):
    """Bootstrap disks; return (point diff, boot mean, lo, hi) of AP(s_a) - AP(s_b)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(reps)
    for i in range(reps):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        diffs[i] = average_precision_score(yy, s_a[idx]) - average_precision_score(yy, s_b[idx])
    a = (1 - level) / 2
    lo, hi = np.quantile(diffs, [a, 1 - a])
    point = average_precision_score(y, s_a) - average_precision_score(y, s_b)
    return point, float(diffs.mean()), float(lo), float(hi)


def main() -> None:
    cfg = load_config()
    log = setup_logging("evaluate", cfg)
    pred_dir = get_path(cfg, "predictions")
    res = get_path(cfg, "results", create=True)
    ev = cfg["evaluation"]
    rows, test_disk = [], {}
    ref_serials = {}
    for name in cfg["train"]["model_names"]:
        for imb in cfg["imbalance"]["strategies"]:
            for seed in cfg["seeds"]:
                d, rl = {}, {}
                for sp in ("val", "test"):
                    df = pd.read_parquet(pred_dir / f"{name}_{imb}_{seed}_{sp}.parquet", columns=["serial_number", "y", "p"])
                    rl[sp] = average_precision_score(df["y"], df["p"])
                    d[sp] = disk_table(df)
                    if sp not in ref_serials:
                        ref_serials[sp] = d[sp]["serial_number"].to_numpy()
                    assert (d[sp]["serial_number"].to_numpy() == ref_serials[sp]).all(), "disk order differs between runs"
                v, t = d["val"], d["test"]
                thr = far_threshold(v.loc[v["y"] == 0, "p"].to_numpy(), ev["false_alarm_rate"])
                far_t = threshold_metrics(t["y"].to_numpy(), t["p"].to_numpy(), thr)
                fix_t = threshold_metrics(t["y"].to_numpy(), t["p"].to_numpy(), ev["fixed_threshold"])
                far_v = threshold_metrics(v["y"].to_numpy(), v["p"].to_numpy(), thr)
                r = {"model": name, "imbalance": imb, "seed": seed,
                     "row_auc_pr_val": rl["val"], "row_auc_pr_test": rl["test"],
                     "disk_auc_pr_val": average_precision_score(v["y"], v["p"]),
                     "disk_auc_pr_test": average_precision_score(t["y"], t["p"]),
                     "thr_far_val": thr, "val_far_realized": far_v["far"], "val_recall_far": far_v["recall"]}
                for k, m in far_t.items():
                    r[f"test_{k}_at_far"] = m
                for k, m in fix_t.items():
                    r[f"test_{k}_at_0.5"] = m
                rows.append(r)
                test_disk[(name, imb, seed)] = t["p"].to_numpy()
                log.info("%s_%s_%d disk AUC-PR val=%.3f test=%.3f | test recall@1%%FAR=%.3f (realized FAR %.4f)",
                         name, imb, seed, r["disk_auc_pr_val"], r["disk_auc_pr_test"],
                         r["test_recall_at_far"], r["test_far_at_far"])
    runs = pd.DataFrame(rows)
    runs.to_csv(res / ev["outputs"]["runs"], index=False, float_format="%.6g")
    metric_cols = [c for c in runs.columns if c not in ("model", "imbalance", "seed")]
    g = runs.groupby(["model", "imbalance"])[metric_cols]
    summ = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_std")).reset_index()
    summ.to_csv(res / ev["outputs"]["summary"], index=False, float_format="%.6g")
    log.info("wrote runs (%d) and summary (%d rows)", len(runs), len(summ))

    # H1: paired bootstrap on test disks, seed-averaged disk scores
    y_test = None
    t_ref = pd.read_parquet(pred_dir / "lr_none_0_test.parquet", columns=["serial_number", "y", "p"])
    y_test = disk_table(t_ref)["y"].to_numpy()
    out = []
    for imb in cfg["imbalance"]["strategies"]:
        avg = {m: np.mean([test_disk[(m, imb, s)] for s in cfg["seeds"]], axis=0) for m in ("lr", "rf")}
        point, bm, lo, hi = paired_bootstrap_diff(y_test, avg["rf"], avg["lr"], ev["bootstrap_reps"],
                                                  ev["bootstrap_seed"], ev["ci_level"])
        out.append({"imbalance": imb, "auc_pr_lr": average_precision_score(y_test, avg["lr"]),
                    "auc_pr_rf": average_precision_score(y_test, avg["rf"]), "diff_point": point,
                    "diff_boot_mean": bm, "ci_lo": lo, "ci_hi": hi, "n_test_disks": len(y_test),
                    "n_test_pos_disks": int(y_test.sum()), "reps": ev["bootstrap_reps"]})
        log.info("H1 %s: AP LR=%.3f RF=%.3f diff=%.3f CI [%.3f, %.3f]", imb, out[-1]["auc_pr_lr"],
                 out[-1]["auc_pr_rf"], point, lo, hi)
    pd.DataFrame(out).to_csv(res / ev["outputs"]["h1"], index=False, float_format="%.6g")
    log.info("wrote %s", res / ev["outputs"]["h1"])


if __name__ == "__main__":
    main()
