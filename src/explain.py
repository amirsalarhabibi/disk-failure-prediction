"""Phase 9a: permutation importance (val, disk-level AUC-PR), SHAP on best RF, LR coefficients.

Run: uv run python -m src.explain
Best config per model family is chosen on VAL disk-level AUC-PR (never test); the model is
retrained (deterministic given the seed) because Phase 6 saved predictions only.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.common import get_path, load_config, setup_logging
from src.train import load_split, make_model, undersample


def best_runs(cfg: dict) -> dict[str, tuple[str, int]]:
    """model -> (imbalance, seed) with the best mean-over-seeds (then best-seed) val disk AUC-PR."""
    runs = pd.read_csv(get_path(cfg, "results") / cfg["evaluation"]["outputs"]["runs"])
    out = {}
    for name, g in runs.groupby("model"):
        imb = g.groupby("imbalance")["disk_auc_pr_val"].mean().idxmax()
        gi = g[g["imbalance"] == imb]
        out[name] = (imb, int(gi.loc[gi["disk_auc_pr_val"].idxmax(), "seed"]))
    return out


def disk_ap(p: np.ndarray, y: np.ndarray, starts: np.ndarray) -> float:
    """Rows sorted by serial: disk score = max p, disk label = max y."""
    return average_precision_score(np.maximum.reduceat(y, starts), np.maximum.reduceat(p, starts))


def perm_importance(model, X, y, serial, feats, repeats, seed):
    X = np.array(X, copy=True)   # pandas-backed arrays can be read-only
    starts = np.flatnonzero(np.r_[True, serial[1:] != serial[:-1]])
    base = disk_ap(model.predict_proba(X)[:, 1], y, starts)
    rng = np.random.default_rng(seed)
    rows = []
    for j, f in enumerate(feats):
        orig = X[:, j].copy()
        drops = []
        for _ in range(repeats):
            X[:, j] = rng.permutation(orig)
            drops.append(base - disk_ap(model.predict_proba(X)[:, 1], y, starts))
        X[:, j] = orig
        rows.append({"feature": f, "importance": float(np.mean(drops)), "std": float(np.std(drops))})
    return base, rows


def main() -> None:
    cfg = load_config()
    log = setup_logging("explain", cfg)
    ex = cfg["explain"]
    processed, res = get_path(cfg, "processed"), get_path(cfg, "results", create=True)
    fig_dir = get_path(cfg, "figures", create=True)
    meta = cfg["train"]["meta_columns"]
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{(processed / 'train.parquet').as_posix()}')").fetchall()]
    feats = [c for c in cols if c not in meta]
    mtr, Xtr = load_split(con, processed / "train.parquet", feats, meta)
    mva, Xva = load_split(con, processed / "val.parquet", feats, meta)
    ytr, yva = mtr["y"].to_numpy(), mva["y"].to_numpy()
    serial_va = mva["serial_number"].to_numpy()
    best = best_runs(cfg)
    log.info("best (val disk AUC-PR) per model: %s", best)

    out, models = [], {}
    for name, (imb, seed) in best.items():
        if imb == "undersample":
            idx = undersample(ytr, cfg["imbalance"]["undersample_neg_per_pos"], seed)
            X, y = Xtr[idx], ytr[idx]
        else:
            X, y = Xtr, ytr
        m = make_model(name, imb, seed, cfg, feats)
        m.fit(X, y)
        models[name] = m
        base, rows = perm_importance(m, Xva, yva, serial_va, feats, ex["perm_repeats"], ex["seed"])
        log.info("%s_%s_%d val disk AUC-PR=%.4f; top permutation drops: %s", name, imb, seed, base,
                 sorted([(r["feature"], round(r["importance"], 4)) for r in rows], key=lambda t: -t[1])[:5])
        for r in rows:
            out.append({"model": name, "config": f"{imb}_{seed}", "method": "permutation_disk_auc_pr", **r})

    # LR coefficients (standardized space)
    lr = models["lr"]
    order = [f for f in feats if not any(f.endswith(s) for s in cfg["models"]["lr"]["log_exclude_suffix"])]
    order += [f for f in feats if f not in order]            # ColumnTransformer puts log cols first
    for f, c in zip(order, lr.named_steps["clf"].coef_[0]):
        out.append({"model": "lr", "config": "x".join(map(str, best["lr"])), "method": "coefficient_standardized",
                    "feature": f, "importance": float(c), "std": np.nan})

    # SHAP on best RF: stratified sample from val rows
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    rng = np.random.default_rng(ex["seed"])
    n_pos = int(ex["shap_sample_rows"] * ex["shap_pos_fraction"])
    pos, neg = np.flatnonzero(yva == 1), np.flatnonzero(yva == 0)
    sel = np.concatenate([rng.choice(pos, min(n_pos, len(pos)), replace=False),
                          rng.choice(neg, ex["shap_sample_rows"] - min(n_pos, len(pos)), replace=False)])
    log.info("SHAP sample: %d rows (%d label-1)", len(sel), int(yva[sel].sum()))
    sv = shap.TreeExplainer(models["rf"]).shap_values(Xva[sel], check_additivity=False)
    sv = sv[1] if isinstance(sv, list) else (sv[..., 1] if sv.ndim == 3 else sv)
    mean_abs = np.abs(sv).mean(axis=0)
    for f, v in zip(feats, mean_abs):
        out.append({"model": "rf", "config": "x".join(map(str, best["rf"])), "method": "shap_mean_abs",
                    "feature": f, "importance": float(v), "std": np.nan})
    plt.figure()
    shap.summary_plot(sv, Xva[sel], feature_names=feats, show=False)
    plt.tight_layout()
    plt.savefig(fig_dir / ex["outputs"]["shap_figure"], dpi=300)
    plt.close()

    pd.DataFrame(out).to_csv(res / ex["outputs"]["importance"], index=False, float_format="%.6g")
    log.info("wrote %s and %s", ex["outputs"]["importance"], ex["outputs"]["shap_figure"])


if __name__ == "__main__":
    main()
