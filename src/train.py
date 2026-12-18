"""Phase 6: train LR / RF x imbalance strategy x seed; save val/test predictions (not models).

Run: uv run python -m src.train
Resumable: a run is skipped when both its prediction files exist.
"""
from __future__ import annotations

import time

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.common import get_path, load_config, setup_logging


def peak_mem_mb() -> float:
    try:
        import psutil
        mi = psutil.Process().memory_info()
        return getattr(mi, "peak_wset", mi.rss) / 2**20
    except Exception:
        return float("nan")


def load_split(con, path, feats, meta):
    cols = ", ".join(meta + feats)
    df = con.execute(f"SELECT {cols} FROM read_parquet('{path.as_posix()}') ORDER BY serial_number, date").fetchdf()
    X = df[feats].to_numpy(dtype=np.float32)
    return df[["serial_number", "date", "y"]].reset_index(drop=True), X


def undersample(y: np.ndarray, neg_per_pos: int, seed: int) -> np.ndarray:
    """Indices: all positives + random negatives at neg_per_pos:1 (sorted). Train set only."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n = min(len(neg), neg_per_pos * len(pos))
    return np.sort(np.concatenate([pos, rng.choice(neg, size=n, replace=False)]))


def signed_log1p(X):
    return np.sign(X) * np.log1p(np.abs(X))


def make_model(name: str, imb: str, seed: int, cfg: dict, feats: list[str]):
    mc = cfg["models"][name]
    cw = {"none": None, "undersample": None, "class_weight": "balanced"}[imb]
    if name == "lr":
        log_idx = [i for i, f in enumerate(feats) if not any(f.endswith(s) for s in mc["log_exclude_suffix"])]
        from sklearn.compose import ColumnTransformer
        tf = ColumnTransformer([("log", FunctionTransformer(signed_log1p), log_idx)],
                               remainder="passthrough", verbose_feature_names_out=False)
        return Pipeline([
            ("log", tf), ("scale", StandardScaler()),
            ("clf", LogisticRegression(solver=mc["solver"], max_iter=mc["max_iter"], class_weight=cw)),
        ])
    if name == "rf":
        return RandomForestClassifier(
            n_estimators=mc["n_estimators"], max_samples=mc["max_samples"],
            min_samples_leaf=mc["min_samples_leaf"], n_jobs=mc["n_jobs"], random_state=seed,
            class_weight="balanced_subsample" if imb == "class_weight" else None)
    raise ValueError(name)


def pred_path(pred_dir, name, imb, seed, split):
    return pred_dir / f"{name}_{imb}_{seed}_{split}.parquet"


def sanity_check(cfg, log) -> bool:
    pred_dir = get_path(cfg, "predictions")
    ok, n = True, 0
    for name in cfg["train"]["model_names"]:
        for imb in cfg["imbalance"]["strategies"]:
            for seed in cfg["seeds"]:
                f = pred_path(pred_dir, name, imb, seed, "val")
                if not f.exists():
                    log.error("missing %s", f)
                    ok = False
                    continue
                d = pd.read_parquet(f, columns=["y", "p"])
                ap, rate = average_precision_score(d["y"], d["p"]), d["y"].mean()
                n += 1
                flag = "ok"
                if ap <= rate:
                    flag, ok = "FAIL (AUC-PR <= positive rate)", False
                elif ap > 0.9:
                    flag, ok = "SUSPICIOUS (near 1.0, check leakage)", False
                log.info("sanity %s_%s_%d val AUC-PR=%.4f pos_rate=%.5f %s", name, imb, seed, ap, rate, flag)
    log.info("sanity: %d val files checked, overall %s", n, "OK" if ok else "PROBLEM")
    return ok


def main() -> None:
    cfg = load_config()
    log = setup_logging("train", cfg)
    processed = get_path(cfg, "processed")
    pred_dir = get_path(cfg, "predictions", create=True)
    meta = cfg["train"]["meta_columns"]
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(
        f"DESCRIBE SELECT * FROM read_parquet('{(processed / 'train.parquet').as_posix()}')").fetchall()]
    feats = [c for c in cols if c not in meta]
    log.info("%d features: %s", len(feats), feats)
    runs = [(m, i, s) for m in cfg["train"]["model_names"] for i in cfg["imbalance"]["strategies"] for s in cfg["seeds"]]
    todo = [r for r in runs if not all(pred_path(pred_dir, *r, sp).exists() for sp in ("val", "test"))]
    log.info("%d runs total, %d to do", len(runs), len(todo))
    if todo:
        _, Xtr = None, None
        mtr, Xtr = load_split(con, processed / "train.parquet", feats, meta)
        ytr = mtr["y"].to_numpy()
        ev = {sp: load_split(con, processed / f"{sp}.parquet", feats, meta) for sp in ("val", "test")}
        log.info("train rows=%d pos=%d; val rows=%d; test rows=%d", len(ytr), ytr.sum(),
                 len(ev["val"][0]), len(ev["test"][0]))
    for name, imb, seed in todo:
        tag = f"{name}_{imb}_{seed}"
        t0 = time.time()
        if imb == "undersample":
            idx = undersample(ytr, cfg["imbalance"]["undersample_neg_per_pos"], seed)
            X, y = Xtr[idx], ytr[idx]
        else:
            X, y = Xtr, ytr
        model = make_model(name, imb, seed, cfg, feats)
        model.fit(X, y)
        fit_s = time.time() - t0
        for sp, (meta_df, Xe) in ev.items():
            out = meta_df.copy()
            out["p"] = model.predict_proba(Xe)[:, 1].astype(np.float32)
            f = pred_path(pred_dir, name, imb, seed, sp)
            tmp = f.with_suffix(".parquet.tmp")
            out.to_parquet(tmp, index=False)
            tmp.replace(f)
        log.info("done %s fit_rows=%d fit_s=%.1f total_s=%.1f peak_mem_mb=%.0f", tag, len(y), fit_s,
                 time.time() - t0, peak_mem_mb())
        del model, X, y
    sanity_check(cfg, log)


if __name__ == "__main__":
    main()
