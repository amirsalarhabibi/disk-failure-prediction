"""Phase 10a: figures from results/ and the saved predictions (no training).

Run: uv run python -m src.figures
Model = colour (LR blue, RF orange); imbalance strategy = panel (or line style in the cost plot).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.common import get_path, load_config, setup_logging
from src.cost import cost_at
from src.evaluate import disk_table

IMB_LABEL = {"none": "No handling", "class_weight": "Class weights", "undersample": "Undersampling"}
MODEL_LABEL = {"lr": "Logistic Regression", "rf": "Random Forest"}
LINESTYLE = {"none": "-", "class_weight": "--", "undersample": ":"}


def style(cfg):
    c = cfg["figures"]["colors"]
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": c["muted"], "axes.labelcolor": c["ink"], "text.color": c["ink"],
        "xtick.color": c["muted"], "ytick.color": c["muted"], "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": c["grid"], "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "figure.facecolor": "white", "axes.facecolor": "white",
    })
    return c


def save(fig, cfg, stem, log):
    d = get_path(cfg, "figures", create=True)
    for fmt in cfg["figures"]["formats"]:
        fig.savefig(d / f"{stem}.{fmt}", dpi=cfg["figures"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    log.info("saved %s (%s)", stem, ", ".join(cfg["figures"]["formats"]))


def seed_avg_test_scores(cfg):
    """(model, imb) -> (y_disk, mean-over-seeds disk score) on test."""
    pred_dir = get_path(cfg, "predictions")
    out = {}
    for m in cfg["train"]["model_names"]:
        for imb in cfg["imbalance"]["strategies"]:
            ds = [disk_table(pd.read_parquet(pred_dir / f"{m}_{imb}_{s}_test.parquet",
                                             columns=["serial_number", "y", "p"])) for s in cfg["seeds"]]
            out[(m, imb)] = (ds[0]["y"].to_numpy(), np.mean([d["p"].to_numpy() for d in ds], axis=0))
    return out


def fig_pr(cfg, scores, col, log):
    imbs = cfg["imbalance"]["strategies"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
    for ax, imb in zip(axes, imbs):
        for m in cfg["train"]["model_names"]:
            y, s = scores[(m, imb)]
            p, r, _ = precision_recall_curve(y, s)
            ax.step(r, p, where="post", color=col[m], lw=2,
                    label=f"{m.upper()} (AUC-PR {average_precision_score(y, s):.2f})")
        ax.axhline(y.mean(), color=col["muted"], lw=1, ls="--")
        ax.set_title(IMB_LABEL[imb], loc="left", fontsize=11)
        ax.set_xlabel("Recall (failed disks)")
        ax.legend(loc="upper right", fontsize=9)
    axes[0].set_ylabel("Precision")
    axes[0].text(0.01, y.mean() + 0.015, "base rate", color=col["muted"], fontsize=8)
    fig.suptitle("Disk-level precision-recall on test (scores averaged over 5 seeds)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, cfg, cfg["figures"]["names"]["pr"], log)


def grouped_bars(ax, summ, metric, col, ylabel):
    imbs = list(IMB_LABEL)
    x = np.arange(len(imbs))
    w = 0.34
    for k, m in enumerate(("lr", "rf")):
        g = summ[summ["model"] == m].set_index("imbalance").loc[imbs]
        xs = x + (k - 0.5) * (w + 0.04)
        ax.bar(xs, g[f"{metric}_mean"], w, yerr=g[f"{metric}_std"].fillna(0), color=col[m], label=MODEL_LABEL[m],
               error_kw={"ecolor": col["ink"], "elinewidth": 1, "capsize": 3})
        for xi, v in zip(xs, g[f"{metric}_mean"]):
            ax.text(xi, 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color="white", fontweight="bold")
    ax.set_xticks(x, [IMB_LABEL[i] for i in imbs])
    ax.set_ylabel(ylabel)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")


def fig_bars(cfg, summ, col, log, metric, name, ylabel, title, extra=""):
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bars(ax, summ, metric, col, ylabel)
    ax.set_ylim(0, min(1.0, float((summ[f"{metric}_mean"] + summ[f"{metric}_std"].fillna(0)).max()) * 1.2))
    ax.set_title(title, loc="left", fontsize=12)
    fig.text(0.01, -0.02, "Bars: mean over 5 seeds; whiskers: ±1 SD over seeds (0 for LR none/class weights: deterministic)." + extra,
             fontsize=8, color=col["muted"])
    fig.tight_layout()
    save(fig, cfg, name, log)


def fig_h1(cfg, h1, col, log):
    fig, ax = plt.subplots(figsize=(7, 2.6))
    ax.set_ylim(-0.6, 2.6)
    h1 = h1.set_index("imbalance").loc[list(IMB_LABEL)]
    ys = np.arange(len(h1))[::-1]
    for y, (imb, r) in zip(ys, h1.iterrows()):
        ax.plot([r["ci_lo"], r["ci_hi"]], [y, y], color=col["ink"], lw=2)
        ax.plot(r["diff_point"], y, "o", ms=9, color=col["rf"], mec="white", mew=1.5)
        ax.text(r["ci_hi"] + 0.006, y, f"{r['diff_point']:+.3f}  [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]", va="center", fontsize=9)
    ax.axvline(0, color=col["muted"], lw=1)
    ax.set_yticks(ys, [IMB_LABEL[i] for i in h1.index])
    ax.set_xlim(-0.16, 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("AUC-PR(RF) − AUC-PR(LR), test disks   (← LR better | RF better →)")
    ax.set_title("H1: paired bootstrap, 95% CI of the difference (1000 reps)", loc="left", fontsize=12)
    fig.tight_layout()
    save(fig, cfg, cfg["figures"]["names"]["h1"], log)


def fig_cost(cfg, scores, cost_runs, col, log):
    ratios = cfg["figures"]["cost_curve_ratios"]
    grid = np.linspace(0, 1, cfg["figures"]["threshold_grid_points"])
    per, cfp = cfg["cost"]["per_n_disks"], cfg["cost"]["cfp"]
    fig, axes = plt.subplots(1, len(ratios), figsize=(11, 4), sharey=True)
    for ax, r in zip(np.atleast_1d(axes), ratios):
        for (m, imb), (y, s) in scores.items():
            cur = [cost_at(y, s, t, r, cfp)[0] * per / len(y) for t in grid]
            ax.plot(grid, cur, color=col[m], ls=LINESTYLE[imb], lw=1.8)
            thr = cost_runs[(cost_runs.model == m) & (cost_runs.imbalance == imb) & (cost_runs.r == r)]["thr_opt"]
            thr = float(thr.replace(np.inf, np.nan).mean()) if thr.replace(np.inf, np.nan).notna().any() else np.nan
            if np.isfinite(thr):
                ax.plot(thr, cost_at(y, s, thr, r, cfp)[0] * per / len(y), "o", ms=7, color=col[m], mec="white", mew=1.5)
        nothing = r * int(y.sum()) * per / len(y)
        ax.axhline(nothing, color=col["muted"], lw=1, ls="-.")
        ax.axvline(cfg["evaluation"]["fixed_threshold"], color=col["muted"], lw=1)
        ax.set_yscale("log")
        ax.set_xlabel("Decision threshold (alarm if disk score ≥ t)")
        ax.set_title(f"CFN : CFP = {r} : 1", loc="left", fontsize=11)
    np.atleast_1d(axes)[0].set_ylabel(f"Test cost per {per:,} disks (log scale)")
    handles = [Line2D([], [], color=col[m], lw=2, label=m.upper()) for m in ("lr", "rf")]
    handles += [Line2D([], [], color=col["ink"], lw=1.6, ls=LINESTYLE[i], label=IMB_LABEL[i]) for i in IMB_LABEL]
    handles += [Line2D([], [], marker="o", ls="", color=col["ink"], mec="white", label="val-chosen threshold (mean of seeds)"),
                Line2D([], [], color=col["muted"], lw=1, label="fixed 0.5"),
                Line2D([], [], color=col["muted"], lw=1, ls="-.", label="replace nothing")]
    fig.suptitle("Total test cost vs threshold (scores averaged over 5 seeds)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    save(fig, cfg, cfg["figures"]["names"]["cost"], log)


def main() -> None:
    cfg = load_config()
    log = setup_logging("figures", cfg)
    col = style(cfg)
    res = get_path(cfg, "results")
    ev = cfg["evaluation"]["outputs"]
    summ = pd.read_csv(res / ev["summary"])
    h1 = pd.read_csv(res / ev["h1"])
    cost_runs = pd.read_csv(res / cfg["cost"]["outputs"]["runs"])
    scores = seed_avg_test_scores(cfg)
    n = cfg["figures"]["names"]
    fig_pr(cfg, scores, col, log)
    fig_bars(cfg, summ, col, log, "disk_auc_pr_test", n["auc"], "Disk-level AUC-PR (test)",
             "Disk-level AUC-PR on test, by model and imbalance strategy")
    fig_h1(cfg, h1, col, log)
    fig_cost(cfg, scores, cost_runs, col, log)
    far = int(round(cfg["evaluation"]["false_alarm_rate"] * 100))
    fig_bars(cfg, summ, col, log, "test_recall_at_far", n["recall"], "Recall of failed disks (test)",
             f"Recall at a {far}% false-alarm threshold chosen on validation",
             extra=f" Realized test false-alarm rate: {summ['test_far_at_far_mean'].min():.1%}-{summ['test_far_at_far_mean'].max():.1%}.")


if __name__ == "__main__":
    main()
