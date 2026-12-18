# Disk failure prediction from Backblaze SMART data

Predict whether a hard drive fails within the next 30 days from its daily SMART readings, and compare:

- **Models:** Logistic Regression vs Random Forest (scikit-learn)
- **Class-imbalance strategies:** none / class weights / random undersampling (train split only)
- **Decision thresholds:** fixed 0.5 vs a cost-based threshold chosen on validation

Evaluation is at the **disk** level (a disk's score is its maximum predicted probability in the window), on a time-aware,
disk-disjoint split with 30-day gaps, 5 seeds and paired bootstrap confidence intervals.

## Headline results

Data: two Seagate models (ST12000NM0008, ST8000NM0055), 2025-01-01 to 2026-06-30; 40 failed disks in validation, 58 in test.

| Question | Verdict |
|---|---|
| H1: RF beats LR on disk-level AUC-PR | Not supported. Every 95% CI of the difference includes 0; LR is ahead with no handling (−0.050, CI [−0.101, +0.002]). |
| H2: class weights or undersampling raise recall at a 1% false-alarm rate | Not supported. LR is flat at 0.759; RF drops from 0.800 to 0.645 / 0.693. |
| H3: a cost-based threshold lowers cost vs fixed 0.5 | Supported with exceptions: better in 137 of 150 runs, worse in 13 (mostly at high cost ratios). |

Full numbers, confidence intervals and limitations: [`results/SUMMARY.md`](results/SUMMARY.md). Every table and figure is also in
[`notebooks/report.ipynb`](notebooks/report.ipynb), which only loads `results/` and `figures/`.
The main limitation is small counts of failed disks, plus drift between validation and test.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
uv run pytest
```

## Data

The raw data is **not** in this repo (tens of GB). Download the quarterly zips from the
[Backblaze Drive Stats page](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data) (2025 Q1 to 2026 Q2)
and place them in `data/raw/`. Please read and follow Backblaze's terms of use for the dataset.
Raw and interim data are processed with DuckDB; nothing loads raw CSVs into pandas.

## Running the pipeline

Each step reads its inputs from disk and writes its outputs to disk. Run them in order from the repo root:

```powershell
uv run python -m src.ingest           # zips -> data/interim/<quarter>.parquet (resumable)
uv run python -m src.profile_models   # results/model_profile.csv; then set disk_models in config.yaml
uv run python -m src.label            # 30-day labels with censoring
uv run python -m src.features         # 7-day deltas/maxes, age, missing flags
uv run python -m src.split            # train/val/test (disk-disjoint, time-aware)
uv run python -m src.train            # 30 runs -> results/predictions/ (resumable, ~35 min on 12 cores)
uv run python -m src.evaluate         # H1 and H2 metrics, bootstrap
uv run python -m src.cost             # H3 cost-based thresholds
uv run python -m src.explain          # permutation importance, SHAP, LR coefficients (optional)
uv run python -m src.errors           # error analysis (optional)
uv run python -m src.figures          # figures/
uv run python -m src.dashboard        # dashboard/monitor.html (optional)
```

All settings (paths, date range, disk models, windows, hyperparameters, seeds, cost ratios) are in [`config.yaml`](config.yaml).
`data/`, `logs/` and `results/predictions/` are git-ignored; the summary CSVs, figures and notebook are committed.

## Monitoring dashboard

[`dashboard/monitor.html`](dashboard/monitor.html) is a self-contained page (no server, no network) that replays the test window for operators:
pick a model, imbalance strategy and cost ratio, choose the alert threshold (cost-optimal from validation, fixed 0.5, 1/(1+r) or manual),
and see alerts, caught and missed failures, false alarms, cost vs threshold, and each disk's SMART trajectory. Open the file in a browser.
Rebuild it after re-running the pipeline with `uv run python -m src.dashboard`. It is a replay with hindsight, not a live feed.

## Layout

```
config.yaml        all settings            src/        one module per pipeline step
PLAN.md            full spec and progress  tests/      pytest on small synthetic data
results/           tables + SUMMARY.md     figures/    PNG (300 dpi) and SVG
notebooks/         report.ipynb            dashboard/  self-contained monitoring page
CLAUDE.md          working rules for the coding agent
```
