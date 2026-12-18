# Implementation Plan: Disk Failure Prediction (Backblaze SMART)

Time-aware, cost-sensitive evaluation of Logistic Regression vs Random Forest for predicting
disk failure within 30 days, on the public Backblaze Drive Stats dataset.

Work one phase at a time. Tick a box only when its acceptance check passes.
Phases marked **CHECKPOINT** end with a stop: report findings and wait for the user.

---

## Scope

**In scope**
- 1–2 disk models, about 18 months of Backblaze daily data
- Features: raw SMART 5, 187, 188, 197, 198, their 7-day change and 7-day max, plus disk age from SMART 9
- Models: Logistic Regression (baseline) and Random Forest, both from scikit-learn
- Imbalance strategies: none / class weights / random undersampling of healthy rows (train set only)
- Time-aware, disk-disjoint split with 30-day gaps (train → validation → test)
- Evaluation at disk level (primary) and row level (secondary), 5 seeds, paired bootstrap CIs
- Cost-based threshold selection on validation, evaluated on test
- Light explainability (permutation importance, SHAP on a sample) and short error analysis

**Out of scope**
- Dashboards or monitoring UIs (except the Phase 11 replay dashboard added later)
- Deep learning, gradient boosting, or any model beyond LR and RF
- Hyperparameter search beyond the fixed settings below
- Writing the final Persian report (this plan ends with results tables, figures and an English results summary)

---

## Research questions (from the approved proposal)

| # | Question | Primary measure |
|---|---|---|
| H1 | Does RF beat LR at 30-day failure prediction? | Disk-level AUC-PR, paired bootstrap 95% CI of the difference |
| H2 | Do class weights or undersampling improve recall vs no handling? | Disk-level recall at a fixed 1% false-alarm rate (threshold chosen on validation) |
| H3 | Does a cost-based threshold lower total cost vs the fixed 0.5 threshold? | Test-set total cost for CFN:CFP ratios 5, 10, 20, 50, 100 to 1 |

---

## Stack and conventions

- Windows, Python 3.12, `uv` for the environment
- `duckdb` for all heavy CSV/Parquet work, `polars` for in-memory frames, `scikit-learn`, `numpy`,
  `pyarrow`, `matplotlib`, `pyyaml`, `shap` (optional phase only), `pytest`
- Never load raw CSVs into pandas, and never print large files. Query them with DuckDB.
- All paths, dates, model names and hyperparameters live in `config.yaml`. No magic numbers in code.
- Every script runs on its own: `uv run python -m src.<step>`. Each reads its inputs from disk and writes its outputs to disk.
- Floats stored as float32. Fixed seeds everywhere.

```
repo/
  CLAUDE.md
  PLAN.md
  config.yaml
  pyproject.toml
  data/            # gitignored
    raw/           # quarter zips placed here by the user
    interim/       # per-quarter parquet
    processed/     # labeled, featured, split parquet
  src/
    ingest.py  profile_models.py  label.py  features.py  split.py
    train.py   evaluate.py  cost.py  explain.py  errors.py  figures.py
    common.py  # config loading, logging, paths
  tests/           # pytest on small synthetic data
  results/         # csv tables, predictions parquet
  figures/
  notebooks/report.ipynb   # loads results/ only, no training
```

---

## Phase 0: Project setup
- [x] Create the repo structure above, `pyproject.toml` with the dependencies, `.gitignore` (data/, results/predictions/), `git init`
- [x] `config.yaml` with sections: paths, data range, disk models (empty for now), label horizon (30), feature window (7), split windows + gap (30), group shares (70/15/15), models, imbalance settings, seeds `[0,1,2,3,4]`, cost ratios, bootstrap reps (1000)
- [x] `src/common.py`: load config, set up logging to console + `logs/<step>.log`

**Accept:** `uv sync` succeeds; `uv run python -c "import src.common"` works; `uv run pytest` runs (0 tests is fine).

## Phase 1: Ingest raw data → Parquet
The user downloads the quarterly zips from the Backblaze Drive Stats page and places them in `data/raw/`.
- [x] `src/ingest.py`: for each zip, one at a time: extract to a temp folder, read all daily CSVs with DuckDB (`union_by_name=true`, since columns change between quarters), keep only
  `date, serial_number, model, capacity_bytes, failure, smart_5_raw, smart_9_raw, smart_187_raw, smart_188_raw, smart_197_raw, smart_198_raw`,
  write `data/interim/<quarter>.parquet` (all disk models), then delete the temp CSVs
- [x] Skip quarters whose parquet already exists (resumable). Columns missing in a quarter become NULL.
- [x] Log rows, distinct serials, failures and date range per quarter

**Accept:** one parquet per zip; a DuckDB query over `data/interim/*.parquet` returns the expected date range with no gaps in days; peak temp disk usage is about one quarter.

## Phase 2: Disk model selection — CHECKPOINT
- [x] `src/profile_models.py`: per disk model over the full range: distinct drives, failures, drive-days, and NULL rate of each of the 5 SMART attributes. Write `results/model_profile.csv` sorted by failures.
- [x] Propose 1–2 models: the most failures among models with < 5% NULLs on all five attributes. Flag any model with < ~100 failures in the range as weak.

**Accept:** the table exists, and the proposal is reported to the user. **STOP** until the user confirms the models; then write them into `config.yaml`.

## Phase 3: Labels
- [x] `src/label.py`: filter to the chosen models. Per serial, failure date F = first date with `failure = 1`; drop any rows after F (redeployed serials).
- [x] Label rows with date in [F − 29, F] as 1, all others 0.
- [x] Censoring: drop rows within the last 30 days of the data range. For serials that disappear without a failure, drop their last 30 observed days.
- [x] `tests/test_label.py`: synthetic disks covering failure, disappearance, end-of-data, and a row after failure.

**Accept:** tests pass; logged counts of positive rows and failed disks match the profile from Phase 2 (minus censored ones).

## Phase 4: Features
- [x] `src/features.py` (DuckDB window functions, partitioned by serial and ordered by date):
  - raw value of each of the 5 attributes
  - `delta_7` = value − value at date − 7 days (join on date, not on row offset, so gaps are handled; NULL if no row 7 days back)
  - `max_7` over a 7-day RANGE window
  - `age_days` = smart_9_raw / 24
- [x] Missing values: forward-fill within a serial; remaining NULLs → 0, plus one `<attr>_missing` indicator per attribute
- [x] Output `data/processed/features.parquet` (float32)
- [x] `tests/test_features.py`: a synthetic disk with a missing day checks delta_7 and max_7

**Accept:** tests pass; no NULLs in feature columns; the feature list is logged.

## Phase 5: Split — CHECKPOINT
- [x] `src/split.py`: group = stable hash of serial (e.g. md5 mod 100) → train / val / test by 70/15/15
- [x] Each group keeps only rows inside its own time window from `config.yaml`, with a 30-day gap between consecutive windows. Define the windows relative to the data range (roughly 50% / 20% / 20% of the days plus two gaps).
- [x] Write `data/processed/{train,val,test}.parquet`
- [x] `tests/test_split.py`: no serial in two splits; windows don't overlap; gaps ≥ the label horizon
- [x] Log rows, disks, positive rows and failed disks per split

**Accept:** tests pass. **STOP** and report the per-split counts. If val or test has fewer than ~30 failed disks, say so and propose widening the range or adding the second disk model.

**Decision (checkpoint 5):** keep the specified settings (windows 50/20/20 of the days left after the two gaps, group shares 70/15/15). Result: val 40 and test 58 failed disks, both above the ~30 bar. Why this is better than rebalancing:
- The spec is met, so changing it is optional. Changing window weights or group shares *after* seeing val/test counts is a form of peeking and makes the setup look tuned to get a result.
- Rebalancing would not fix the main risk. The val/test positive-rate gap (0.00144 vs 0.00231) comes from drift over time (older drives failing more), and any window placement has it.
- It keeps the train set large (441 failed disks), which the RF and the undersampling arm of H2 rely on, and keeps the plan, config and approved proposal consistent.
- Cost: modest power (wide bootstrap CIs, thin per-model val for ST8000NM0055 with 13 failed disks). Report this as a limitation in SUMMARY.md and say that val-chosen thresholds may not transfer cleanly to test. Alternatives if power becomes a problem later: window weights 0.4/0.25/0.25, or 60/20/20 shares.

## Phase 6: Training
- [x] `src/train.py`: grid = {LR, RF} × {none, class_weight, undersample} × 5 seeds = 30 runs
  - LR: `log1p` on counter features → StandardScaler → LogisticRegression (lbfgs, max_iter 1000); `class_weight='balanced'` in the class_weight condition
  - RF: n_estimators 300, `max_samples` 0.1 (keeps RAM in check without changing class ratio), min_samples_leaf 50, n_jobs −1; `class_weight='balanced_subsample'` in the class_weight condition
  - undersample: keep all positive train rows, randomly sample healthy rows to a 1:10 positive:negative ratio (seeded). Train set only.
- [x] Save predictions, not models: `results/predictions/<model>_<imb>_<seed>_{val,test}.parquet` with `serial, date, y, p`
- [x] Log fit time and peak memory per run. Skip runs whose outputs already exist (resumable).

**Accept:** 60 prediction files; a sanity check that row-level AUC-PR on val is above the positive rate for every run. If any AUC-PR is near 1.0, stop and investigate leakage before going on.

## Phase 7: Evaluation (H1, H2)
- [x] `src/evaluate.py`:
  - Row level: AUC-PR (average precision)
  - Disk level: a disk's score = max p over its rows in the window; a disk is positive if it has any label-1 row in the window. Compute AUC-PR.
  - Thresholds for threshold-based metrics are chosen on **val**, then applied to **test**: recall, precision and F1 at a 1% disk-level false-alarm rate; the same metrics at fixed 0.5 for reference
  - Mean ± std over seeds → `results/metrics_summary.csv`; per-run → `results/metrics_runs.csv`
  - H1: paired bootstrap over test disks (1000 reps) of disk-level AUC-PR(RF) − AUC-PR(LR), per imbalance condition, using the seed-averaged score per disk → `results/h1_bootstrap.csv` (mean diff, 95% CI)

**Accept:** both CSVs exist; the bootstrap CI is reported for each imbalance condition.

## Phase 8: Cost-based threshold (H3)
- [x] `src/cost.py`, at disk level, with CFP = 1 and CFN = r for r in {5, 10, 20, 50, 100}:
  - TotalCost = CFN × FN + CFP × FP
  - For each (model, imbalance, seed, r): the threshold that minimizes cost on val (searched over the observed scores), applied to test
  - Compare on test with: fixed 0.5; the theoretical 1 / (1 + r) (note that max-over-window scores are not calibrated, and undersampled models are biased upward); and the "replace nothing" baseline (cost = r × failed disks)
  - Report cost per 1,000 disks and % saving vs 0.5 → `results/cost_summary.csv`

**Accept:** the table covers every combination; the cost-optimal threshold beats or ties 0.5 on val by construction; test results are reported honestly even where it doesn't.

## Phase 9: Explainability and error analysis (optional, do if time allows)
- [x] `src/explain.py`: permutation importance on val for the best RF and LR (disk-level AUC-PR as the score); SHAP TreeExplainer on a 2,000-row sample of the best RF; LR coefficients
- [x] `src/errors.py`: the top missed failures (FN) and top false alarms (FP) at the val-chosen threshold, with their SMART trajectories. Count failed disks whose SMART attributes stayed flat (all zero) for their whole window, which relates to the Pinheiro et al. (2007) finding.

**Accept:** `results/importance.csv`, a SHAP summary figure, and `results/error_cases.csv`.

## Phase 10: Figures and results summary
- [x] `src/figures.py`: disk-level PR curves (test) per model × imbalance; AUC-PR bars with error bars; H1 bootstrap CIs; cost vs threshold curves for r = 10 and 50; recall at 1% FAR by condition. Save to `figures/` as PNG (300 dpi) and SVG.
- [x] `notebooks/report.ipynb`: loads `results/` and shows every table and figure. No training code.
- [x] `results/SUMMARY.md` (English): data used (models, range, counts per split), and per hypothesis the numbers, CI and a one-line verdict (supported / not supported / inconclusive), plus limitations

**Accept:** the notebook runs top to bottom from a fresh kernel; SUMMARY.md numbers match the CSVs.

---

## Phase 11: Monitoring dashboard (added after Phase 10, user-approved; supersedes the earlier "no dashboards" scope line)
A self-contained, offline HTML page that replays the test period for operators. No server, no external libraries, no training.
- [x] `src/dashboard.py` + `src/dashboard_template.html`: embeds seed-averaged val/test disk scores for all 6 model x imbalance conditions, per-disk summaries and SMART trajectories (all failed disks + top-risk disks) into `dashboard/monitor.html`
- [x] Page features: model / imbalance / cost-ratio controls; threshold mode (cost-optimal chosen on val, fixed 0.5, theory 1/(1+r), manual); KPIs (alerts, caught failures, false alarms, cost per 1,000 disks vs 0.5 and vs "replace nothing", val-vs-test false-alarm rate); cost-vs-threshold chart; filterable disk table; per-disk SMART trajectory
- [x] `tests/test_dashboard.py` on synthetic data; page numbers cross-checked against `results/cost_runs.csv`-style logic

**Accept:** the page opens from disk with no network, its cost-optimal threshold and costs match `src.cost` logic on the same scores, and it shows a note that it is a replay of the test window with the report's limitations.

## Definition of done
- `uv run pytest` passes
- The pipeline reruns end to end from `data/raw/` with one command per step, in order
- SUMMARY.md answers H1–H3 with numbers and CIs
- All figures exist in `figures/`
