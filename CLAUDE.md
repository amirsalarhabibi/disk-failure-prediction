# CLAUDE.md

ML course project: predict disk failure within 30 days from Backblaze SMART data.
Compare Logistic Regression vs Random Forest, three class-imbalance strategies,
and cost-based vs fixed decision thresholds. The full spec and progress live in `PLAN.md`.

## How to work
- Follow `PLAN.md` phase by phase. Before starting a phase, read it and state your approach in a few lines.
- Tick a checkbox in `PLAN.md` only after its acceptance check passes. Commit after each phase: `phase N: <summary>`.
- At a **CHECKPOINT**, stop and report. Don't continue until the user replies.
- Don't expand scope. If something outside `PLAN.md` seems necessary, ask first.
- If a result looks too good (AUC-PR near 1.0, or near-perfect recall), assume leakage and investigate before going on.

## Advisor
If an advisor is available, consult it:
- before finalizing the labeling, censoring and split logic (Phases 3 and 5)
- when an error or a suspicious result persists after one fix attempt
- before marking Phases 5, 7 and 8 done

## Environment
- Windows. Use `uv`. Run scripts as `uv run python -m src.<step>`, tests with `uv run pytest`.
- Write shell commands that work in PowerShell, or do file work in Python.
- Data is large (tens of GB raw). Use DuckDB for anything touching raw or interim data. Never load raw CSVs into pandas, and never cat or print data files.
- All settings go in `config.yaml`. No hard-coded paths, dates, disk models or hyperparameters in `src/`.
- Long jobs (ingest, training) log progress to `logs/` and are resumable: skip outputs that already exist.

## Data facts
- Backblaze daily rows: one row per drive per day. `failure = 1` only on the last day of a failed drive.
- SMART columns are named `smart_<id>_raw` / `smart_<id>_normalized`. Use the raw values.
- Columns vary between quarters, so read with `union_by_name=true`.
- Not every disk model reports SMART 187/188. Model selection checks NULL rates.

## Evaluation rules
- Primary unit = disk. A disk's score = max predicted probability in the window.
- Thresholds are chosen on validation only, never on test.
- Imbalance handling applies to the training split only.
