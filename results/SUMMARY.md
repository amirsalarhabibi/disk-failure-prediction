# Results summary: 30-day disk failure prediction (Backblaze SMART)

Logistic Regression (LR) vs Random Forest (RF), three class-imbalance strategies, fixed vs cost-based thresholds.
All numbers below come from `results/*.csv` and are shown in `notebooks/report.ipynb`.
The primary unit is the **disk**: a disk's score is its maximum predicted probability in the evaluation window, and a disk is positive if it has any label-1 row there.

## 1. Data used

- **Disk models:** ST12000NM0008 and ST8000NM0055. They have the most failures among models with under 5% NULLs on all five SMART attributes (`results/model_profile.csv`).
- **Range:** 2025-01-01 to 2026-06-30 (546 days). Rows in the last 30 days are censored, so labeled data ends 2026-05-31.
- **Rows:** 17,437,123 raw rows for the two models, 16,495,782 after labeling and censoring. 1,199 disks failed; 1,197 keep at least one positive row.
- **Label:** failure within 30 days, i.e. rows with date in [F−29, F]. There are 28,896 positive rows in total (at most 30 per disk).
- **Features (21):** raw SMART 5, 187, 188, 197, 198; their 7-day change and 7-day max; a missing indicator per attribute; disk age in days.
- **Split:** disk-disjoint (hash of serial, 70/15/15) and time-aware, with 30-day gaps between windows.

| Split | Window | Rows | Disks | Positive rows | Failed disks |
|---|---|---|---|---|---|
| train | 2025-01-01 to 2025-09-11 | 5,662,231 | 22,557 | 11,179 | 441 |
| val | 2025-10-12 to 2026-01-20 | 505,649 | 5,052 | 726 | 40 |
| test | 2026-02-20 to 2026-05-31 | 483,873 | 4,842 | 1,117 | 58 |

"Failed disks" counts disks with any label-1 row inside their own window. By drive model, ST12000NM0008 has 271 / 27 / 32 failed disks (train / val / test) and ST8000NM0055 has 170 / 13 / 26.

Each model setting was run with 5 seeds (30 runs). All metrics are mean ± SD over seeds. For LR with no handling or class weights, the 5 seeds give the identical model, so their SD is 0 and the effective sample is one.

## 2. H1: does RF beat LR? **Not supported**

Disk-level AUC-PR on test. The last column is the paired bootstrap (1,000 resamples of test disks, seed-averaged disk scores) of AUC-PR(RF) − AUC-PR(LR), 95% CI.

| Imbalance | AUC-PR LR | AUC-PR RF | RF − LR | 95% CI |
|---|---|---|---|---|
| No handling | 0.543 | 0.493 | −0.050 | [−0.101, +0.002] |
| Class weights | 0.449 | 0.453 | +0.004 | [−0.107, +0.109] |
| Undersampling | 0.490 | 0.469 | −0.021 | [−0.077, +0.044] |

All three CIs include 0, so there is no evidence that RF is better. With no handling, LR leads by 0.050 and the CI only just reaches 0. (The table shows the AUC-PR of seed-averaged scores. The per-run means in `metrics_summary.csv` differ by at most 0.01, for example RF with no handling is 0.494.) At **row level** RF is slightly ahead (test AUC-PR 0.192 vs 0.174 with no handling), so the ranking flips when scores are max-aggregated per disk. Disk level is the primary measure.

## 3. H2: do class weights or undersampling raise recall at a 1% false-alarm rate? **Not supported**

The threshold is chosen on validation (at most 1% of healthy val disks alarmed) and applied to test. Test has 58 failed disks, so one disk is 1.7 points of recall.

| Model | Imbalance | Disk AUC-PR (test) | Recall @ 1% FAR (test) | Realized test FAR |
|---|---|---|---|---|
| LR | No handling | 0.543 ± 0.000 | 0.759 ± 0.000 | 1.1% |
| LR | Class weights | 0.449 ± 0.000 | 0.759 ± 0.000 | 1.3% |
| LR | Undersampling | 0.491 ± 0.004 | 0.759 ± 0.017 | 1.3% |
| RF | No handling | 0.494 ± 0.002 | 0.800 ± 0.009 | 1.3% |
| RF | Class weights | 0.443 ± 0.011 | 0.645 ± 0.020 | 1.3% |
| RF | Undersampling | 0.462 ± 0.009 | 0.693 ± 0.008 | 1.1% |

LR recall is identical across the three strategies. For RF, both strategies lower recall (0.800 → 0.645 and 0.693), about 9 and 6 disks. Neither strategy helps. The realized test false-alarm rate is 1.1% to 1.3%, above the 1% target, because val and test differ (see limitations).

## 4. H3: does a cost-based threshold lower total cost vs fixed 0.5? **Supported, with exceptions**

Disk-level cost = CFN × FN + CFP × FP with CFP = 1 and CFN = r. The threshold minimises cost on validation and is applied to test. In 150 runs (30 model, strategy and seed settings × 5 values of r), the cost-based threshold had lower test cost than 0.5 in the following numbers of runs:

| r (CFN : CFP) | Better than 0.5 | Worse than 0.5 |
|---|---|---|
| 5 | 30 of 30 | 0 |
| 10 | 30 of 30 | 0 |
| 20 | 29 of 30 | 1 |
| 50 | 25 of 30 | 5 |
| 100 | 23 of 30 | 7 |

It beat the "replace nothing" baseline in all 150 runs. Test cost per 1,000 disks, mean over seeds (saving is the mean of per-run percentages):

| Model, imbalance | r | Cost-based | Fixed 0.5 | Theory 1/(1+r) | Replace nothing | Saving vs 0.5 |
|---|---|---|---|---|---|---|
| RF, no handling | 10 | 36.6 | 111.1 | 36.5 | 119.8 | 67.1% |
| RF, no handling | 50 | 112.0 | 552.2 | 124.0 | 598.9 | 79.7% |
| LR, no handling | 10 | 41.3 | 60.3 | 41.5 | 119.8 | 31.5% |
| LR, no handling | 50 | 116.5 | 283.4 | 108.8 | 598.9 | 58.9% |
| LR, class weights | 10 | 52.5 | 242.9 | 988.0 | 119.8 | 78.4% |
| LR, class weights | 50 | 126.8 | 284.2 | 988.0 | 598.9 | 55.4% |
| RF, undersampling | 50 | 130.0 | 113.6 | 977.8 | 598.9 | −14.6% |
| LR, undersampling | 100 | 231.4 | 212.3 | 988.0 | 1,197.8 | −9.0% |
| RF, class weights | 100 | 231.4 | 231.8 | 988.0 | 1,197.8 | 0.2% |

The full 30-row table is `results/cost_summary.csv`; per-run values are in `results/cost_runs.csv`.

- Savings are large where 0.5 is badly placed. RF with no handling rarely scores above 0.5, so 0.5 catches almost nothing (saving 55% to 81% at every r). LR with class weights alarms about 24% of healthy disks at 0.5 (saving 35% to 88%).
- Savings vanish or reverse in three cases: RF undersampling at r = 50 (−14.6%), LR undersampling at r = 100 (−9.0%) and RF class weights at r = 100 (+0.2%). At high r the val-chosen cut depends on the last few of only 40 val failed disks, so it is noisy, and the val-to-test drift adds to that.
- The theoretical threshold 1/(1+r) works only for roughly calibrated models (no handling). For LR with no handling at r = 50 and r = 100 it even beats the val-chosen threshold on test. For class-weighted and undersampled models, scores are inflated and it alarms almost every disk (about 988 per 1,000).
- The best overall setting by cost is RF with no handling and the val-chosen threshold, which has the lowest or near-lowest cost at every r. This differs from H1, where LR was ahead on AUC-PR.

## 5. What drives predictions (explainability and errors)

- **Features:** week-over-week jumps matter most. For the best RF (no handling), permuting `smart_187_delta_7` drops val disk AUC-PR by 0.237 and `smart_188_delta_7` by 0.084. SHAP gives the same top two. For the best LR the top drops are `smart_188_delta_7` (0.078) and `smart_187_delta_7` (0.033). The `_missing` flags contribute nothing.
- **Misses:** at the val-chosen 1% threshold the best RF catches 46 of 58 failed test disks and the best LR 44. Of the misses, 4 are disks whose five SMART values stayed at zero for the whole window ("flat"), which no SMART-based model can detect (cf. Pinheiro et al., 2007). Excluding flat disks, recall is 0.852 (RF) and 0.815 (LR). The other 8 (RF) and 10 (LR) misses are mixed: some show only mild counter activity (for example SMART 5 at 16 to 24), while others have large counts but scores below the threshold.
- **False alarms:** 61 (RF) and 51 (LR) of 4,784 healthy test disks. The worst ones have large reallocated-sector counts, so they may fail shortly after the window. This was not checked.

## 6. Limitations

- **Small number of failures:** val has 40 failed disks and test 58 (ST8000NM0055 has 13 in val). Recall moves in steps of 1.7 to 2.5 points and the H1 CIs are wide. Per-model results are thin.
- **Val-to-test drift:** the positive rate is 0.00144 in val and 0.00231 in test. Thresholds chosen on val therefore transfer imperfectly (realized test FAR 1.1% to 1.3% against a 1% target, and the high-r cost reversals).
- **LR is deterministic** for two of three strategies, so seed SDs of 0 do not mean the results are very stable.
- **RF undersampling:** the fixed `max_samples` = 0.1 leaves each tree about 12,000 rows on the undersampled set. This may be why it is the noisiest RF setting. No hyperparameter search was done (out of scope).
- **Scope:** two drive models and about 18 months. Probabilities from max-over-window scores are not calibrated, and weighted or undersampled models are biased upward.
- **Data quirk:** SMART 188 raw values pack several counters in one field (values are multiples of 2^32), so their magnitude is not directly interpretable.
- **Explainability:** done on one retrained model per family, chosen by val AUC-PR. The SHAP sample is half label-1 rows and half random rows, so it is not representative of the row distribution.
