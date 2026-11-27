# FAR-Trans model comparison

This package contains the dataset, all training and evaluation code, the pinned course scorer, and full-precision results in `evidence_v2/summary.json`. The Session 1 files and the previous boosted model are included for comparison.

## Observed scores

The ensemble reached 0.0341 on the 100-user June teaching cohort, up from 0.0319 for v1. It beat v1 in each of the three later months, averaging 0.0351 versus 0.0339. The half-yearly ranker led the seven-window development selection at 0.0729 and remains the preselected default. Its later mean was 0.0344. Both full-catalog methods are available. On the original June CBF top 50, the ensemble scored 0.0284 and the half-yearly model 0.0281, compared with 0.0298 for v1. The evidence folder contains the June full-catalog ranking CSVs for both new finalists.

## Run on Windows

Install 64-bit Python 3.12 with the Windows Python launcher. Extract the entire archive. From the folder containing the launcher, run in PowerShell:

```powershell
.\run_v2_windows.cmd
```

The first run installs the Python packages and prepares the included data. It then fits the historical classifiers, selects a model and scores eleven cohorts. Results appear under `outputs\comparison_v2`. The first run can take several minutes. To keep existing evaluation files, pass `--output outputs\another_run`. The output includes predictions, per-user scores, aggregate metrics and the model-selection decision. Recompute the paired uncertainty estimates and case checks with:

```powershell
.\.venv\Scripts\python.exe session3_plus\summarize_v2.py --output outputs\verified_summary
```

To generate recommendations directly without running the entire evaluation suite, use the prediction launcher. For the ensemble and June cohort, run:

```powershell
.\predict_windows.cmd --cutoff 2021-06-01 --users 100 --method blend --output outputs\rankings.csv
```

The default predictor refits the configuration recorded in the bundled evidence. It exports ten distinct eligible ISINs per user. Use `--method boosted` for the previous model, `--method blend` for the two-classifier ensemble, or `--method refresh` for the half-yearly ranker. Use `--pool cbf50` for the original fixed-candidate pool. For an assigned cohort, supply a UTF-8 text file with one known customer ID per line using `--users-file PATH`. Training requires an earlier completed training window and prediction requires at least ten eligible assets. The final course protocol determines the required date, user list, candidate pool and submission format.

## Experiment

**Fixed-history training.** Three classifiers train on 2020 data. The previous classifier uses four historical snapshots. The new models use ten completed 30-day windows beginning in February through December 2020, excluding July. Each window has up to 10,000 deterministic warm users. Training uses buyers, all their positives, their previously bought items, and the 45 most popular items by recency-weighted buyer count. It samples 6% of the remaining negatives and weights them by the inverse sampling probability. Each buyer's training weight is further divided by their ideal DCG. User IDs and ISINs do not enter the classifier as categorical inputs.

**Features.** The new classifier retains the previous history and demand variables. It adds regularized item-to-item affinities based on binary and time-decayed purchases (EASE), buy and sell activity over 7, 30 and 90 days, changes in observed closing prices over the same horizons, asset category, and customer-specific repeat-purchase intervals. Input information is restricted to dates before each prediction cutoff.

**Half-yearly training.** A fourth classifier (refresh) fits six quarter-start snapshots preceding each January or July anchor. Its latest training window ends at least two months before its first evaluation cutoff. It keeps 9% of negative pairs and all positives. A quarter receives 0.82 times the sample weight of the following quarter. Extra features include the last asset bought or sold, past buy-to-buy and sell-to-buy transitions between successive trading days, the fraction of purchase gaps near one month and recent item demand.

**Selection.** Five candidates compete on the unweighted mean of seven historical development-window scores: the previous classifier, a 15-leaf model, a 31-leaf model, an equally weighted probability blend of those two new models, and the half-yearly model. Both evaluation scripts write their model choice before scoring their own three later months. The final choice depends only on the seven designated development scores. Each held-out month contains 2,000 warm users. Selection includes dates later than the June 2021 teaching task. June is consequently a retrospective teaching comparison. All eleven windows use public development data.

**Scoring.** The pinned scorer evaluates 30-day future purchases with repeats allowed. Customers with zero eligible purchases contribute zero to the primary macro nDCG@10. For the candidate-pool ablation the identical predictor ranks only the original content-based top 50. Paired bootstrap intervals resample customer IDs across all three holdout windows. They describe customer-sampling uncertainty for these months. Time-period variation and official benchmark performance remain open.

**HW3 scope.** This extension is a classical control and candidate generator for the team's LLM Ranker project. A changed candidate pool requires a new matched LLM experiment before making claims about the LLM on that pool. The student report should retain the actual original LLM comparison and document the student's own verification. Automated examples in the evidence identify the true purchases, hit ranks and nDCG for one hit and one miss when available.

**Reproduction environment.** The experiment runs on a single CPU thread, CPython 3.12.14, Linux x86-64, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl 3.6.0. The launcher and commands target Windows. Ilya independently ran the blend on Windows and reported that the June score matched 0.0341. The full eleven-window suite was evaluated on Linux.
