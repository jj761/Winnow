# Evaluation protocol

How Winnow is evaluated offline: splits, settings, metrics, baselines, statistics, leakage rules and the freeze. Code lives in `ml/src/winnow_ml/eval/`; results are written to `results/` and summarized in [RESULTS.md](RESULTS.md) by `uv run winnow report`.

## Splits
| Split | Source | Used for |
|---|---|---|
| train | MIND train file, all days but the last | fitting |
| val | MIND train file, last day | every choice: hyperparameters, epochs, encoder, λ, thresholds |
| test | MIND dev file (the next day) | reported once per configuration, after the freeze |

Users have one History field per raw file. train and val read the train file's; test reads the dev file's. "Seen" articles are those that appear in a training-period impression or in a train-file history.

## Two settings
- **Setting S (static).** Inputs are the History field and the training period only. No label from the evaluated period is used, not even an earlier one. Comparable in spirit with published MIND numbers.
- **Setting O (online-style).** Additionally uses events of the evaluated period that happened **strictly before** each impression (`time < t`), as a live system would. Reported separately and labelled; never compared with setting S.

## Metrics
**Ranking** (per impression, then averaged over impressions; MIND definitions):
- AUC, with average ranks for tied scores (equal to scikit-learn);
- MRR = `sum(1/rank over clicks) / clicks`;
- nDCG@5 and nDCG@10 with binary gains.

Ties in MRR and nDCG keep the input order (a stable sort). MIND shuffles candidates, so this behaves like a random tie-break and is deterministic. An impression without a click or without a non-click has an undefined AUC and is excluded and counted.

Two implementations exist: a readable per-impression version and a vectorized one used on real data. Tests check that they agree on random impressions with ties, and that both agree with scikit-learn and with the official MIND formulas.

**Slices.** Every ranking result is also reported for **seen vs new** candidates and **by category**. A slice keeps, within each impression, only that kind of candidate, and drops impressions left without both a click and a non-click. Slice lists are shorter than full lists, so compare models within a slice, never slices with each other. The seen/new split matters because only 5.7% of MIND-large val candidates are new, against 70.5% on test.

**Retrieval.** Recall@K, K ∈ {10, 50, 100, 200, 500}, of each impression's clicked articles, ranked against:
- the **day pool**: every article shown that day;
- the **corpus**: every article known by the end of that day (first shown by then, or only in histories).

Ties are broken by a fixed seeded random order of articles. Pool and corpus sizes are reported.

**Diversity.** For the top 10 of each impression:
- ILD@10 = `1 − mean pairwise cosine` of text embeddings;
- the number of distinct categories.

**Calibration.** ECE over 15 equal-width bins, plus a reliability diagram. It is computed only for scores that claim to be P(click), such as a smoothed CTR or the calibrated ranker.

**End to end** (from M6): retrieval of the top 500 from the day pool, then the ranker, then the re-ranker. Reports Hit@10 and Recall@10.

## Baselines
| Baseline | Setting | Definition |
|---|---|---|
| random | S | seeded uniform scores (3 seeds) |
| popularity-S | S | clicks in the training period |
| popularity-O | O | CTR over the 24 h strictly before the impression, with a Beta prior: `(clicks + κ·m) / (shows + κ)`, where `m` is the training-period CTR. κ is chosen on val from {0.1, 0.3, 1, 3, 10, 30, 100, 1000} |
| content-cosine | S | cosine of the candidate's text embedding with the mean of the history embeddings |
| BPR-MF | S | BPR matrix factorization, 64 dims, with an article bias (3 seeds). Positives are training-period clicks plus History clicks. Epochs are chosen by early stopping on val nDCG@10. Articles unseen in training fall back to popularity (0), so they rank below known articles; users with no positives fall back to popularity-S |

Published numbers (the MIND paper's Table 3: NRMS, NAML, LSTUR and others) are quoted in RESULTS.md **for context only**. They are on the official MIND test set, not on Winnow's splits.

## Statistics
- **Seeds:** every learned model is trained with seeds 0, 1 and 2. Results are reported as mean ± sample std over seeds.
- **Intervals:** cluster bootstrap over **users**, because impressions of one user are correlated. 2,000 seeded resamples, 95% percentile intervals. Each resample draws users with replacement and averages over all their impressions. Seeded models use the per-impression metric averaged over seeds.
- **Comparisons:** paired per-impression differences against the strongest setting-S baseline (highest val nDCG@10), with the same resamples for every model. An interval that excludes 0 is a real difference at the 95% level.
- **Breakdowns:** everything is reported overall, by seen/new and by category.

## Leakage rules (tested)
- **Popularity-O** counts only events with `time < t`; events at the same timestamp are excluded too. Two tests guard this:
  - the window counts match a brute-force count;
  - flipping every label at or after a cut-off leaves every earlier score unchanged.
- **Features (M3):** impressions with the same timestamp get their features before any of their events is applied. Property tests on random event logs check that:
  - changing any event at or after time t (labels, or an extra impression) leaves every feature at or before t unchanged, in both settings;
  - in setting S, val features ignore all val and test labels, and test features ignore test labels;
  - train features are the same in settings S and O;
  - the in-memory and Redis backends give bit-identical features.
- **Normalization:** statistics are computed from the train table only (tested by changing a val table and recomputing).
- **Category classifier (M3):** cross-fitted, so no article's category feature comes from a model trained on its label. The test refits each fold's model and checks it never saw its fold.
- **Hyperparameters:** chosen on val only. Values chosen on val are written to `config/` before any test run.

## Freeze protocol
1. Tune on val until done.
2. `git tag offline-freeze-1`.
3. Evaluate every reported configuration on test once.
4. Any later change needs a new tag (`offline-freeze-2`, …), a full re-run of every reported configuration, and a note in DECISIONS.md.

`--split test` refuses to run unless HEAD carries an `offline-freeze-*` tag (`winnow_ml.eval.guard`, unit-tested).

## Commands and outputs
```powershell
uv run winnow eval baselines -d mind-large --split val
```
```powershell
uv run winnow train category-clf -d mind-large
```
```powershell
uv run winnow features build -d mind-large --setting S
```
```powershell
uv run winnow features build -d mind-large --setting O --skip-train
```
```powershell
uv run winnow report
```
The classifier must run before the feature builds (category features use its predictions). S writes the train table; O with `--skip-train` can run at the same time.

| Output | Content |
|---|---|
| `results/metrics/baselines_<dataset>_<split>.json` | aggregates per model and seed, CIs, differences, training info |
| `results/figures/calibration_<dataset>_<split>_<model>.png` | reliability diagrams |
| `data/processed/<dataset>/eval/<split>/<model>.npz` | per-impression metrics for later paired tests (row-level, never committed) |
| `results/metrics/category_clf_<dataset>.json` | classifier C search, holdout and cross-fitted accuracy / macro-F1 |
| `results/metrics/features_<dataset>_<setting>.json` | row counts, timing, peak RAM, normalization statistics, per-feature summaries |
| `data/processed/<dataset>/news_pred_cat.parquet`, `features/` | cross-fitted predictions and feature tables (row-level, never committed) |
| `docs/RESULTS.md` | generated summary |
