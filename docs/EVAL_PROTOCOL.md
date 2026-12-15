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

**Retrieval by novelty** (from M4). Day-pool Recall@100 is also split by whether the clicked article appeared in training (*seen*) or not (*new*), in two ways: ranked against the whole pool, and ranked only among the pool's articles of the same group. The second separates how well a model orders each group from any offset it puts between the groups. On MIND-large val only 7.3% of clicks are on new articles, so the overall number mostly measures seen articles; the live app serves only new ones.

**Two-tower training** uses only val. Early stopping reads val day-pool Recall@100 after each epoch; the full evaluation runs once, on the best epoch. Settings S histories (the History field) are used for training and val.

**Ranker** (from M5). Trained on the train split's impressions; early stopping reads val nDCG@10 over every val candidate. Ranking metrics use all candidates of each val impression, with seen/new slices. Calibration is fitted on val logits; ECE (15 bins) is reported uncalibrated, calibrated in-sample, and 2-fold cross-fitted over users. The DoD compares the setting-S ranker's val nDCG@10 with every baseline.

**ANN.** Recall@500 of HNSW against exact inner-product search over the same vectors (not against clicks), with 2,000 val users as queries. efSearch is the smallest value with recall ≥ 0.95 on all articles. Latency is per query on one thread, 500 queries.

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

## Re-ranker, whole pipeline and cold start (M6)
- **Re-ranker sweep:** the calibrated ranker's top 50 per impression are re-ranked (duplicate removal, MMR, category cap) for λ ∈ {1.0, 0.9, 0.8, 0.7, 0.6, 0.5}; the rest follow in ranker order. Reported: nDCG@10, ILD@10 and categories in the top 10, plus duplicate removal alone and the cap alone. **Chosen λ:** the highest ILD@10 whose nDCG@10 is within 1% (relative) of λ = 1. Chosen on val, per ranker, before the freeze.
- **Whole pipeline:** exact top-500 retrieval from the day pool per (user, day) → features at the impression's time for those 500 → calibrated ranker → re-ranker on the top 50 with the chosen λ. Recall@10 and Hit@10 count the impression's clicks, so a click retrieval missed counts as missed. Reported for the top 10 in retrieval order, in ranker order, after duplicate removal alone, after the cap alone, after both at λ = 1, and fully re-ranked.
- **Cold start:** users with no impression before the evaluated split. Their History field is cut to its newest 0 / 1 / 3 / 5 / 10 clicks / all, and every feature is recomputed from the cut history. Models: popularity-S, content-cosine and the setting-S ranker. Simulated onboarding (empty history only): the 2 most clicked training articles from each of the user's 3 most read categories.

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
- **Replay hooks (M6):** featurizing other candidates (`feature_cands`) and virtual users with a cut history (`variants`) reproduce the normal feature tables exactly when given the impression's own candidates and the user's full history (tested on mini-MIND).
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
uv run winnow train two-tower -d mind-large --tag main
```
```powershell
uv run winnow train two-tower -d mind-small --tag tau003 --set tau=0.03
```
```powershell
uv run winnow eval novelty -d mind-large --tags main,no_logq
```
```powershell
uv run winnow ann bench -d mind-large --tag main
```
```powershell
uv run winnow ann build -d mind-large --tag main
```
```powershell
uv run winnow train ranker -d mind-large --tag main
```
```powershell
uv run winnow train ranker -d mind-large --tag O --set setting=O
```
```powershell
uv run winnow eval rankers -d mind-large --split val
```
```powershell
uv run winnow eval rerank -d mind-large --tags O,main
```
```powershell
uv run winnow eval e2e -d mind-large --tag O
```
```powershell
uv run winnow eval cold-start -d mind-large --split val
```
```powershell
uv run winnow export --version v1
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
| `results/metrics/two_tower_<dataset>_<tag>.json` | config, per-epoch loss and val recall, final val ranking and retrieval metrics |
| `models/two_tower/<dataset>/<tag>/` | `model.pt`, `item_vectors.npy` (row = `news_idx` + 1, row 0 unused), `hnsw.faiss` after `ann build` (never committed) |
| `results/metrics/novelty_<dataset>.json` | Recall@100 by new vs seen articles for two-tower runs and content-cosine |
| `results/metrics/ann_<dataset>.json`, `results/figures/ann_<dataset>.png` | HNSW sweep, latency, build time and memory per pool size; chosen efSearch |
| `results/metrics/ranker_<dataset>_<tag>.json` | config, per-epoch loss and val nDCG@10, final val ranking metrics, calibration and ECE |
| `results/figures/calibration_<dataset>_val_ranker-<tag>.png` | reliability diagram of the calibrated ranker |
| `models/ranker/<dataset>/<tag>/model.pt` | weights, configs, calibrator, dense column names (never committed) |
| `data/processed/<dataset>/ranker_cache/` | float16 dense-feature matrices aligned to candidates (row-level, never committed) |
| `results/metrics/winnow_<dataset>_<split>.json` | ranker S and O over seeds: per-seed metrics, mean ± std, bootstrap CIs, paired differences |
| `results/metrics/rerank_<dataset>_<split>_<tag>.json`, `results/figures/rerank_*.png` | λ sweep, component costs, chosen λ, Pareto figure |
| `results/metrics/e2e_<dataset>_<split>_<tag>.json` | retrieval Recall@500, Recall@10 and Hit@10 after each stage |
| `results/metrics/cold_start_<dataset>_<split>.json`, `results/figures/cold_start_*.png` | nDCG@10 per history length and with simulated onboarding |
| `models/v1/` | serving bundle: ONNX graphs, calibration, feature spec, classifiers, encoder, metrics, model card (never committed) |
| `docs/RESULTS.md` | generated summary |
