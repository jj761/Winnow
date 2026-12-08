# Data (MIND)

Source and license: https://msnews.github.io/ (Microsoft Research License, non-commercial research only). No MIND data or row-level derivatives are ever committed. Checksums of the downloaded zips are in `docs/data_checksums.json`; they contain no data.

## Pipeline
Commands run from the repo root:
```powershell
uv run winnow data download -d mind-small
```
```powershell
uv run winnow data prepare -d mind-small
```
```powershell
uv run winnow data validate -d mind-small
```
```powershell
uv run winnow data eda -d mind-small
```
```powershell
uv run winnow data encoder-bakeoff -d mind-small
```
`encoder-bakeoff` embeds with every pinned encoder that has no cached embeddings yet, then scores them.
Repeat with `-d mind-large`. `-d mini` runs the same pipeline on the synthetic fixture.

| Step | Output |
|---|---|
| download | `data/raw/zips/*.zip`, `data/raw/<name>/{behaviors,news}.tsv` |
| prepare | `data/processed/<ds>/{news,users,impressions,history,pools}.parquet`, `events/part-*.parquet`, `manifest.json` |
| validate | `results/metrics/validate_<ds>.json` |
| eda | `results/tables/eda_<ds>.md`, `results/figures/eda_<ds>_*.png` |
| embed / bake-off | `data/processed/<ds>/text_emb.<encoder>.npy` (+ `.json`), `results/metrics/encoder_bakeoff_<ds>.json` |

## Splits
| Split | Source |
|---|---|
| train | train file, all days except the last |
| val | train file, last calendar day |
| test | MIND `dev` file (our held-out test) |

## Assumptions
- **Timezone:** MIND timestamps carry no timezone. We treat them as UTC (DECISIONS.md).
- **History field:** expected to be built from clicks before the logged weeks, and so constant per user. `validate` checks this.

## Actual numbers (first run 2026-12-08)

### Downloads
Source: the official links on msnews.github.io (a gated Hugging Face mirror; see DECISIONS.md).

| Zip | Bytes | SHA-256 (prefix) |
|---|---|---|
| MINDsmall_train | 52,953,372 | a966e5138ad10337… |
| MINDsmall_dev | 30,946,172 | b315cde1c9b9d450… |
| MINDlarge_train | 530,197,363 | 120dbabba3c889b4… |
| MINDlarge_dev | 103,456,953 | a9ce423cf21b1040… |

The full hashes are in `docs/data_checksums.json`.

### Rows and dates (UTC as given)
| | MIND-small | MIND-large |
|---|---|---|
| articles (news.tsv, both files) | 65,238 | 104,151 |
| users (both files) | 94,057 | 750,434 |
| impressions: train / val / test | 126,695 / 30,270 / 73,152 | 1,801,231 / 431,517 / 376,471 |
| per-candidate events | 8,584,442 | 97,592,931 |
| train dates | 2019-11-09 … 11-13 | 2019-11-09 … 11-13 |
| val date | 2019-11-14 | 2019-11-14 |
| test date (MIND dev) | 2019-11-15 | 2019-11-15 |
| overall CTR | 0.0405 | 0.0406 |
| impressions with ≥ 1 click | 100% | 100% |
| candidates per impression (mean / median / max) | 37.3 / 24 / 299 | 37.4 / 24 / 300 |
| history length, train file (mean; share empty) | 18.5; 2.3% | 18.8; 2.05% |
| **cold-start share, val candidates** | 28.6% | **5.7%** |
| **cold-start share, test candidates** | 78.2% | **70.5%** |
| prepare: peak RAM / wall time | 1.5 GB / 16 s | **6.1 GB** / about 10 min |

The impression counts match the published MIND numbers exactly. Every `winnow data validate` check passes on both datasets.

### History semantics: confirmed
- A user's `history` is identical in every impression of a file: 0 users with more than one variant on both datasets.
- It is also identical across the train and dev files for the 5,943 (small) and 216,778 (large) users who appear in both.
- So it is a fixed snapshot of clicks from before the logged weeks. Clicks inside the logged period never enter it. Setting S uses exactly this; setting O adds in-period clicks as-of.

### Val vs test cold start
- On MIND-large, only **5.7%** of val candidates are unseen in train, against **70.5%** on test. The last train day mostly re-shows articles from earlier days, while the test day is mostly new.
- Consequence: val is optimistic about new items. Every val result is therefore also reported split into **seen vs new candidates**, and model selection must not rely on overall val alone for anything cold-start related (DECISIONS.md).

### EDA
See `results/tables/eda_mind-{small,large}.md` and `results/figures/eda_mind-*`. On MIND-large, the top 1% of clicked articles receive a large share of all clicks (a long tail). `news`, `lifestyle` and `sports` dominate impressions, and `sports`, `music` and `tv` have the highest CTR.

### Text embeddings and encoder bake-off
Both pinned encoders embedded every article of both datasets (`text_emb.<encoder>.npy`: float16, L2-normalized, row 0 = padding, with a manifest holding the model revision and checksums). Wall-clock time on this laptop (i7-1255U, CPU only):

| Encoder | MIND-small (65,238 articles) | MIND-large (104,151 articles) |
|---|---|---|
| MiniLM-L6-v2 | about 12 min | 75 min (23 articles/s) |
| bge-small-en-v1.5 | about 50 min | 118 min (15 articles/s) |

The bake-off scores the **content-cosine** baseline (candidate embedding vs the mean of the user's history embeddings) on **val** only. Full results: `results/metrics/encoder_bakeoff_mind-{small,large}.json`.

| Val | MIND-small MiniLM | MIND-small bge-small | MIND-large MiniLM | MIND-large bge-small |
|---|---|---|---|---|
| impressions | 30,270 | 30,270 | 431,517 | 431,517 |
| AUC | **0.6389** | 0.6249 | **0.6351** | 0.6227 |
| MRR | **0.2945** | 0.2879 | **0.2945** | 0.2878 |
| nDCG@5 | **0.3164** | 0.3068 | **0.3166** | 0.3071 |
| nDCG@10 | **0.3756** | 0.3650 | **0.3752** | 0.3655 |
| seen nDCG@10 | **0.3774** (20,263) | 0.3729 | **0.3784** (404,948) | 0.3680 |
| seen AUC | **0.6297** | 0.6190 | **0.6358** | 0.6230 |
| new nDCG@10 | **0.5733** (13,314) | 0.5445 | **0.6248** (34,922) | 0.6168 |
| new AUC | **0.6602** | 0.6236 | **0.6180** | 0.6095 |

**Slices.** A candidate is *seen* if it appears in a train-split impression or in a train-file history, the same definition `winnow data validate` uses; otherwise it is *new*. Each impression is restricted to the candidates of the slice, and impressions left without at least one click and one non-click are dropped, so every metric is defined (the slice size is in brackets). New-slice lists are much shorter than full lists, so compare encoders within a slice, not slices with each other.

**Result.** MiniLM wins on both datasets, on every metric and on both slices, and embeds about 1.6x faster. It stays the default in `config/text_encoder.yaml`. Confidence intervals are not computed here; the bootstrap arrives with the evaluation harness.
