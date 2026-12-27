# Winnow model card

The served bundle is `models/v1`. `winnow export` writes this card into the bundle from the results files; this copy adds the live section at the end.

## What it is
A two-stage news recommender: a two-tower retrieval model picks a few hundred articles from the day's pool, a ranker (target attention over the reading history, a DCN-v2 cross network and as-of features) orders them, and a re-ranker removes near-duplicates, caps each category at 3 per 10 and mixes topics (MMR).

- Ranker served: `O` (setting O: features updated as events arrive). Retrieval: two-tower `no_logq`.
- Text encoder: `sentence-transformers/all-MiniLM-L6-v2` at revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (384 dimensions), frozen.
- Vectors: 128 dimensions; histories padded to 50 items, newest first.

## Data
Microsoft MIND-large (MSN News, US, October-November 2019), used under its research licence. Train is the training file minus its last day, validation is that last day, and test is the official dev file (later in time). All tuning used validation; test was run once per configuration after the `offline-freeze-1` tag.

## Intended use
Ordering a personal feed of news articles for consenting users of the Winnow demo. Not for any decision about people.

## Results (mind-large test)

Means over 3 seeds; 95% intervals from a cluster bootstrap over users (2,000 resamples). Differences are paired, per impression.

| Ranker | nDCG@10 | AUC | MRR | ECE | Difference in nDCG@10 |
|---|---|---|---|---|---|
| setting S | 0.4538 [0.4527, 0.4548] | 0.7084 [0.7075, 0.7092] | 0.3532 [0.3522, 0.3543] | 0.0034 | vs content-cosine: 0.0598 [0.0590, 0.0607] |
| setting O | 0.4763 [0.4751, 0.4774] | 0.7321 [0.7312, 0.7329] | 0.3723 [0.3712, 0.3733] | 0.0050 | vs popularity-o: 0.0722 [0.0711, 0.0732]; vs content-cosine: 0.0823 [0.0815, 0.0832] |

Whole pipeline (top 500 retrieved from the day pool, ranked, re-ranked with λ = 0.6): retrieval keeps 21.2% of clicks; Recall@10 0.0086 (retrieval order) → 0.0390 (ranker) → 0.0340 (re-ranked); Hit@10 0.0483.

## Cold start
Users first seen in the test split (39,212): nDCG@10 with the history cut to its newest 0 / 1 / 3 / 5 / 10 clicks / all: 0.378 / 0.400 / 0.423 / 0.434 / 0.443 / 0.448. With a simulated onboarding pick of topics: 0.392.
New articles are handled by the text-based item tower (no article IDs are used).

## Limitations
- Trained on US news from 2019; the live audience, outlets and topics differ. There is no live experiment, so how much of the offline gain carries over to live readers is not measured.
- The ranker's target attention adds little (about 0.005 nDCG@10) and its weights stay close to uniform on live articles, so they are not used to explain recommendations; "Why this?" cites the history items closest in text instead.
- No position-bias modelling: MIND shuffles impressions, so there is no position signal to learn from, and live logs are not used for training.
- Categories are predicted by a text classifier (about 75% accurate on MIND categories), so category features and the category cap inherit its mistakes.
- Offline, the category cap and duplicate removal cost some nDCG@10 because MIND impressions reward same-topic clicks; they are kept for the reader, not the metric.
- English only.

## Live serving
- Served by `recsvc` on a laptop CPU: 44 to 74 ms per feed, most of it in the ranker. Under load it handles about 60 feeds a second with 500 candidates (see `docs/SERVING.md`).
- Live features are computed by the same code as the training tables. The skew check replays logged features from Postgres and requires 99.9% of values to match; on the integration stack all of them do.
- New users get a pseudo-history of popular stories in the topics they pick. It is flagged as such in the features and in explanations, and never counted as clicks.
- No live data is used for training, and the live sample is small: a handful of local readers.
