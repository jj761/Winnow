"""Synthetic mini-MIND generator (test fixtures must NOT contain real MIND rows).

Writes files in the exact MIND format (`behaviors.tsv`, `news.tsv`, no header rows) for a
train split and a dev split, with fake users and fake articles. Every row is generated
here; nothing is derived from MIND, so the output may be committed.

What is planted, so models trained on it can (and must) beat random:
  * Each user has 1-3 favourite categories. The click probability of an article depends
    mostly on whether its category is a favourite, plus the article's "quality"
    (a popularity factor).
  * Article text uses category-specific vocabulary, so text-based models can learn which
    category an article is in, and content similarity carries signal.

Realistic properties copied from MIND's *structure* (not its data):
  * Impression candidates are shuffled (no position information).
  * Every impression has at least one click.
  * Some users have an empty history; some dev-day users are brand new.
  * Articles have a short lifetime (born on day d, shown on days d..d+2), so many dev
    candidates were never seen in train (item cold start).
  * Train and dev `impression_id`s both start at 1 (as in MIND).
  * Times use MIND's `M/D/YYYY h:MM:SS AM/PM` format.

History semantics mirror MIND: the `history` field is built from clicks BEFORE the logging
window, so it is the same for a user in every impression of both files (train and dev).
Clicks inside the window never enter the field. (Verified on real MIND; see docs/DATA.md.)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

# category -> (subcategories, vocabulary). Deliberately distinct vocabularies.
CATEGORIES: dict[str, tuple[Sequence[str], Sequence[str]]] = {
    "news": (
        ["newsus", "newsworld", "newspolitics"],
        "election senate government policy vote court minister campaign law protest "
        "official governor congress treaty border".split(),
    ),
    "sports": (
        ["football_nfl", "basketball_nba", "soccer"],
        "game team coach season score playoff injury league championship quarterback "
        "goal match tournament stadium trade".split(),
    ),
    "finance": (
        ["markets", "personalfinance", "companies"],
        "stocks market investors earnings shares bank interest inflation economy "
        "dividend retirement savings profit revenue loan".split(),
    ),
    "lifestyle": (
        ["lifestylebuzz", "relationships", "home"],
        "family wedding friends home decor style tips advice parenting garden "
        "routine habits weekend kitchen closet".split(),
    ),
    "travel": (
        ["traveltrip", "travelnews"],
        "flight airport hotel beach destination passport cruise vacation island "
        "airline tourist resort itinerary luggage trail".split(),
    ),
    "foodanddrink": (
        ["recipes", "restaurants"],
        "recipe chef dinner restaurant dessert baking flavor ingredients pasta "
        "coffee wine menu grill soup bread".split(),
    ),
    "weather": (
        ["weathertopstories", "weatherforecast"],
        "storm forecast rain snow hurricane temperature wind flood weekend "
        "freeze tornado heatwave clouds drought warning".split(),
    ),
    "autos": (
        ["autosnews", "autosreview"],
        "car truck engine electric dealer recall horsepower sedan suv mileage "
        "battery driving tesla hybrid pickup".split(),
    ),
    "health": (
        ["medical", "wellness", "fitness"],
        "doctors study patients vaccine diet sleep workout heart cancer hospital "
        "symptoms therapy nutrition exercise wellness".split(),
    ),
    "video": (
        ["viral", "animals"],
        "video clip viral watch footage camera dog cat rescue funny moment caught "
        "filmed amazing adorable".split(),
    ),
    "music": (
        ["musicnews", "concerts"],
        "album singer concert tour song band grammy rapper lyrics stage festival "
        "guitar chart release vocals".split(),
    ),
    "movies": (
        ["movienews", "boxoffice"],
        "film director trailer actor oscar sequel premiere studio cast boxoffice "
        "screenplay cinema franchise marvel review".split(),
    ),
    "tv": (
        ["tvnews", "tvreviews"],
        "series episode season finale streaming network showrunner sitcom drama "
        "netflix premiere renewed cancelled host reality".split(),
    ),
    "entertainment": (
        ["celebrity", "awards"],
        "celebrity star red-carpet gossip couple fans awards interview scandal "
        "influencer outfit paparazzi royal birthday rumor".split(),
    ),
    "kids": (
        ["kidsnews"],
        "school students teacher classroom toys cartoon puzzle science-fair "
        "playground homework reading camp crafts game museum".split(),
    ),
}

COMMON_WORDS = (
    "new report says after first year week latest today could why how what "
    "people big top best more says shows".split()
)

TRAIN_START = datetime(2019, 11, 9)  # synthetic dates, mirroring MIND's Nov-2019 window
N_TRAIN_DAYS = 6  # days 0..5 = train file; day 6 = dev file
HISTORY_CAP = 50


@dataclass(frozen=True)
class SynthConfig:
    seed: int = 0
    n_users: int = 300
    n_new_dev_users: int = 40
    n_old_articles: int = 250  # born before the log window; appear only in histories
    n_live_articles: int = 600  # born during days 0..6; appear in impressions
    article_lifetime_days: int = 3
    imps_per_user_day: float = 1.2
    min_candidates: int = 5
    max_candidates: int = 25
    base_logit: float = -3.0
    favourite_boost: float = 2.5
    quality_weight: float = 0.6
    category_weights: list[float] = field(
        default_factory=lambda: [
            3.0, 3.0, 1.5, 2.0, 1.0, 1.2, 1.0, 1.0, 1.5, 0.8, 0.8, 1.0, 1.0, 1.5, 0.4
        ]
    )  # fmt: skip


@dataclass
class _Article:
    news_id: str
    category: str
    subcategory: str
    title: str
    abstract: str
    quality: float
    birth_day: int  # negative = before the log window


def _mind_time(t: datetime) -> str:
    hour12 = t.hour % 12 or 12
    ampm = "AM" if t.hour < 12 else "PM"
    return f"{t.month}/{t.day}/{t.year} {hour12}:{t.minute:02d}:{t.second:02d} {ampm}"


def _sentence(
    rng: np.random.Generator, vocab: Sequence[str], sub: str, n_topic: int, n_common: int
) -> list[str]:
    words = list(rng.choice(vocab, size=n_topic, replace=False))
    words += list(rng.choice(COMMON_WORDS, size=n_common, replace=True))
    words.append(sub.replace("_", " "))
    order = rng.permutation(len(words))
    return [words[i] for i in order]


def _make_articles(rng: np.random.Generator, cfg: SynthConfig) -> list[_Article]:
    cats = list(CATEGORIES)
    weights = np.asarray(cfg.category_weights, dtype=float)
    weights /= weights.sum()
    total = cfg.n_old_articles + cfg.n_live_articles
    births = np.concatenate(
        [
            rng.integers(-10, 0, size=cfg.n_old_articles),
            rng.integers(0, N_TRAIN_DAYS + 1, size=cfg.n_live_articles),
        ]
    )
    ids = rng.permutation(np.arange(10_000, 10_000 + total * 7, 7))[:total]
    articles: list[_Article] = []
    for i in range(total):
        cat = cats[int(rng.choice(len(cats), p=weights))]
        subs, vocab = CATEGORIES[cat]
        sub = subs[int(rng.integers(len(subs)))]
        title_words = _sentence(rng, vocab, sub, int(rng.integers(3, 6)), int(rng.integers(1, 3)))
        abstract_words = _sentence(
            rng, vocab, sub, int(rng.integers(5, 9)), int(rng.integers(4, 8))
        )
        articles.append(
            _Article(
                news_id=f"N{int(ids[i])}",
                category=cat,
                subcategory=sub,
                title=" ".join(title_words).capitalize(),
                abstract=" ".join(abstract_words).capitalize() + ".",
                quality=float(rng.lognormal(0.0, 0.6)),
                birth_day=int(births[i]),
            )
        )
    return articles


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def write_mini_mind(out_dir: Path, cfg: SynthConfig | None = None) -> dict[str, object]:
    """Generate the fixture and write it to `out_dir/{train,dev}/{behaviors,news}.tsv`.

    Deterministic for a given config. Returns summary statistics (also in manifest.json).
    """
    cfg = cfg or SynthConfig()
    rng = np.random.default_rng(cfg.seed)
    cats = list(CATEGORIES)
    cat_index = {c: i for i, c in enumerate(cats)}
    cat_w = np.asarray(cfg.category_weights, dtype=float)
    cat_w /= cat_w.sum()

    articles = _make_articles(rng, cfg)
    art_cat = np.array([cat_index[a.category] for a in articles])
    art_logq = np.log(np.array([a.quality for a in articles]))
    old_idx = np.array([i for i, a in enumerate(articles) if a.birth_day < 0])

    # ---- users: favourite categories -> per-category affinity (logit boost)
    n_users_total = cfg.n_users + cfg.n_new_dev_users
    affinity = rng.normal(0.0, 0.3, size=(n_users_total, len(cats)))
    for u in range(n_users_total):
        k = int(rng.integers(1, 4))
        favs = rng.choice(len(cats), size=k, replace=False, p=cat_w)
        affinity[u, favs] += cfg.favourite_boost
    user_ids = [f"U{1000 + 13 * u}" for u in range(n_users_total)]

    def click_prob(u: int, cand: np.ndarray) -> np.ndarray:
        logit = cfg.base_logit + affinity[u, art_cat[cand]] + cfg.quality_weight * art_logq[cand]
        return _sigmoid(logit)

    def sample_history(u: int, n: int) -> list[int]:
        if n == 0:
            return []
        w = np.exp(affinity[u, art_cat[old_idx]] + art_logq[old_idx])
        picks = rng.choice(old_idx, size=min(n, len(old_idx)), replace=False, p=w / w.sum())
        return [int(i) for i in picks]

    # ---- pre-period histories (the train `history` field)
    pre_hist: list[list[int]] = []
    for u in range(n_users_total):
        if u >= cfg.n_users:  # brand-new dev users: empty or very short history
            n = 0 if rng.random() < 0.5 else int(rng.integers(1, 6))
        else:
            n = 0 if rng.random() < 0.1 else int(rng.integers(1, 41))
        pre_hist.append(sample_history(u, n))

    def day_pool(day: int) -> np.ndarray:
        return np.array(
            [
                i
                for i, a in enumerate(articles)
                if 0 <= day - a.birth_day < cfg.article_lifetime_days and a.birth_day >= 0
            ]
        )

    def make_impression(u: int, day: int) -> tuple[datetime, list[tuple[int, int]]]:
        pool = day_pool(day)
        n_cand = int(rng.integers(cfg.min_candidates, min(cfg.max_candidates, len(pool)) + 1))
        w = np.exp(art_logq[pool])
        cand = rng.choice(pool, size=n_cand, replace=False, p=w / w.sum())
        p = click_prob(u, cand)
        labels = (rng.random(n_cand) < p).astype(int)
        if labels.sum() == 0:  # MIND impressions always contain a click
            labels[int(rng.choice(n_cand, p=p / p.sum()))] = 1
        t = TRAIN_START + timedelta(days=day, seconds=int(rng.integers(0, 86_400)))
        pairs = [(int(c), int(lab)) for c, lab in zip(cand, labels, strict=True)]
        order = rng.permutation(len(pairs))  # shuffled, like MIND
        return t, [pairs[i] for i in order]

    # ---- train days 0..N-1
    train_rows: list[tuple[str, datetime, list[int], list[tuple[int, int]]]] = []
    for day in range(N_TRAIN_DAYS):
        for u in range(cfg.n_users):
            for _ in range(int(rng.poisson(cfg.imps_per_user_day))):
                t, pairs = make_impression(u, day)
                train_rows.append((user_ids[u], t, pre_hist[u][-HISTORY_CAP:], pairs))

    # ---- dev day (day N): 70% of existing users + all new users
    dev_rows: list[tuple[str, datetime, list[int], list[tuple[int, int]]]] = []
    for u in range(n_users_total):
        if u < cfg.n_users and rng.random() > 0.7:
            continue
        hist = pre_hist[u][-HISTORY_CAP:]
        for _ in range(max(1, int(rng.poisson(cfg.imps_per_user_day)))):
            t, pairs = make_impression(u, N_TRAIN_DAYS)
            dev_rows.append((user_ids[u], t, hist, pairs))

    summary: dict[str, object] = {}
    files: dict[str, str] = {}
    for split, rows in (("train", train_rows), ("dev", dev_rows)):
        rows.sort(key=lambda r: r[1])
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        referenced: set[int] = set()
        lines: list[str] = []
        for imp_id, (uid, t, hist, pairs) in enumerate(rows, start=1):
            referenced.update(hist)
            referenced.update(c for c, _ in pairs)
            hist_s = " ".join(articles[i].news_id for i in hist)
            imps_s = " ".join(f"{articles[c].news_id}-{lab}" for c, lab in pairs)
            lines.append(f"{imp_id}\t{uid}\t{_mind_time(t)}\t{hist_s}\t{imps_s}")
        (split_dir / "behaviors.tsv").write_text(
            "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
        )

        news_lines = []
        for i in sorted(referenced, key=lambda i: articles[i].news_id):
            a = articles[i]
            url = f"https://example.com/mini-mind/{a.news_id}"
            news_lines.append(
                f"{a.news_id}\t{a.category}\t{a.subcategory}\t{a.title}\t{a.abstract}\t{url}\t[]\t[]"
            )
        (split_dir / "news.tsv").write_text(
            "\n".join(news_lines) + "\n", encoding="utf-8", newline="\n"
        )

        n_cands = sum(len(r[3]) for r in rows)
        n_clicks = sum(lab for r in rows for _, lab in r[3])
        summary[f"{split}_impressions"] = len(rows)
        summary[f"{split}_users"] = len({r[0] for r in rows})
        summary[f"{split}_news"] = len(news_lines)
        summary[f"{split}_candidates"] = n_cands
        summary[f"{split}_ctr"] = round(n_clicks / n_cands, 4)
        for name in ("behaviors.tsv", "news.tsv"):
            files[f"{split}/{name}"] = hashlib.sha256((split_dir / name).read_bytes()).hexdigest()

    train_seen = {c for r in train_rows for c, _ in r[3]} | {h for r in train_rows for h in r[2]}
    dev_cands = [c for r in dev_rows for c, _ in r[3]]
    summary["dev_new_candidate_share"] = round(
        sum(c not in train_seen for c in dev_cands) / len(dev_cands), 4
    )

    manifest = {
        "generator": "winnow_ml.data.synth",
        "config": asdict(cfg),
        "summary": summary,
        "sha256": files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return summary
