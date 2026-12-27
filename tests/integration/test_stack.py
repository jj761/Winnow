"""End to end through the running system: a fixture feed is ingested and indexed, a new reader
consents, picks topics and reads a feed, clicks three stories, and the next feed reflects it.

Runs the compose stack in ``docker-compose.test.yml`` (project ``winnow-it``, throwaway storage)
and talks to it only over HTTP, plus Redis to read the featurizer's output. It needs Docker and
the exported model bundle in ``models/``, so it is marked ``integration`` and left out of
``winnow check``::

    uv run pytest -m integration tests/integration -v

``WINNOW_IT_KEEP=1`` leaves the stack running afterwards (``docker compose -p winnow-it down -v``
removes it).

The Playwright tests in ``apps/web/e2e`` use the same stack and feed; they write the feed with
``python tests/integration/test_stack.py <dir>``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from pathlib import Path
from typing import Any, cast
from xml.sax.saxutils import escape

import httpx
import pytest
import redis

# The first run builds four images, well past the suite's default 300 s timeout.
pytestmark = [pytest.mark.integration, pytest.mark.timeout(1800)]

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ["docker", "compose", "-f", str(ROOT / "docker-compose.test.yml")]
API = f"http://127.0.0.1:{os.environ.get('WINNOW_IT_API_PORT', '14000')}"
REDIS = f"redis://127.0.0.1:{os.environ.get('WINNOW_IT_REDIS_PORT', '16380')}/0"
ADMIN = {"Authorization": "Bearer integration-admin-token"}
FEED_HOST = "http://feedsrv:8080"


# ---------------------------------------------------------------------- fixture feed
@dataclass(frozen=True)
class Item:
    group: str  # food | sports | other
    slug: str
    title: str
    summary: str


FOOD = [
    (
        "Slow-roasted tomato pasta that tastes like late summer",
        "A weeknight sauce built on roasted cherry tomatoes, garlic and basil, ready in forty minutes.",
    ),
    (
        "The secret to a crisp sourdough crust is steam",
        "Bakers explain why a covered pot and a hot oven give loaves a glossy, crackling shell.",
    ),
    (
        "Five one-pan chicken dinners for busy weeknights",
        "Sheet-pan recipes with lemon, paprika and root vegetables that leave a single dish to wash.",
    ),
    (
        "A beginner's guide to making fresh ramen noodles at home",
        "Flour, water and a little alkaline salt are all you need for springy hand-cut noodles.",
    ),
    (
        "Chefs share the spices they cannot cook without",
        "Smoked paprika, cumin and sumac top a survey of restaurant cooks on their pantry staples.",
    ),
    (
        "How to braise short ribs until they fall off the bone",
        "Low heat, red wine and patience turn a tough cut into a rich Sunday dinner.",
    ),
    (
        "Ten vegetarian curries packed with flavor",
        "Chickpea, paneer and lentil curries with coconut milk, ginger and fresh coriander.",
    ),
    (
        "The perfect chocolate chip cookie, tested forty times",
        "Browned butter and an overnight rest in the fridge make the chewiest cookies.",
    ),
    (
        "New bakery's cinnamon buns draw lines around the block",
        "A tiny neighborhood bakery sells out of its cardamom and cinnamon rolls by nine every morning.",
    ),
    (
        "What to cook with a glut of zucchini",
        "Fritters, a lemony salad and a moist loaf cake put a summer harvest to use.",
    ),
    (
        "Street tacos at home: tortillas, salsa and charred pork",
        "A guide to al pastor style tacos with pineapple, onion and a smoky chili salsa.",
    ),
    (
        "Why you should salt your steak a day ahead",
        "Dry brining in the fridge seasons meat deeply and gives a better sear in the skillet.",
    ),
    (
        "Easy homemade dumplings for a family feast",
        "Pork and cabbage filling, simple pleats and a crisp pan-fried base, with a ginger dipping sauce.",
    ),
    (
        "A simple French omelette, folded the classic way",
        "Butter, three eggs and a quick shake of the pan make a soft, pale omelette in a minute.",
    ),
]
SPORTS = [
    (
        "Late penalty sends City through to the cup semi-final",
        "A stoppage-time spot kick settled a tense quarter-final in front of a sold-out stadium.",
    ),
    (
        "Veteran striker scores twice in his farewell season",
        "The 36-year-old forward took his league tally to eighteen goals with a clinical double.",
    ),
    (
        "Tennis star battles back from two sets down to win",
        "A five-set comeback on centre court sent the third seed into the fourth round.",
    ),
    (
        "Basketball rookie posts first career triple-double",
        "Twenty points, eleven rebounds and ten assists lifted the home side to an overtime win.",
    ),
    (
        "Marathon record falls on a cold morning in the city",
        "The winner shaved forty seconds off the course record despite a stiff headwind.",
    ),
    (
        "Cricket captain hits a century as hosts level the series",
        "An unbeaten hundred on a turning pitch set up a comfortable victory on the final day.",
    ),
    (
        "Formula One team confirms new driver line-up",
        "The constructor announced a two-year deal for its reserve driver after a strong junior season.",
    ),
    (
        "Goalkeeper's late save keeps the title race alive",
        "A fingertip stop in the ninetieth minute preserved a narrow away win for the league leaders.",
    ),
    (
        "Rugby side names uncapped winger for the opening test",
        "The selectors handed a debut to a fast young winger after a prolific club campaign.",
    ),
    (
        "Golfer holes out from the bunker to win the playoff",
        "A sand-wedge chip on the first extra hole sealed a first major title.",
    ),
    (
        "Cycling team takes the yellow jersey after the mountain stage",
        "A long solo attack on the final climb moved the climber into the overall lead.",
    ),
    (
        "Hockey club extends winning streak to nine games",
        "Two power-play goals in the third period kept the run going against a division rival.",
    ),
    (
        "Swimmer breaks national record in the 200m freestyle",
        "The twenty-year-old touched the wall first in a time that would have medalled last year.",
    ),
    (
        "Boxing champion retains the belt with a late knockout",
        "A right hand in the eleventh round ended a bruising heavyweight title fight.",
    ),
]
OTHER = [
    (
        "Central bank holds interest rates steady for a third month",
        "Policymakers said inflation is easing but signalled that cuts are not yet on the table.",
    ),
    (
        "Markets rally as tech shares rebound",
        "Major indexes closed higher after strong quarterly results from chip makers.",
    ),
    (
        "Storm warning issued for the coast this weekend",
        "Forecasters expect gale-force winds and heavy rain from Saturday afternoon.",
    ),
    (
        "City council approves new tram line",
        "The fourteen-kilometre route will link the airport with the central station by 2030.",
    ),
    (
        "Ten quiet islands for a winter escape",
        "Ferry-only islands with empty beaches, small guesthouses and mild winter weather.",
    ),
    (
        "Carmaker recalls thousands of SUVs over brake fault",
        "Owners will be contacted to book a free repair at a dealer.",
    ),
    (
        "Streaming service renews its hit detective drama",
        "The crime series will return for a third season after record viewing figures.",
    ),
    (
        "Museum reopens after a two-year renovation",
        "New galleries and a glass roof greet visitors to the restored nineteenth-century building.",
    ),
    (
        "Airline adds direct routes to three new cities",
        "Flights start in the spring as the carrier expands its long-haul network.",
    ),
    (
        "Housing starts climb to a five-year high",
        "Builders broke ground on more homes last month than at any time since the pandemic.",
    ),
    (
        "Band announces a reunion tour after a decade apart",
        "The rock group will play twenty arena dates across Europe next summer.",
    ),
    (
        "Doctors urge flu shots ahead of a busy season",
        "Health officials say vaccination now gives the best protection through the winter.",
    ),
]


def fixture_items() -> list[Item]:
    out: list[Item] = []
    for group, rows in (("food", FOOD), ("sports", SPORTS), ("other", OTHER)):
        for i, (title, summary) in enumerate(rows):
            out.append(Item(group, f"{group}-{i:02d}", title, summary))
    return out


def write_feed(directory: Path, items: list[Item]) -> None:
    """An RSS 2.0 feed dated now (ingest drops anything older than 72 h) and its feeds.yaml."""
    now = datetime.now(UTC)
    entries = []
    for i, it in enumerate(items):
        when = format_datetime(now - timedelta(minutes=5 + 3 * i))
        entries.append(
            f"<item><title>{escape(it.title)}</title>"
            f"<link>{FEED_HOST}/a/{it.slug}</link>"
            f"<guid>{FEED_HOST}/a/{it.slug}</guid>"
            f"<description>{escape(it.summary)}</description>"
            f"<pubDate>{when}</pubDate></item>"
        )
    rss = (
        '<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0"><channel>'
        f"<title>Integration fixture</title><link>{FEED_HOST}/</link>"
        f"<description>Fixture feed</description>{''.join(entries)}</channel></rss>\n"
    )
    (directory / "feed.xml").write_text(rss, encoding="utf-8")
    (directory / "feeds.yaml").write_text(
        "feeds:\n"
        "  - name: 'Integration fixture'\n"
        f"    url: '{FEED_HOST}/feed.xml'\n"
        "    topic_hint: 'world'\n"
        "    terms_class: 'open'\n"
        "    terms_ok: true\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------- helpers
def wait_for[T](what: str, probe: Callable[[], T | None], timeout: float, every: float = 2.0) -> T:
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        try:
            got = probe()
        except (httpx.HTTPError, redis.RedisError) as e:
            got, last = None, e
        if got is not None:
            return got
        time.sleep(every)
    pytest.fail(f"timed out after {timeout:.0f} s waiting for {what} (last error: {last!r})")


class Keys:
    """Typed reads of the featurizer's Redis state (the client decodes to str)."""

    def __init__(self, url: str) -> None:
        self.r = redis.Redis.from_url(url, decode_responses=True)

    def hash(self, key: str) -> dict[str, str]:
        return cast(dict[str, str], self.r.hgetall(key))

    def list(self, key: str) -> list[str]:
        return cast(list[str], self.r.lrange(key, 0, -1))

    def zset(self, key: str) -> set[str]:
        """Members of a sorted set (``u:{uid}:seen`` is scored by event time)."""
        return set(cast(list[str], self.r.zrange(key, 0, -1)))


def consent_version() -> str:
    src = (ROOT / "packages" / "ts" / "shared" / "src" / "index.ts").read_text(encoding="utf-8")
    m = re.search(r"CONSENT_VERSION = '([^']+)'", src)
    assert m, "CONSENT_VERSION not found in the shared package"
    return m.group(1)


def compose(*args: str, env: dict[str, str], check: bool = True) -> None:
    subprocess.run([*COMPOSE, *args], cwd=ROOT, env=env, check=check)


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[Item]]:
    if shutil.which("docker") is None:
        pytest.skip("docker is not installed")
    version = os.environ.get("MODEL_VERSION", "v1")
    if not (ROOT / "models" / version).is_dir():
        pytest.skip(f"model bundle models/{version} not found (export it first)")
    items = fixture_items()
    feed_dir = tmp_path_factory.mktemp("feed")
    write_feed(feed_dir, items)
    env = {**os.environ, "WINNOW_IT_FEED_DIR": str(feed_dir)}
    compose("down", "-v", "--remove-orphans", env=env, check=False)
    compose("up", "-d", "--build", env=env)
    try:
        wait_for(
            "the API",
            lambda: True if httpx.get(f"{API}/api/health", timeout=5).status_code == 200 else None,
            timeout=300,
        )
        yield items
    except BaseException:
        compose("logs", "--tail", "40", env=env, check=False)
        raise
    finally:
        if os.environ.get("WINNOW_IT_KEEP") != "1":
            compose("down", "-v", "--remove-orphans", env=env, check=False)


def feed(client: httpx.Client, page: int = 1) -> dict[str, Any]:
    r = client.get("/api/feed", params={"page": page, "mode": "winnow"})
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    assert body["fallback"] is False, "the API fell back to trending; recsvc did not answer"
    return body


def explanations(client: httpx.Client, page: dict[str, Any]) -> list[dict[str, Any]]:
    """recsvc's explanation of every card on a page, in card order."""
    out: list[dict[str, Any]] = []
    for c in page["items"]:
        r = client.get(f"/api/explain/{page['requestId']}/{c['articleId']}")
        assert r.status_code == 200, r.text
        out.append(r.json())
    return out


def food_lift(page: dict[str, Any], expl: list[dict[str, Any]], group_of: dict[str, str]) -> float:
    """Mean predicted click probability of the page's food stories over that of the rest."""
    food: list[float] = []
    other: list[float] = []
    for c, e in zip(page["items"], expl, strict=True):
        if e.get("p_click") is not None:
            (food if group_of.get(c["title"]) == "food" else other).append(float(e["p_click"]))
    assert food and other, "a page without both food and other scored stories"
    return (sum(food) / len(food)) / (sum(other) / len(other))


# ---------------------------------------------------------------------- the test
def test_a_click_reshapes_the_next_feed(stack: list[Item]) -> None:
    items = stack
    group_of = {it.title: it.group for it in items}
    url_of = {it.title: f"{FEED_HOST}/a/{it.slug}" for it in items}
    rds = Keys(REDIS)

    # 1. Ingest stores the fixture and recsvc indexes it (pub/sub, no restart).
    def indexed() -> dict[str, Any] | None:
        o = httpx.get(f"{API}/api/admin/overview", headers=ADMIN, timeout=10).json()
        pool = o["ingest"]["livePool"] or 0
        index = (o["recsvc"] or {}).get("index", 0)
        return o if pool >= 0.9 * len(items) and index >= pool else None

    overview = wait_for("the fixture to be ingested and indexed", indexed, timeout=240)
    assert overview["ingest"]["feedsFailing"] == 0

    with httpx.Client(base_url=API, timeout=30) as client:
        # 2. Consent, then topics that say nothing about food.
        r = client.post(
            "/api/session", json={"consentVersion": consent_version(), "ageConfirmed": True}
        )
        assert r.status_code == 201, r.text
        uid = client.cookies.get("winnow_sid")
        assert uid
        r = client.post("/api/onboarding", json={"topics": ["finance", "travel", "autos"]})
        assert r.status_code == 200, r.text

        # 3. The first feed comes from the models and is explainable.
        first = feed(client)
        assert len(first["items"]) >= 10
        before = explanations(client, first)
        assert before[0]["funnel"]["shown"] >= len(first["items"])
        lift_before = food_lift(first, before, group_of)

        # 4. Click three food stories (from later pages if the first has fewer than three).
        pages, clicked = [first], []
        while True:
            for c in pages[-1]["items"]:
                if group_of.get(c["title"]) == "food" and len(clicked) < 3:
                    clicked.append((pages[-1]["requestId"], c))
            if len(clicked) == 3 or len(pages) == 3:
                break
            pages.append(feed(client, page=len(pages) + 1))
        assert len(clicked) == 3, "fewer than three food stories reachable in three pages"

        aff_before = rds.hash(f"u:{uid}:aff")
        for req, c in clicked:
            r = client.get(c["href"], follow_redirects=False)
            assert r.status_code == 302, r.text
            # The redirect target is the stored article URL, never something from the request.
            assert r.headers["location"] == url_of[c["title"]]
            assert req in c["href"]
        clicked_ids = {int(c["articleId"]) for _, c in clicked}

        # 5. The featurizer applies the clicks: history, click count, category affinity.
        def applied() -> dict[str, str] | None:
            meta = rds.hash(f"u:{uid}:meta")
            hist = {int(e.split("|")[0]) for e in rds.list(f"u:{uid}:hist")}
            return meta if int(meta.get("n_clicks", 0)) >= 3 and clicked_ids <= hist else None

        wait_for("the featurizer to apply the clicks", applied, timeout=60, every=0.5)
        assert clicked_ids <= {int(a) for a in rds.zset(f"u:{uid}:seen")}
        aff_after = rds.hash(f"u:{uid}:aff")
        cats = {rds.hash(f"a:{a}:meta").get("cat") for a in clicked_ids} - {None}
        assert cats, "the clicked articles have no category metadata in Redis"
        for cat in cats:
            assert cat is not None
            assert float(aff_after.get(cat, 0)) > float(aff_before.get(cat, 0))

        # 6. The next feed drops what was clicked, and the ranker now favours food. The count
        # of food stories in the top 10 is no measure: the re-ranker caps each category at 3
        # per block of 10. The ranker's scores come before that cap.
        nxt = feed(client)
        shown = {int(c["articleId"]) for c in nxt["items"]}
        assert not shown & clicked_ids, "clicked stories came back (seen filter)"
        after = explanations(client, nxt)
        lift_after = food_lift(nxt, after, group_of)
        assert lift_after > lift_before, (
            f"food / other mean click probability: {lift_before:.3f} before, {lift_after:.3f} after"
        )
        # "Because you read" cites the reader's closest stories by text: always from their own
        # history, and for food stories now the food they read, never an onboarding pick
        # passed off as reading.
        cited = {int(b["article_id"]) for e in after for b in e.get("because_you_read") or []}
        hist = {int(x.split("|")[0]) for x in rds.list(f"u:{uid}:hist")}
        assert cited and cited <= hist, f"explanations cite {cited}, history is {hist}"
        for e in after:
            for b in e.get("because_you_read") or []:
                assert (b["kind"] == "read") == (int(b["article_id"]) in clicked_ids), b
        food_reasons = [
            e["because_you_read"][0]
            for c, e in zip(nxt["items"], after, strict=True)
            if group_of.get(c["title"]) == "food" and e.get("because_you_read")
        ]
        assert food_reasons and all(b["kind"] == "read" for b in food_reasons), food_reasons

    # 7. Postgres has the clicks too (the API's own record, apart from the stream).
    o = httpx.get(f"{API}/api/admin/overview", headers=ADMIN, timeout=10).json()
    assert o["events24h"].get("click", 0) >= 3
    assert o["featurizer"] is not None and o["featurizer"]["pending"] == 0

    # 8. The features recsvc served can be rebuilt from Postgres alone (training/serving
    # skew). The stack logs every served item, so every page from the models is checked:
    # at least the first feed and the one after the clicks.
    out = subprocess.run(
        [*COMPOSE, "exec", "-T", "recsvc", "winnow-ops", "skew-check", "--hours", "2"],
        cwd=ROOT,
        # exec reads the whole file, which needs the feed directory set; its value is unused.
        env={**os.environ, "WINNOW_IT_FEED_DIR": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr
    o = httpx.get(f"{API}/api/admin/overview", headers=ADMIN, timeout=10).json()
    assert o["skew"] is not None and o["skew"]["ok"], o["skew"]
    assert o["skew"]["n_values"] >= 2 * 20 * 15, o["skew"]
    assert o["skew"]["pass_rate"] == 1.0, out.stdout


if __name__ == "__main__":
    # Writes the fixture feed for the browser tests, which run against the same stack.
    write_feed(Path(sys.argv[1]), fixture_items())
