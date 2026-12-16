"""Simulated users for exercising the live loop locally (``winnow serve simulate``).

Each user prefers a few categories. A round asks recsvc for a feed, views the first items, and
clicks with a probability that is higher in the preferred categories; events go to the Redis
Stream exactly as the API will send them, so the featurizer, the counters and the next feeds all
react. Used to warm up state before a load test and to check the loop end to end.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
import numpy as np
import redis


@dataclass
class SimUser:
    uid: str
    likes: set[str]


def simulate(
    recsvc_url: str,
    redis_url: str,
    categories: list[str],
    users: int = 100,
    rounds: int = 3,
    seed: int = 0,
    p_like: float = 0.25,
    p_other: float = 0.02,
    views_per_feed: int = 10,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    r = redis.Redis.from_url(redis_url, decode_responses=True)
    pop = [
        SimUser(f"sim-{seed}-{i}", set(rng.choice(categories, size=2, replace=False).tolist()))
        for i in range(users)
    ]
    shown = clicks = liked_clicks = 0
    with httpx.Client(base_url=recsvc_url, timeout=30.0) as http:
        for u in pop:
            http.post("/onboard", json={"user_id": u.uid, "topics": sorted(u.likes)})
        for _ in range(rounds):
            for u in pop:
                req = str(uuid.uuid4())
                res = http.post(
                    "/recommend", json={"request_id": req, "user_id": u.uid, "n": 20}
                ).json()
                pipe = r.pipeline(transaction=False)
                for it in res["items"][:views_per_feed]:
                    aid = it["article_id"]
                    expl = http.get(f"/explain/{req}/{aid}")
                    cat = expl.json().get("category") if expl.status_code == 200 else None
                    now = time.time()
                    pipe.xadd("events", _event("view", u.uid, aid, now, req))
                    shown += 1
                    liked = cat in u.likes
                    if rng.random() < (p_like if liked else p_other):
                        pipe.xadd("events", _event("click", u.uid, aid, now + 0.001, req))
                        clicks += 1
                        liked_clicks += int(liked)
                pipe.execute()
    return {
        "users": users,
        "views": shown,
        "clicks": clicks,
        "ctr": clicks / max(shown, 1),
        "liked_share_of_clicks": liked_clicks / max(clicks, 1),
    }


def _event(etype: str, uid: str, aid: int, at: float, req: str) -> Any:
    return {
        "id": str(uuid.uuid4()),
        "type": etype,
        "user_id": uid,
        "article_id": str(aid),
        "at": repr(at),
        "request_id": req,
    }
