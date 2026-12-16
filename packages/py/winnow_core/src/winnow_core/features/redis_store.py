# redis-py leaves some parameters untyped; strict mode would flag every client call.
# pyright: reportUnknownMemberType=false
"""Redis ``StateStore`` for the online services.

Key layout (``{k}`` is a counter key: an int, a str, or a tuple joined with ``:``):

* ``a:{aid}:meta``: hash ``cat``, ``sub``, ``first_seen``, ``title_len``.
* ``cnt:{ns}:{k}``: hash, field = 5-minute bucket, value = count (``HINCRBY``). One key per
  counter instead of one per bucket, so a window is a single ``HGETALL``. TTL 25 h, refreshed
  on every increment.
* ``act:{ns}``: sorted set of counter keys scored by their newest bucket, for the pool.
* ``u:{uid}:hist``: list of ``aid|ts|kind`` (newest last, at most ``HIST_MAX``).
* ``u:{uid}:aff``: hash, field = affinity key, value = decayed count; ``u:{uid}:meta``: hash
  ``n_clicks``, ``pseudo``, ``aff_ts``.

Floats are written with ``repr``, which round-trips exactly, so the in-memory and Redis
backends give identical features.
"""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import redis
from numpy.typing import NDArray

from winnow_core.features.spec import BUCKET_SECONDS, NAMESPACES, RETAIN_BUCKETS
from winnow_core.features.state import ArticleBatch, Key, UserState

COUNTER_TTL_SECONDS = RETAIN_BUCKETS * BUCKET_SECONDS


def key_str(k: Key) -> str:
    if isinstance(k, tuple):
        return ":".join(str(x) for x in cast(tuple[object, ...], k))
    return str(k)


def _parse_key(s: str) -> Key:
    return int(s) if s.lstrip("-").isdigit() else s


class RedisStateStore:
    def __init__(self, client: redis.Redis) -> None:
        self.r = client

    @classmethod
    def from_url(cls, url: str) -> RedisStateStore:
        return cls(redis.Redis.from_url(url, decode_responses=True))

    # ------------------------------------------------------------------ articles
    def put_articles(
        self,
        aids: Sequence[int],
        cat: Sequence[int],
        sub: Sequence[int],
        first_seen: Sequence[float],
        title_len: Sequence[float],
    ) -> None:
        pipe = self.r.pipeline(transaction=False)
        for a, c, s, f, t in zip(aids, cat, sub, first_seen, title_len, strict=True):
            pipe.hset(
                f"a:{int(a)}:meta",
                mapping={
                    "cat": int(c),
                    "sub": int(s),
                    "first_seen": repr(float(f)),
                    "title_len": repr(float(t)),
                },
            )
        pipe.execute()

    def get_articles(self, aids: NDArray[np.int64]) -> ArticleBatch:
        aids = np.asarray(aids, dtype=np.int64)
        pipe = self.r.pipeline(transaction=False)
        for a in aids.tolist():
            pipe.hgetall(f"a:{a}:meta")
        rows = cast(list[dict[str, str]], pipe.execute())
        n = len(aids)
        known = np.array([bool(r) for r in rows], dtype=np.bool_).reshape(n)
        return ArticleBatch(
            known=known,
            cat=np.array([int(r["cat"]) if r else -1 for r in rows], dtype=np.int64).reshape(n),
            sub=np.array([int(r["sub"]) if r else -1 for r in rows], dtype=np.int64).reshape(n),
            first_seen=np.array(
                [float(r["first_seen"]) if r else np.nan for r in rows], dtype=np.float64
            ).reshape(n),
            title_len=np.array(
                [float(r["title_len"]) if r else np.nan for r in rows], dtype=np.float64
            ).reshape(n),
        )

    # ------------------------------------------------------------------ counters
    def incr(self, ns: str, keys: Sequence[Key], amounts: Sequence[int], bucket: int) -> None:
        pipe = self.r.pipeline(transaction=False)
        for k, n in zip(keys, amounts, strict=True):
            self.counter_incr(pipe, ns, k, n, bucket)
        pipe.execute()

    def window_counts(
        self, ns: str, keys: Sequence[Key], last_bucket: int, lengths: Sequence[int]
    ) -> NDArray[np.int64]:
        pipe = self.r.pipeline(transaction=False)
        for k in keys:
            pipe.hgetall(f"cnt:{ns}:{key_str(k)}")
        rows = cast(list[dict[str, str]], pipe.execute())
        out = np.zeros((len(keys), len(lengths)), dtype=np.int64)
        for i, fields in enumerate(rows):
            if not fields:
                continue
            bs = np.array([int(b) for b in fields], dtype=np.int64)
            cs = np.array([int(v) for v in fields.values()], dtype=np.int64)
            for j, n in enumerate(lengths):
                sel = (bs <= last_bucket) & (bs > last_bucket - n)
                out[i, j] = int(cs[sel].sum())
        return out

    def active_keys(self, ns: str, first_bucket: int) -> list[Key]:
        members = cast(list[str], self.r.zrangebyscore(f"act:{ns}", first_bucket, "+inf"))
        return [_parse_key(m) for m in members]

    def prune(self, before_bucket: int) -> None:
        # The namespaces are fixed, so no KEYS scan (which blocks a live Redis).
        for ns in NAMESPACES:
            name = f"act:{ns}"
            stale = cast(list[str], self.r.zrangebyscore(name, "-inf", f"({before_bucket}"))
            if stale:
                pipe = self.r.pipeline(transaction=False)
                for ks in stale:
                    pipe.delete(f"cnt:{ns}:{ks}")
                pipe.zrem(name, *stale)
                pipe.execute()

    # ------------------------------------------------------------------ users
    @staticmethod
    def user_reads(pipe: Any, uid: Key) -> None:
        """Queue the three reads of one user's state on ``pipe`` (see :meth:`parse_user`)."""
        u = key_str(uid)
        pipe.hgetall(f"u:{u}:meta")
        pipe.lrange(f"u:{u}:hist", 0, -1)
        pipe.hgetall(f"u:{u}:aff")

    @staticmethod
    def parse_user(res: Sequence[Any]) -> UserState | None:
        """The state from the three replies queued by :meth:`user_reads`."""
        meta = cast(dict[str, str], res[0])
        if not meta:
            return None
        hist = cast(list[str], res[1])
        aff = cast(dict[str, str], res[2])
        state = UserState(
            n_clicks=int(meta["n_clicks"]),
            pseudo=meta["pseudo"] == "1",
            aff={int(k): float(v) for k, v in aff.items()},
            aff_ts=float(meta["aff_ts"]) if meta.get("aff_ts") else None,
        )
        items, ts, kinds = array("q"), array("d"), array("b")
        for entry in hist:
            a, t, k = entry.split("|")
            items.append(int(a))
            ts.append(float(t))
            kinds.append(int(k))
        state.hist_items, state.hist_ts, state.hist_kind = items, ts, kinds
        return state

    def get_user(self, uid: Key) -> UserState | None:
        return self.get_users([uid])[0]

    def get_users(self, uids: Sequence[Key]) -> list[UserState | None]:
        """Several users' states in one round trip."""
        if not uids:
            return []
        pipe = self.r.pipeline(transaction=False)
        for uid in uids:
            self.user_reads(pipe, uid)
        res: list[Any] = pipe.execute()
        return [self.parse_user(res[3 * i : 3 * i + 3]) for i in range(len(uids))]

    @staticmethod
    def user_writes(pipe: Any, uid: Key, state: UserState) -> None:
        """Queue the writes that replace one user's state on ``pipe``."""
        u = key_str(uid)
        pipe.delete(f"u:{u}:hist", f"u:{u}:aff")
        if len(state.hist_items):
            pipe.rpush(
                f"u:{u}:hist",
                *[
                    f"{a}|{t!r}|{k}"
                    for a, t, k in zip(
                        state.hist_items, state.hist_ts, state.hist_kind, strict=True
                    )
                ],
            )
        if state.aff:
            pipe.hset(f"u:{u}:aff", mapping={str(k): repr(v) for k, v in state.aff.items()})
        pipe.hset(
            f"u:{u}:meta",
            mapping={
                "n_clicks": state.n_clicks,
                "pseudo": "1" if state.pseudo else "0",
                "aff_ts": "" if state.aff_ts is None else repr(state.aff_ts),
            },
        )

    @staticmethod
    def counter_incr(pipe: Any, ns: str, k: Key, n: int, bucket: int) -> None:
        """Queue one counter increment on ``pipe`` (as :meth:`incr` does)."""
        ks = key_str(k)
        name = f"cnt:{ns}:{ks}"
        pipe.hincrby(name, str(bucket), int(n))
        pipe.expire(name, COUNTER_TTL_SECONDS)
        pipe.zadd(f"act:{ns}", {ks: bucket}, gt=True)

    def put_user(self, uid: Key, state: UserState) -> None:
        pipe = self.r.pipeline(transaction=True)
        self.user_writes(pipe, uid, state)
        pipe.execute()
