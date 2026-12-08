"""Text normalization shared by offline embedding (MIND) and live ingestion (RSS).

The text we embed for an article is ``title + ". " + abstract``,
normalized with Unicode NFKC, collapsed whitespace and a 512-character cap. The SAME
function runs offline and live; any difference here would silently shift every live
article's embedding away from what the models were trained on.
"""

from __future__ import annotations

import re
import unicodedata

MAX_CHARS = 512
_WS = re.compile(r"\s+")
_ENDS_SENTENCE = (".", "!", "?", ":", ";", "…")


def _one_pass(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _WS.sub(" ", text).strip()
    return text[:MAX_CHARS].rstrip()


def normalize(text: str) -> str:
    """NFKC + whitespace collapse + strip + cap at MAX_CHARS. Idempotent.

    A single pass is not always a fixed point: cutting at MAX_CHARS can split a character
    sequence that NFKC then re-composes. We iterate until the output stops changing; in
    practice that takes one or two passes.
    """
    previous = text
    for _ in range(5):
        current = _one_pass(previous)
        if current == previous:
            return current
        previous = current
    return previous


def article_text(title: str | None, abstract: str | None) -> str:
    """The exact text we embed for an article: normalized ``title + ". " + abstract``.

    If the title already ends in sentence punctuation, it is joined with a space instead,
    so we never produce "Title?. Abstract". An empty abstract gives the title alone.
    """
    t = normalize(title or "")
    a = normalize(abstract or "")
    if not a:
        return t
    if not t:
        return a
    sep = " " if t.endswith(_ENDS_SENTENCE) else ". "
    return normalize(t + sep + a)
