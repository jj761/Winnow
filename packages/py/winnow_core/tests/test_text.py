from hypothesis import given
from hypothesis import strategies as st

from winnow_core.text import MAX_CHARS, article_text, normalize


def test_basic_normalization() -> None:
    assert normalize("  Hello\t\n  world  ") == "Hello world"
    assert normalize("ﬁnance") == "finance"  # NFKC folds the ligature
    fullwidth = "".join(chr(0xFEE0 + ord(c)) for c in "Fullwidth")  # U+FF26 ...
    assert normalize(fullwidth) == "Fullwidth"


def test_article_text_join_rules() -> None:
    assert (
        article_text("Stocks rally", "Markets rose today.") == "Stocks rally. Markets rose today."
    )
    assert article_text("Who won?", "The home team.") == "Who won? The home team."
    assert article_text("Title only", "") == "Title only"
    assert article_text("Title only", None) == "Title only"
    assert article_text("", "Abstract only") == "Abstract only"


def test_cap() -> None:
    assert len(article_text("t" * 400, "a" * 400)) == MAX_CHARS


@given(st.text())
def test_normalize_is_idempotent_and_capped(s: str) -> None:
    once = normalize(s)
    assert normalize(once) == once
    assert len(once) <= MAX_CHARS
    assert once == once.strip()
    assert "  " not in once


@given(st.text(), st.text())
def test_article_text_is_normalized(title: str, abstract: str) -> None:
    out = article_text(title, abstract)
    assert normalize(out) == out
