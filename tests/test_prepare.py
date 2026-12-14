"""Unit tests for text preprocessing."""

from bbc_mlops.prepare import clean_text


def test_clean_text_lemma_removes_urls_and_stopwords() -> None:
    out = clean_text(
        "Check https://example.com! The players are running fast.",
        stop_words={"the", "are"},
        method="lemma",
    )
    assert "http" not in out
    assert "the" not in out.split()
    assert "player" in out.split()


def test_clean_text_stem_mode() -> None:
    out = clean_text(
        "The players are running quickly!",
        stop_words={"the", "are"},
        method="stem",
    )
    assert "run" in out.split()