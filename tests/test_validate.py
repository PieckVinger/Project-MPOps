"""Unit tests for Pandera raw-data validation."""

import pandas as pd

from bbc_mlops.validate import validate_dataframe

ALLOWED = ["business", "entertainment", "politics", "sport", "tech"]


def test_validate_accepts_clean_data() -> None:
    df = pd.DataFrame(
        {
            "category": ["sport", "tech"],
            "text": ["Arsenal won the match", "New chip launched today"],
        }
    )
    passed, report = validate_dataframe(df, "text", "category", ALLOWED)
    assert passed is True
    assert report["status"] == "passed"


def test_validate_rejects_unknown_label_and_empty_text() -> None:
    df = pd.DataFrame(
        {
            "category": ["unknown_topic", "sport"],
            "text": ["Some article text", "   "],
        }
    )
    passed, report = validate_dataframe(df, "text", "category", ALLOWED)
    assert passed is False
    assert report["status"] == "failed"
    assert report["num_errors"] >= 2