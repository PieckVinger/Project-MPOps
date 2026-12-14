"""Unit tests for tracking helpers."""

from pathlib import Path

from bbc_mlops.tracking import data_hash, flatten, git_sha


def test_flatten_nested_dict() -> None:
    nested = {"seed": 42, "model": {"name": "logreg", "C": 2.0}, "tags": ["a", "b"]}
    assert flatten(nested) == {
        "seed": 42,
        "model.name": "logreg",
        "model.C": 2.0,
        "tags": "a,b",
    }


def test_git_sha_returns_non_empty_string() -> None:
    sha = git_sha()
    assert isinstance(sha, str) and len(sha) >= 6


def test_data_hash_reads_dvc_pointer(tmp_path: Path) -> None:
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("category,text\nsport,hello\n", encoding="utf-8")
    dvc_file = tmp_path / "sample.csv.dvc"
    dvc_file.write_text(
        "outs:\n- md5: 0123456789abcdef0123456789abcdef\n  path: sample.csv\n",
        encoding="utf-8",
    )
    assert data_hash(csv_file) == "0123456789abcdef0123456789abcdef"