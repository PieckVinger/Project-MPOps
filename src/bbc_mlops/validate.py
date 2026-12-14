"""Stage 1: Validate raw BBC dataset schema using Pandera."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from omegaconf import DictConfig

try:
    import pandera.pandas as pa
except ImportError:
    import pandera as pa


def build_schema(text_col: str, label_col: str, allowed_labels: list[str]) -> pa.DataFrameSchema:
    """Build a Pandera schema enforcing non-empty text, valid labels, and no nulls."""
    return pa.DataFrameSchema(
        {
            text_col: pa.Column(
                str,
                nullable=False,
                checks=pa.Check(
                    lambda s: s.astype(str).str.strip().str.len() > 0,
                    error="text_must_not_be_empty",
                ),
            ),
            label_col: pa.Column(
                str,
                nullable=False,
                checks=pa.Check.isin(allowed_labels, error="unknown_label"),
            ),
        },
        strict=False,
    )


def validate_dataframe(
    df: pd.DataFrame,
    text_col: str,
    label_col: str,
    allowed_labels: list[str],
) -> tuple[bool, dict[str, Any]]:
    """Validate df against schema and return (passed, report_dict)."""
    schema = build_schema(text_col, label_col, allowed_labels)
    report: dict[str, Any] = {
        "status": "passed",
        "num_rows": int(len(df)),
        "columns": list(df.columns),
        "errors": [],
    }
    try:
        schema.validate(df, lazy=True)
        report["label_counts"] = {
            str(k): int(v) for k, v in df[label_col].value_counts().to_dict().items()
        }
        return True, report
    except pa.errors.SchemaErrors as exc:
        report["status"] = "failed"
        failure_cases = exc.failure_cases.fillna("NaN").to_dict(orient="records")
        report["num_errors"] = len(failure_cases)
        report["errors"] = failure_cases[:50]  # cap size for readability
        return False, report


@hydra.main(version_base=None, config_path="../../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    raw_path = Path(cfg.data.raw_path)
    report_path = Path(cfg.paths.validation_report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path, keep_default_na=True)
    passed, report = validate_dataframe(
        df=df,
        text_col=cfg.data.text_col,
        label_col=cfg.data.label_col,
        allowed_labels=list(cfg.data.allowed_labels),
    )
    report["input_path"] = str(raw_path)

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not passed:
        print(f"[VALIDATE FAILED] {report['num_errors']} rule violation(s). See {report_path}")
        sys.exit(1)

    print(f"[VALIDATE PASSED] {report['num_rows']} rows validated. Report saved to {report_path}")


if __name__ == "__main__":
    main()