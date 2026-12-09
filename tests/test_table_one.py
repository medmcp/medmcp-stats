"""Tests for table_one (tableone)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medmcp_stats.tools.table_one import table_one


def _table(tmp_path: Path) -> Path:
    """A small cohort with a missing value, an ordinal score, and a skewed feature."""
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "subject_id": list(range(1, 41)),
            "age": rng.integers(20, 65, 40),
            "sex": rng.choice(["F", "M"], 40),
            "edss": np.clip(np.round(rng.uniform(0, 6, 40) * 2) / 2, 0, 10),  # ordinal
            "lesion_volume_ml": rng.gamma(2.0, 3.0, 40),  # right-skewed
        }
    )
    frame.loc[0, "edss"] = np.nan  # one missing value
    path = tmp_path / "cohort.csv"
    frame.to_csv(path, index=False)
    return path


def test_table_one_writes_csv_and_markdown(tmp_path: Path) -> None:
    """Table 1 is written as CSV + Markdown; the identifier column is left out."""
    result = table_one(_table(tmp_path), output_dir=tmp_path / "out")
    assert result["n"] == 40
    assert Path(result["csv_path"]).is_file()
    assert Path(result["markdown_path"]).is_file()
    assert "subject_id" not in result["columns"]
    assert any("identifiers: subject_id" in n for n in result["notes"])
    assert "age, mean (SD)" in result["table"]


def test_table_one_grouped_matches_pandas(tmp_path: Path) -> None:
    """Per-group columns, a p-value and the test; mean (SD) equals pandas."""
    path = _table(tmp_path)
    result = table_one(path, groupby="sex", nonnormal=["edss"], output_dir=tmp_path / "out")
    frame = pd.read_csv(path)
    assert result["groups"] == {k: int(v) for k, v in frame["sex"].value_counts().items()}
    female = frame.loc[frame["sex"] == "F", "age"]
    assert f"{female.mean():.1f} ({female.std():.1f})" in result["table"]
    assert "edss, median [Q1,Q3]" in result["table"]
    assert "Kruskal-Wallis" in result["table"]
    assert "P-Value" in result["table"]


def test_table_one_refuses_cohort_file(tmp_path: Path) -> None:
    """A medmcp-cohort .h5ad is pointed to export_cohort instead of a cryptic error."""
    with pytest.raises(ValueError, match="export_cohort"):
        table_one(tmp_path / "cohort.h5ad", output_dir=tmp_path / "out")


def test_table_one_names_unknown_categories(tmp_path: Path) -> None:
    """'Not Reported' stays a category, and a note says so and how to drop it."""
    frame = pd.DataFrame(
        {
            "race": ["White"] * 20 + ["Black"] * 8 + ["Not Reported"] * 4,
            "sex": ["F", "M"] * 16,
            "age": np.arange(32) + 40,
        }
    )
    path = tmp_path / "t.csv"
    frame.to_csv(path, index=False)
    result = table_one(path, groupby="sex", output_dir=tmp_path / "out")
    note = next(n for n in result["notes"] if "Not Reported" in n)
    assert "part of its test" in note and "race != Not Reported" in note
    assert "Not Reported" in result["table"]
