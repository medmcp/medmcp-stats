"""Tests for the impute tool."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_stats.tools.impute import impute


def _table_with_gaps(tmp_path: Path) -> Path:
    rng = np.random.default_rng(21)
    n = 50
    age = rng.integers(20, 60, n).astype(float)
    edss = rng.uniform(0, 6, n)
    age[:5] = np.nan  # 5 missing ages
    edss[5:8] = np.nan  # 3 missing EDSS
    frame = pd.DataFrame(
        {"subject_id": range(1, n + 1), "age": age, "edss": edss, "sex": ["F", "M"] * 25}
    )
    path = tmp_path / "c.csv"
    frame.to_csv(path, index=False)
    return path


def test_median_impute_fills_all_gaps(tmp_path: Path) -> None:
    """Median imputation fills every missing numeric value and reports the counts."""
    path = _table_with_gaps(tmp_path)
    result = impute(path, method="median", output_dir=tmp_path / "out")
    assert result["filled"] == {"age": 5, "edss": 3}
    assert result["total_filled"] == 8
    assert "subject_id" not in result["columns"]  # identifier left alone
    written = pd.read_csv(result["imputed_path"])
    assert int(written[["age", "edss"]].isna().sum().sum()) == 0
    original = pd.read_csv(path)
    assert written.loc[0, "age"] == original["age"].median()
    assert int(original["age"].isna().sum()) == 5  # source table untouched


def test_impute_only_named_column(tmp_path: Path) -> None:
    """Restricting to one column leaves the others untouched; text is not imputed."""
    result = impute(
        _table_with_gaps(tmp_path),
        method="mean",
        columns=["age", "sex"],
        output_dir=tmp_path / "out",
    )
    assert set(result["filled"]) == {"age"}
    assert any("not numeric" in n for n in result["notes"])
    written = pd.read_csv(result["imputed_path"])
    assert int(written["edss"].isna().sum()) == 3


def test_knn_impute_runs(tmp_path: Path) -> None:
    """KNN imputation also fills the gaps."""
    result = impute(_table_with_gaps(tmp_path), method="knn", output_dir=tmp_path / "out")
    assert result["total_filled"] == 8
