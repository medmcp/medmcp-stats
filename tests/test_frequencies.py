"""Frequency tables, checked against pandas value_counts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medmcp_stats.tools.frequencies import frequencies


def _table(tmp_path: Path) -> Path:
    """Tumour types with a tie, an 'Unknown' label, and empty cells; ids and sex."""
    rng = np.random.default_rng(7)
    types = ["colon"] * 30 + ["breast"] * 25 + ["lung"] * 12 + ["ovary"] * 12 + ["skin"] * 5
    types += ["Unknown"] * 4 + [""] * 2
    n = len(types)
    frame = pd.DataFrame(
        {
            "patient_id": [f"P{i:03d}" for i in range(n)],
            "tumour": types,
            "sex": rng.choice(["F", "M"], n),
        }
    )
    data = tmp_path / "data"
    data.mkdir()
    path = data / "clinical.csv"
    frame.to_csv(path, index=False)
    return path


def test_counts_match_pandas_with_missing_row(tmp_path: Path) -> None:
    """Counts, ranks and percentages equal value_counts; empty cells are one (missing) row."""
    path = _table(tmp_path)
    res = frequencies(path, ["tumour"], output_dir=tmp_path / "out")
    raw = pd.read_csv(path)["tumour"]
    expected = raw.value_counts(dropna=True)
    rows = {r["value"]: r for r in res["frequencies"]}
    for label, n in expected.items():
        assert rows[label]["n"] == n
        assert rows[label]["percent"] == pytest.approx(100 * n / len(raw), abs=0.05)
        assert rows[label]["percent_of_non_missing"] == pytest.approx(
            100 * n / raw.notna().sum(), abs=0.05
        )
    assert rows["(missing)"]["n"] == 2 and rows["(missing)"]["percent_of_non_missing"] is None
    assert sum(int(r["n"]) for r in res["frequencies"]) == len(raw) == res["n"]  # type: ignore[arg-type]
    assert [r["value"] for r in res["frequencies"][:2]] == ["colon", "breast"]
    assert res["frequencies"][0]["rank"] == 1
    assert any("'Unknown' counted as a category" in n for n in res["notes"])
    assert Path(res["csv_path"]).is_file()
    assert Path(res["csv_path"]).parent == tmp_path / "out"


def test_top_pools_the_rest_and_notes_ties(tmp_path: Path) -> None:
    """top=3 keeps three, pools the rest into one row, and says lung/ovary tie at the cut."""
    res = frequencies(_table(tmp_path), ["tumour"], top=3, output_dir=tmp_path / "out")
    values = [r["value"] for r in res["frequencies"]]
    assert values == ["colon", "breast", "lung", "(other: 3 categories)", "(missing)"]
    other = res["frequencies"][3]
    assert other["n"] == 12 + 5 + 4 and other["rank"] is None
    assert any("same count (12)" in n for n in res["notes"])


def test_groupby_percentages_within_group(tmp_path: Path) -> None:
    """With groupby every group's rows add up to its n and to 100 %."""
    path = _table(tmp_path)
    res = frequencies(path, ["tumour"], groupby="sex", output_dir=tmp_path / "out")
    raw = pd.read_csv(path)
    assert res["groups"] == {k: int(v) for k, v in raw["sex"].value_counts().sort_index().items()}
    for g, n in res["groups"].items():
        rows = [r for r in res["frequencies"] if r["group"] == g]
        assert sum(int(r["n"]) for r in rows) == n  # type: ignore[arg-type]
        assert sum(float(r["percent"]) for r in rows) == pytest.approx(100, abs=0.5)  # type: ignore[arg-type]
        colon = raw[(raw["sex"] == g) & (raw["tumour"] == "colon")]
        assert next(r for r in rows if r["value"] == "colon")["n"] == len(colon)


def test_where_filters_rows(tmp_path: Path) -> None:
    """Rows are filtered with where before counting."""
    res = frequencies(
        _table(tmp_path), ["sex"], where=["tumour == breast"], output_dir=tmp_path / "out"
    )
    assert res["n"] == 25


def test_writes_next_to_the_table_and_refuses_id_columns(tmp_path: Path) -> None:
    """Results may go next to the table, as for every other tool; an id column is not listed."""
    path = _table(tmp_path)
    beside = frequencies(path, ["tumour"], output_dir=path.parent)
    assert Path(beside["csv_path"]).parent == path.parent
    with pytest.raises(ValueError, match="identifies patients"):
        frequencies(path, ["patient_id"], output_dir=tmp_path / "out")
    with pytest.raises(ValueError, match="top"):
        frequencies(path, ["tumour"], top=0, output_dir=tmp_path / "out")
