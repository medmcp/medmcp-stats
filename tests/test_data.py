"""Reading tables, filtering rows, resolving columns, reshaping."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from medmcp_stats.engine.data import (
    apply_where,
    long_format,
    output_file,
    read_table,
    resolve_column,
)

FRAME = pd.DataFrame(
    {
        "sex": ["F", "M", "F", "M"],
        "age": [30.0, 45.0, 52.0, 61.0],
        "Disease subtype": ["RRMS", "SPMS", "PPMS", "RRMS"],
        "edss": [1, 3, 4, 2],
    }
)


@pytest.mark.parametrize("suffix", [".csv", ".tsv", ".xlsx"])
def test_reads_common_formats(tmp_path: Path, suffix: str) -> None:
    """CSV, TSV and Excel load to the same table."""
    path = tmp_path / f"t{suffix}"
    if suffix == ".xlsx":
        FRAME.to_excel(path, index=False)
    else:
        FRAME.to_csv(path, index=False, sep="\t" if suffix == ".tsv" else ",")
    assert read_table(path).shape == FRAME.shape


def test_semicolon_csv_is_sniffed(tmp_path: Path) -> None:
    """European exports with ';' separators load without options."""
    path = tmp_path / "eu.csv"
    FRAME.to_csv(path, index=False, sep=";")
    assert list(read_table(path).columns) == list(FRAME.columns)


def test_unsupported_format(tmp_path: Path) -> None:
    """An unknown extension fails with the supported list."""
    path = tmp_path / "t.parquet"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match="unsupported"):
        read_table(path)


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        (["sex == F"], 2),
        (["sex = F"], 2),
        (["age >= 45"], 3),
        (["age < 45", "sex == F"], 1),
        (["`Disease subtype` in RRMS, PPMS"], 3),
        (["Disease subtype not in RRMS"], 2),
        (["edss != 3"], 3),
        (["SEX == M"], 2),
    ],
)
def test_where(where: list[str], expected: int) -> None:
    """Filters are parsed (not evaluated) and combined with AND."""
    assert len(apply_where(FRAME, where)) == expected


@pytest.mark.parametrize(
    ("where", "error"),
    [
        (["__import__('os')"], ValueError),
        (["nonexistent == 1"], KeyError),
        (["sex > F"], ValueError),
        (["age > 1000"], ValueError),
    ],
)
def test_bad_where(where: list[str], error: type[Exception]) -> None:
    """Code, unknown columns, nonsense comparisons and empty results are rejected."""
    with pytest.raises(error):
        apply_where(FRAME, where)


def test_resolve_column_is_case_insensitive() -> None:
    """``EDSS`` finds ``edss``; a typo lists the real columns."""
    assert resolve_column(FRAME, "EDSS") == "edss"
    with pytest.raises(KeyError, match="available columns"):
        resolve_column(FRAME, "edds")


def test_wide_columns_become_groups() -> None:
    """Several y columns are stacked with the column name as group, row as subject."""
    wide = pd.DataFrame({"baseline": [1.0, 2.0], "month_12": [1.5, 2.5]})
    long, y, x, sub = long_format(wide, y=["baseline", "month_12"], x=None)
    assert (y, x, sub) == ("value", "variable", "__row__")
    assert sorted(long["variable"].unique()) == ["baseline", "month_12"]
    assert len(long) == 4


def test_output_file_stays_in_directory(tmp_path: Path) -> None:
    """A path-like filename cannot write outside the output directory."""
    path = output_file(tmp_path, "../../etc/evil", "x", ".csv")
    assert path.parent == tmp_path
    assert path.name == "evil.csv"
