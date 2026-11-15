"""Reading real-world exports: encodings, delimiters, damaged files, other formats.

Each case is a failure seen on an open dataset (tables-batch1), rebuilt as a tiny
synthetic fixture.
"""

from __future__ import annotations

import gzip
import io
import zipfile
from pathlib import Path
from typing import Literal

import pandas as pd
import pyreadstat
import pytest

from medmcp_stats.engine.data import read_table

SMALL = pd.DataFrame(
    {
        "patient": ["P1", "P2", "P3", "P4"],
        "age": [61.5, 47.0, 55.25, 70.0],
        "sex": ["männlich", "weiblich", "weiblich", "männlich"],
        "status": [1, 2, 2, 1],
    }
)


def _notes(frame: pd.DataFrame) -> str:
    return " ".join(frame.attrs["read_notes"])


def test_windows_1252_csv(tmp_path: Path) -> None:
    """A German Excel export (cp1252, ';', decimal commas) reads, with a note."""
    path = tmp_path / "t.csv"
    path.write_bytes(SMALL.to_csv(index=False, sep=";", decimal=",").encode("cp1252"))
    frame = read_table(path)
    assert frame["sex"].tolist() == SMALL["sex"].tolist()
    assert frame["age"].tolist() == SMALL["age"].tolist()
    assert "Windows-1252" in _notes(frame)


def test_utf16_unicode_text(tmp_path: Path) -> None:
    """Excel's 'Unicode text' (UTF-16 with BOM, tabs) reads."""
    path = tmp_path / "t.txt"
    path.write_bytes(SMALL.to_csv(index=False, sep="\t").encode("utf-16"))
    frame = read_table(path)
    assert list(frame.columns) == list(SMALL.columns)
    assert "UTF-16" in _notes(frame)


def test_gzip_csv(tmp_path: Path) -> None:
    """name.csv.gz is decompressed."""
    path = tmp_path / "t.csv.gz"
    path.write_bytes(gzip.compress(SMALL.to_csv(index=False).encode()))
    assert read_table(path).shape == SMALL.shape


def test_title_lines_above_a_comma_header(tmp_path: Path) -> None:
    """A title line with spaces does not make the reader split on spaces."""
    path = tmp_path / "t.csv"
    path.write_text("Lung cancer data - export 2024\n\n" + SMALL.to_csv(index=False))
    frame = read_table(path)
    assert list(frame.columns) == list(SMALL.columns)
    assert len(frame) == 4


def test_tsv_with_semicolons(tmp_path: Path) -> None:
    """A .tsv that is really ';'-separated is read as such, and the note says so."""
    path = tmp_path / "t.tsv"
    path.write_text(SMALL.to_csv(index=False, sep=";"))
    frame = read_table(path)
    assert list(frame.columns) == list(SMALL.columns)
    assert "named .tsv" in _notes(frame)


def test_truncated_file_is_flagged(tmp_path: Path) -> None:
    """A last row cut short without a final line break is reported."""
    path = tmp_path / "t.csv"
    path.write_text(SMALL.to_csv(index=False)[:-6])
    frame = read_table(path)
    assert len(frame) == 4
    assert "truncated" in _notes(frame)


def test_uci_data_suffix(tmp_path: Path) -> None:
    """.data files (UCI repository CSVs) are read as delimited text."""
    path = tmp_path / "t.data"
    path.write_text(SMALL.to_csv(index=False))
    assert read_table(path).shape == SMALL.shape


def test_zip_named_csv_is_refused_clearly(tmp_path: Path) -> None:
    """An archive with a .csv name gets a message, not a decoding error."""
    path = tmp_path / "t.csv"
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("t.csv", "a,b\n1,2\n")
    path.write_bytes(buffer.getvalue())
    with pytest.raises(ValueError, match="zip archive"):
        read_table(path)


@pytest.mark.parametrize(("suffix", "hint"), [(".xls", r"save it as \.xlsx"), (".rar", "extract")])
def test_unsupported_formats_say_what_to_do(tmp_path: Path, suffix: str, hint: str) -> None:
    """Legacy Excel and archives are refused with the step that makes them readable."""
    path = tmp_path / f"t{suffix}"
    path.write_bytes(b"x")
    with pytest.raises(ValueError, match=hint):
        read_table(path)


def test_stata_file(tmp_path: Path) -> None:
    """A Stata .dta file reads with its column names."""
    path = tmp_path / "t.dta"
    SMALL.drop(columns="sex").to_stata(path, write_index=False)
    frame = read_table(path)
    assert list(frame.columns) == ["patient", "age", "status"]
    assert frame["age"].tolist() == SMALL["age"].tolist()


def test_spss_value_labels(tmp_path: Path) -> None:
    """SPSS value labels are applied: codes show as their labels."""
    path = tmp_path / "t.sav"
    data = SMALL.drop(columns="sex").assign(status=SMALL["status"].astype(float))
    labels = {"status": {1.0: "alive", 2.0: "dead"}}
    pyreadstat.write_sav(data, str(path), variable_value_labels=labels)  # pyright: ignore[reportArgumentType]
    frame = read_table(path)
    assert frame["status"].tolist() == ["alive", "dead", "dead", "alive"]
    assert "value labels" in _notes(frame)


@pytest.mark.parametrize("version", [5, 8])
def test_sas_transport_file(tmp_path: Path, version: Literal[5, 8]) -> None:
    """SAS transport (.xpt) files, version 5 as NHANES ships them and version 8, read."""
    path = tmp_path / "t.xpt"
    data = SMALL.drop(columns="sex").assign(status=SMALL["status"].astype(float))
    pyreadstat.write_xport(data, str(path), file_format_version=version)  # pyright: ignore[reportArgumentType]
    frame = read_table(path)
    assert frame["age"].tolist() == SMALL["age"].tolist()
