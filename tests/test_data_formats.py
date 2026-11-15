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


def test_unknown_labels_in_a_number_column_are_missing(tmp_path: Path) -> None:
    """'Not Available' / 'Not Collected' in a number column: numeric, those cells missing.

    Seen on UPENN-GBM (KPS) and NSCLC Radiogenomics (weight); the note names them.
    """
    path = tmp_path / "t.csv"
    path.write_text("id,KPS,weight\n1,90,Not Collected\n2,Not Available,180.5\n3,70,160\n")
    frame = read_table(path)
    assert frame["KPS"].tolist()[0] == 90 and frame["KPS"].isna().sum() == 1
    assert frame["weight"].dtype.kind == "f" and frame["weight"].isna().sum() == 1
    assert "'Not Available' x1" in _notes(frame)


def test_minus_next_to_plus_is_a_result(tmp_path: Path) -> None:
    """HPV status '+'/'-' (Head-Neck-PET-CT): '-' is negative, not an empty cell."""
    path = tmp_path / "t.csv"
    path.write_text("id,HPV\n1,+\n2,-\n3,\n4,-\n")
    frame = read_table(path)
    assert frame["HPV"].tolist()[:2] == ["+", "-"]
    assert frame["HPV"].isna().sum() == 1
    plain = tmp_path / "plain.csv"
    plain.write_text("id,x\n1,3\n2,-\n")
    assert read_table(plain)["x"].isna().sum() == 1  # without '+' it is still missing


def test_same_unit_in_every_cell(tmp_path: Path) -> None:
    """'74 y' / '12 kg' read as numbers; '<60' is not a unit and stays text."""
    path = tmp_path / "t.csv"
    path.write_text("age,loss,karno\n74 y,12 kg,90\n68 y,,<60\n56 y,3 kg,80\n")
    frame = read_table(path)
    assert frame["age"].tolist() == [74, 68, 56]
    assert frame["loss"].isna().sum() == 1
    assert frame["karno"].dtype == object
    assert "age (y)" in _notes(frame)


def test_mixed_units_stay_text(tmp_path: Path) -> None:
    """Different units in one column are not silently mixed."""
    path = tmp_path / "t.csv"
    path.write_text("id,weight\n1,70 kg\n2,150 lb\n")
    assert read_table(path)["weight"].dtype == object


def test_zero_padded_codes_keep_their_zeros(tmp_path: Path) -> None:
    """MRN 0012345 stays text; plain integers stay numbers."""
    path = tmp_path / "t.csv"
    path.write_text("MRN,ecog\n0012345,0\n4512345,1\n0099999,2\n")
    frame = read_table(path)
    assert frame["MRN"].tolist()[0] == "0012345"
    assert frame["ecog"].dtype.kind in "if"


def test_thousands_separators_with_decimal_commas(tmp_path: Path) -> None:
    """1.175,0 is 1175 in a decimal-comma column."""
    path = tmp_path / "t.csv"
    path.write_text("id;kcal\n1;1.175,0\n2;850,5\n3;2.600,0\n")
    assert read_table(path)["kcal"].tolist() == [1175.0, 850.5, 2600.0]


def test_mixed_decimal_separators_are_not_guessed(tmp_path: Path) -> None:
    """28,09 next to 3.5 is ambiguous: kept as text with a note, not half NaN."""
    path = tmp_path / "t.csv"
    path.write_text("id;x\n1;28,09\n2;3.5\n")
    frame = read_table(path)
    assert frame["x"].tolist() == ["28,09", "3.5"]
    assert "mixed" in _notes(frame)
