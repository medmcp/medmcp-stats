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
import xlwt

from medmcp_stats.engine.data import read_table
from medmcp_stats.tools.analysis import compare_groups, describe_table
from medmcp_stats.tools.regression import regress
from medmcp_stats.tools.table_one import table_one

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


@pytest.mark.parametrize(("suffix", "hint"), [(".ods", r"save it as \.xlsx"), (".rar", "extract")])
def test_unsupported_formats_say_what_to_do(tmp_path: Path, suffix: str, hint: str) -> None:
    """OpenDocument and archives are refused with the step that makes them readable."""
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


def test_headerless_numeric_file(tmp_path: Path) -> None:
    """A UCI-style file without a header: columns column_1 ..., no row lost."""
    path = tmp_path / "t.data"
    path.write_text("63.0,1.0,145.0,0\n67.0,1.0,160.0,2\n67.0,0.0,120.0,1\n37.0,1.0,130.0,0\n")
    frame = read_table(path)
    assert list(frame.columns) == ["column_1", "column_2", "column_3", "column_4"]
    assert len(frame) == 4
    assert "No header row" in _notes(frame)


def test_headerless_text_file(tmp_path: Path) -> None:
    """A first row of category values (Ljubljana breast cancer) is data, not names."""
    path = tmp_path / "t.data"
    path.write_text(
        "no-recurrence,30-39,premeno,no\nrecurrence,40-49,premeno,yes\n"
        "no-recurrence,50-59,ge40,no\nrecurrence,30-39,ge40,no\n"
    )
    frame = read_table(path)
    assert len(frame) == 4 and frame.columns[0] == "column_1"


def test_a_header_with_text_is_kept(tmp_path: Path) -> None:
    """An ordinary header is not mistaken for data."""
    path = tmp_path / "t.csv"
    path.write_text("id,group,score\n1,a,3\n2,b,4\n3,a,5\n")
    assert list(read_table(path).columns) == ["id", "group", "score"]


def test_summary_and_footnote_rows_are_left_out(tmp_path: Path) -> None:
    """'Mean' / 'Source: ...' lines after the data are not patients."""
    path = tmp_path / "t.csv"
    path.write_text(
        "id,age,sex\nP1,61,F\nP2,47,M\nP3,55,F\nMean,54.3,\nSource: registry export 2024,,\n"
    )
    frame = read_table(path)
    assert len(frame) == 3
    assert frame["age"].tolist() == [61, 47, 55]
    assert "'Mean'" in _notes(frame)


def test_last_patient_with_empty_cells_is_kept(tmp_path: Path) -> None:
    """A last row with only an id is a patient, not a footnote."""
    path = tmp_path / "t.csv"
    path.write_text("id,age,sex\nP1,61,F\nP2,47,M\nP3,,\n")
    assert len(read_table(path)) == 3


def test_duplicated_rows_are_reported(tmp_path: Path) -> None:
    """Exact copies of a row are kept but named."""
    path = tmp_path / "t.csv"
    path.write_text("id,age\nP1,61\nP2,47\nP1,61\n")
    frame = read_table(path)
    assert len(frame) == 3
    assert "1 row(s) are exact copies" in _notes(frame)


def test_other_sheets_are_named(tmp_path: Path) -> None:
    """A workbook with one sheet per centre: the note says only the first was read."""
    path = tmp_path / "t.xlsx"
    with pd.ExcelWriter(path) as writer:
        SMALL.to_excel(writer, sheet_name="HGJ", index=False)
        SMALL.to_excel(writer, sheet_name="CHUS", index=False)
    frame = read_table(path)
    assert "only the first, 'HGJ'" in _notes(frame) and "CHUS" in _notes(frame)
    assert len(read_table(path, "chus")) == 4  # sheet names match case-insensitively


def test_cover_sheet_first_is_refused(tmp_path: Path) -> None:
    """An info sheet before the data sheet: refused with the sheet names, not read."""
    path = tmp_path / "t.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"Study export": ["Data are on sheet 'Daten'."]}).to_excel(
            writer, sheet_name="Info", index=False
        )
        SMALL.to_excel(writer, sheet_name="Daten", index=False)
    with pytest.raises(ValueError, match="Daten"):
        read_table(path)
    with pytest.raises(ValueError, match="not found"):
        read_table(path, "Data")


def test_limits_next_to_numbers_are_refused(tmp_path: Path, out: Path) -> None:
    """'<60' in a number column: refused by the tests, listed by describe_table.

    Before, the cells were dropped silently (a t-test on the rest) and the mean
    left them out.
    """
    path = tmp_path / "t.csv"
    rows = [(1 + i % 2, "<60" if i == 3 else 70 + i, 50 + i) for i in range(12)]
    path.write_text("sex,karno,age\n" + "".join(f"{s},{k},{a}\n" for s, k, a in rows))
    with pytest.raises(ValueError, match="limits"):
        compare_groups(path, y="karno", x="sex", output_dir=out)
    with pytest.raises(ValueError, match="not in <60"):
        regress(path, outcome="karno", predictors=["age"], output_dir=out)
    row = next(c for c in describe_table(path, output_dir=out)["columns"] if c["column"] == "karno")
    assert row["type"] == "numbers with text values" and "<60: 1" in str(row["levels"])
    assert "mean" not in row


def test_numeric_identifiers_are_not_summarised(tmp_path: Path, out: Path) -> None:
    """Pat-Nr 1001.., an R rownames index and repeated subject ids are identifiers."""
    path = tmp_path / "t.csv"
    path.write_text(
        "rownames,Pat-Nr,subject_id,age\n1,1001,7,60\n2,1002,7,71\n3,1003,9,55\n4,1004,9,48\n"
    )
    by_name = {c["column"]: c for c in describe_table(path, output_dir=out)["columns"]}
    for name in ("rownames", "Pat-Nr", "subject_id"):
        assert by_name[name]["type"] == "identifier (numeric codes)", name
    assert str(by_name["age"]["type"]).startswith("numeric")
    assert table_one(path, output_dir=out)["columns"] == ["age"]


def test_table_one_leaves_out_empty_columns(tmp_path: Path, out: Path) -> None:
    """An all-missing column broke Table 1 with scipy's 'observed has size 0'."""
    path = tmp_path / "t.csv"
    path.write_text("arm,age,biomarker\nA,60,\nB,71,\nA,55,\nB,48,\nA,66,\n")
    result = table_one(path, groupby="arm", output_dir=out)
    assert "biomarker" not in result["columns"]
    assert "no values at all" in " ".join(result["notes"])
    with pytest.raises(ValueError, match="no values at all"):
        table_one(path, groupby="arm", columns=["age", "biomarker"], output_dir=out)


def _write_xls(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    """A legacy Excel 97-2003 workbook (pandas no longer writes .xls)."""
    book = xlwt.Workbook()
    for name, frame in sheets.items():
        sheet = book.add_sheet(name)
        for j, column in enumerate(frame.columns):
            sheet.write(0, j, str(column))
        for i, row in enumerate(frame.itertuples(index=False), start=1):
            for j, value in enumerate(row):
                sheet.write(i, j, value.item() if hasattr(value, "item") else value)
    book.save(str(path))


def test_legacy_xls(tmp_path: Path, out: Path) -> None:
    """A legacy .xls reads like an .xlsx, and describe_table works on it."""
    path = tmp_path / "demographics.xls"
    _write_xls(path, {"Sheet1": SMALL})
    frame = read_table(path)
    assert list(frame.columns) == list(SMALL.columns)
    assert frame["age"].tolist() == SMALL["age"].tolist()
    assert frame["sex"].tolist() == SMALL["sex"].tolist()
    by_name = {c["column"]: c for c in describe_table(path, output_dir=out)["columns"]}
    assert str(by_name["age"]["type"]).startswith("numeric")


def test_legacy_xls_sheets(tmp_path: Path) -> None:
    """Several sheets in an .xls: same rules as .xlsx (first read and named, sheet=)."""
    path = tmp_path / "t.xls"
    _write_xls(path, {"HGJ": SMALL, "CHUS": SMALL.head(2)})
    assert "only the first, 'HGJ'" in _notes(read_table(path))
    assert len(read_table(path, "chus")) == 2
    with pytest.raises(ValueError, match="not found"):
        read_table(path, "Data")
    cover = tmp_path / "cover.xls"
    _write_xls(cover, {"Info": pd.DataFrame({"Study export": ["see 'Daten'"]}), "Daten": SMALL})
    with pytest.raises(ValueError, match="Daten"):
        read_table(cover)


def test_xls_holding_html_is_read(tmp_path: Path) -> None:
    """An HTML page saved as .xls (a web-system export) is read as its table."""
    path = tmp_path / "export.xls"
    path.write_text(
        "<html><head><meta charset='utf-8'></head><body><table>"
        "<tr><th>patient</th><th>age</th></tr>"
        "<tr><td>P1</td><td>61.5</td></tr><tr><td>P2</td><td>47</td></tr>"
        "</table></body></html>",
        encoding="utf-8",
    )
    frame = read_table(path)
    assert list(frame.columns) == ["patient", "age"]
    assert frame["age"].tolist() == [61.5, 47.0]
    assert "HTML page" in _notes(frame)


def test_xls_holding_csv_is_read(tmp_path: Path) -> None:
    """A semicolon CSV saved as .xls is read as text, with a note."""
    path = tmp_path / "export.xls"
    SMALL.to_csv(path, index=False, sep=";", decimal=",")
    frame = read_table(path)
    assert frame["age"].tolist() == SMALL["age"].tolist()
    assert "text table with an Excel name" in _notes(frame)


def test_xlsx_named_xls_is_read(tmp_path: Path) -> None:
    """An .xlsx workbook renamed to .xls is read by its content."""
    path = tmp_path / "t.xls"
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        SMALL.to_excel(writer, index=False)
    frame = read_table(path)
    assert frame.shape == SMALL.shape
    assert "is a .xlsx workbook" in _notes(frame)


@pytest.mark.parametrize(
    ("content", "match"),
    [
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\x00" * 504, "damaged or truncated"),
        (
            b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
            + b"\x00" * 504
            + "EncryptedPackage".encode("utf-16-le"),
            "password-protected",
        ),
        (b"PK\x03\x04" + b"\x00" * 100, "damaged or truncated"),
        (b"\x00\x01\x02\x03binary", "not an Excel workbook"),
        (
            b'<?xml version="1.0"?><Workbook xmlns="urn:schemas-microsoft-com:office:spreadsheet">',
            "SpreadsheetML",
        ),
        (b"", "is empty"),
    ],
    ids=["corrupt-ole2", "encrypted", "corrupt-zip", "binary", "spreadsheetml", "empty"],
)
def test_unreadable_xls_says_why(tmp_path: Path, content: bytes, match: str) -> None:
    """Corrupt, encrypted or non-workbook .xls files get a specific message, no traceback."""
    path = tmp_path / "t.xls"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=match):
        read_table(path)


def test_truncated_xls_says_why(tmp_path: Path) -> None:
    """An .xls cut off mid-download is refused as damaged."""
    path = tmp_path / "t.xls"
    _write_xls(path, {"Sheet1": SMALL})
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="damaged or truncated"):
        read_table(path)
