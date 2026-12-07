"""Reading tables, resolving column names, filtering rows, and shaping data.

Every tool takes a path to a table in the workspace (CSV, TSV, Excel, Stata,
SPSS or SAS) rather than an intermediate format, so a spreadsheet a clinician
already has can be analysed directly.
"""

from __future__ import annotations

import contextlib
import csv
import difflib
import functools
import gzip
import inspect
import io
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import ParamSpec, TypeVar, cast

import numpy as np
import pandas as pd

from medmcp_stats import _outputs

#: This stack's name in MedMCP's file convention: results go to ``results/medmcp/stats/``.
STACK = "stats"

# Delimited text; .data and .dat are what UCI-style repositories call their CSVs.
TEXT_SUFFIXES = (".csv", ".tsv", ".txt", ".tab", ".data", ".dat")
# Statistics-package files, read with pandas and pyreadstat; value labels applied.
STATS_SUFFIXES = (".dta", ".sav", ".zsav", ".xpt", ".sas7bdat")
# Excel workbooks: .xlsx/.xlsm with openpyxl, legacy 97-2003 .xls with xlrd.
EXCEL_SUFFIXES = (".xlsx", ".xlsm", ".xls")
SUPPORTED_SUFFIXES = (*TEXT_SUFFIXES, *EXCEL_SUFFIXES, *STATS_SUFFIXES, ".csv.gz", ".tsv.gz")
_UNSUPPORTED_HINTS = {
    ".ods": " (OpenDocument); save it as .xlsx or .csv",
    ".zip": " (an archive); extract it and pass the table inside",
    ".rar": " (an archive); extract it and pass the table inside",
    ".7z": " (an archive); extract it and pass the table inside",
    ".gz": " (compressed); only compressed .csv/.tsv (name.csv.gz) are read",
    ".arff": " (Weka ARFF); convert it to .csv first",
}

# Row filters are parsed, never evaluated: `pandas.query` runs expressions, and a
# filter string reaches here from the model.
_COMPARE_OPS = ("==", "!=", "<=", ">=", "<", ">", "=")
_TEXT_OPS = ("startswith", "endswith", "contains", "matches")
_WORD_OPS = (
    "in",
    *_TEXT_OPS,
    *(f"i{op}" for op in _TEXT_OPS),
    "regex",
    "iregex",
)
# What the error messages list as valid.
WHERE_OPERATORS = (
    "== (or =), !=, <, <=, >, >= (numbers; == and != also text); "
    "in / not in (comma-separated list); "
    "startswith, endswith, contains, matches (regular expression, also 'regex'), "
    "each also as 'not <op>' and case-insensitive with an i prefix "
    "(istartswith, icontains, imatches); "
    "is missing / is not missing"
)
_OP_FIND = re.compile(
    r"\s*(?:==|!=|<=|>=|<|>|=)\s*"
    r"|\s+(?:not\s+)?(?:" + "|".join(sorted(_WORD_OPS, key=len, reverse=True)) + r")\s+",
    re.IGNORECASE,
)
_MISSING_RE = re.compile(
    r"^\s*(?P<col>.+?)\s+is\s+(?P<neg>not\s+)?(?:missing|empty|null)\s*$", re.I
)
_UNKNOWN_OP_RE = re.compile(r"^\s*(?P<col>`[^`]+`|\S+)\s+(?P<op>[A-Za-z_~!=<>]+)\s+\S")
# A filter keeping fewer than this share of the rows is asked about, not trusted.
FEW_ROWS_KEPT = 0.25


# Cells that mean "no value" in exported clinical tables, beyond pandas' own
# list, which is not used: it also turns "None" into a missing value, and "None"
# is a real answer (no medication, no relapse). The empty cell is missing too.
MISSING_TOKENS = frozenset(
    {
        "na",
        "n.a.",
        "n.a",
        "nan",
        "n/a",
        "#n/a",
        "null",
        "-",
        "--",
        "\u2013",
        "\u2014",
        ".",
        "?",
        "missing",
        # Excel error values that reach a CSV as text.
        "#div/0!",
        "#value!",
        "#ref!",
        "#num!",
        "#name?",
        "#null!",
    }
)
_NUM_DOT = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_NUM_COMMA = re.compile(r"^[+-]?\d+,\d+$")
# European thousands separators: 1.175,5 (with a decimal comma) or 1.175 (without).
_NUM_THOUSANDS_COMMA = re.compile(r"^[+-]?\d{1,3}(\.\d{3})+,\d+$")
_NUM_THOUSANDS = re.compile(r"^[+-]?\d{1,3}(\.\d{3})+$")
# A number followed by one unit: "74 y", "12 kg", "5.2 mmol/L". Not "<5" or ">90".
_NUM_UNIT = re.compile(r"^([+-]?\d+(?:[.,]\d+)?)\s*([^\d\s<>=\u2264\u2265.,;:+-][^\d\s]*)$")
_ZERO_PADDED = re.compile(r"^0\d+$")
_HEADER_SCAN_ROWS = 10


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return isinstance(value, str) and (
        not value.strip() or value.strip().casefold() in MISSING_TOKENS
    )


def _is_number(value: object) -> bool:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        return True
    if not isinstance(value, str):
        return False
    text = value.strip()
    return bool(_NUM_DOT.match(text) or _NUM_COMMA.match(text) or _NUM_THOUSANDS_COMMA.match(text))


# Leading bytes of files that are not text tables.
_MAGIC = {
    b"PK\x03\x04": "a zip archive",
    b"\xd0\xcf\x11\xe0": "a legacy Office file (Excel 97-2003 .xls or similar)",
    b"%PDF": "a PDF document",
    b"Rar!": "a RAR archive",
    b"7z\xbc\xaf": "a 7-Zip archive",
    b"\x89PNG": "a PNG image",
}
_DELIMITERS = (",", ";", "\t", "|")
_DELIMITER_NAMES = {",": "','", ";": "';'", "\t": "tab", "|": "'|'"}
_SNIFF_LINES = 200


def _decode(data: bytes, name: str) -> tuple[str, list[str]]:
    """Bytes of a text table as text; UTF-16 and Windows-1252 exports are recognised."""
    head = data[:4096]
    for magic, what in _MAGIC.items():
        if head.startswith(magic):
            raise ValueError(
                f"{name} is {what}, not a text table. Extract or convert it first (save "
                "as .csv or .xlsx), then pass that file."
            )
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16"), ["The file is UTF-16 text (an Excel 'Unicode text' export)."]
    if b"\x00" in head:
        raise ValueError(f"{name} holds binary data, not a text table; export it as .csv or .xlsx")
    try:
        return data.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        pass
    try:
        text = data.decode("cp1252")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    return text, [
        "The file is not UTF-8; it was read as Windows-1252 (Western European), the "
        "usual encoding of Excel CSV exports. Check that accented letters look right."
    ]


def _pick_delimiter(text: str, preferred: str | None) -> str:
    """The delimiter that splits most lines into the same number of fields.

    Title lines above the header (one field) do not decide it, unlike a sniffer
    that looks at the first lines only.
    """
    sample = [ln for ln in text.splitlines()[:_SNIFF_LINES] if ln.strip()]
    best, best_score = preferred or ",", (0, 0)
    for delim in _DELIMITERS:
        widths = [len(r) for r in csv.reader(io.StringIO("\n".join(sample)), delimiter=delim)]
        counts = Counter(w for w in widths if w > 1)
        if not counts:
            continue
        width, lines = counts.most_common(1)[0]
        score = (lines + (1 if delim == preferred else 0), width)
        if score > best_score:
            best, best_score = delim, score
    return best


def _read_text(p: Path, suffix: str) -> tuple[pd.DataFrame, list[str]]:
    data = p.read_bytes()
    notes: list[str] = []
    if data[:2] == b"\x1f\x8b":
        data = gzip.decompress(data)
        notes.append("The file is gzip-compressed; it was decompressed for reading.")
    text, enc_notes = _decode(data, p.name)
    notes += enc_notes
    delim = _pick_delimiter(text, "\t" if suffix == ".tsv" else None)
    if suffix == ".tsv" and delim != "\t":
        notes.append(
            f"The file is named .tsv but its columns are separated by "
            f"{_DELIMITER_NAMES[delim]}; it was read that way."
        )
    widths = [len(r) for r in csv.reader(io.StringIO(text), delimiter=delim)]
    while widths and widths[-1] == 0:
        widths.pop()
    if not widths:
        return pd.DataFrame(), notes
    common = Counter(w for w in widths if w > 1)
    usual = common.most_common(1)[0][0] if common else 1
    if not text.endswith(("\n", "\r")) and 1 < widths[-1] < usual:
        notes.append(
            f"The last row has {widths[-1]} of {usual} fields and the file does not end "
            "with a line break: the file looks truncated (an interrupted download or "
            "copy). The incomplete last row was kept; check against the source."
        )
    # pandas' C parser for speed; naming every column lets rows of any width in.
    raw = pd.read_csv(
        io.StringIO(text),
        sep=delim,
        header=None,
        names=list(range(max(widths))),
        dtype=str,
        keep_default_na=False,
        skip_blank_lines=False,
        quoting=csv.QUOTE_MINIMAL,
    )
    return raw, notes


_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_ZIP_MAGIC = b"PK\x03\x04"
# The stream an OLE2 container holds when it is a password-protected .xlsx/.docx.
_ENCRYPTED_PACKAGE = "EncryptedPackage".encode("utf-16-le")
_EXCEL_ENGINES = {"xlsx": "openpyxl", "xls": "xlrd"}
_ENCRYPTED = (
    "{name} is password-protected (encrypted), so it cannot be read. Open it in Excel "
    "or LibreOffice with the password, save an unprotected copy (.xlsx or .csv), and "
    "pass that file."
)
_EXCEL_KIND_NAMES = {"xlsx": ".xlsx workbook", "xls": "legacy Excel 97-2003 (.xls) workbook"}


def _excel_kind(p: Path) -> str:
    """What a file with an Excel name holds, judged from its bytes, not its name.

    Exports from hospital and web systems often save an HTML page or a CSV under
    an ``.xls`` name, and a password-protected workbook is an OLE2 container
    whatever its extension.

    Returns:
        ``xlsx``, ``xls``, ``encrypted``, ``html``, ``spreadsheetml`` (Excel 2003
        XML), ``text``, ``empty`` or ``unknown``.
    """
    with p.open("rb") as handle:
        head = handle.read(8192)
    if head.startswith(_ZIP_MAGIC):
        return "xlsx"
    if head.startswith(_OLE2_MAGIC):
        return "encrypted" if _ENCRYPTED_PACKAGE in p.read_bytes() else "xls"
    if not head.strip():
        return "empty"
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = head.decode("utf-16", errors="ignore")
    elif b"\x00" in head:
        return "unknown"
    else:
        text = head.decode("utf-8", errors="ignore")
    start = text.lstrip("\ufeff \t\r\n").lower()
    if start.startswith("<"):
        if "urn:schemas-microsoft-com:office:spreadsheet" in start:
            return "spreadsheetml"
        return "html" if b"<table" in p.read_bytes().lower() else "unknown"
    return "text"


def _cells(frame: pd.DataFrame) -> pd.DataFrame:
    """A parsed HTML table as raw cells, its header row(s) back in the first row(s)."""
    if isinstance(frame.columns, pd.RangeIndex):
        return frame.astype(object)
    levels = (
        [list(map(str, frame.columns.get_level_values(i))) for i in range(frame.columns.nlevels)]
        if isinstance(frame.columns, pd.MultiIndex)
        else [list(map(str, frame.columns))]
    )
    body = frame.astype(object).where(frame.notna(), "").to_numpy().tolist()
    return pd.DataFrame([*levels, *body], dtype=object)


def _read_html_table(p: Path) -> tuple[pd.DataFrame, list[str]]:
    """The first table of an HTML page saved with an Excel name."""
    try:
        tables = pd.read_html(p, header=None, keep_default_na=False)
    except Exception as exc:  # lxml/pandas parse errors have no common base class
        raise ValueError(
            f"{p.name} has an Excel name but holds an HTML page whose table could not be "
            f"read ({exc}); open it in Excel or LibreOffice and save it as .xlsx or .csv"
        ) from exc
    raws = [_cells(t) for t in tables]
    filled = [r.map(lambda v: not _is_missing(v)).to_numpy(dtype=bool) for r in raws]
    usable = [
        i
        for i, f in enumerate(filled)
        if int(f.any(axis=0).sum()) >= 2 and int(f.any(axis=1).sum()) >= 2
    ]
    pick = usable[0] if usable else 0
    note = (
        f"{p.name} is not an Excel workbook but an HTML page with an Excel name (a "
        "common export from web and hospital systems); its table was read."
    )
    if len(tables) > 1:
        note += f" The page has {len(tables)} tables; table {pick + 1} was read."
    return raws[pick], [note]


def _unreadable_workbook(p: Path, kind: str, exc: Exception) -> ValueError:
    """The message for a workbook that pandas could not open or parse."""
    reason = str(exc).strip() or type(exc).__name__
    if "encrypted" in reason.lower():
        return ValueError(_ENCRYPTED.format(name=p.name))
    return ValueError(
        f"{p.name} looks like a {_EXCEL_KIND_NAMES[kind]} but could not be read "
        f"({reason}); the file may be damaged or truncated. Re-export or re-download "
        "it, or open it in Excel or LibreOffice and save it as .xlsx or .csv."
    )


def _read_excel(p: Path, sheet: str | None) -> tuple[pd.DataFrame, list[str]]:
    """One sheet as raw cells; other sheets are named, never silently ignored.

    The workbook format is taken from the file's bytes: an ``.xls`` that is
    really an ``.xlsx``, an HTML page or a CSV is read as what it is, and an
    encrypted, damaged or unreadable file is refused with what to do.
    """
    kind = _excel_kind(p)
    suffix = p.suffix.lower()
    if kind == "encrypted":
        raise ValueError(_ENCRYPTED.format(name=p.name))
    if kind == "spreadsheetml":
        raise ValueError(
            f"{p.name} is an Excel 2003 XML spreadsheet (SpreadsheetML), not a binary "
            "workbook; open it in Excel or LibreOffice and save it as .xlsx or .csv"
        )
    if kind == "empty":
        raise ValueError(f"{p.name} is empty (0 bytes or only blank space)")
    if kind == "unknown":
        raise ValueError(
            f"{p.name} has an Excel name but is not an Excel workbook (nor an HTML or text "
            "table); the file may be damaged or truncated. Re-export or re-download it, "
            "or save it as .xlsx or .csv."
        )
    if kind == "html":
        return _read_html_table(p)
    if kind == "text":
        raw, notes = _read_text(p, ".csv")
        return raw, [
            f"{p.name} is not an Excel workbook but a text table with an Excel name (a "
            "common export); it was read as delimited text.",
            *notes,
        ]
    notes: list[str] = []
    expected = "xls" if suffix == ".xls" else "xlsx"
    if kind != expected:
        notes.append(
            f"{p.name} is named {suffix} but is a {_EXCEL_KIND_NAMES[kind]}; it was read as one."
        )
    try:
        book = pd.ExcelFile(p, engine=_EXCEL_ENGINES[kind])
    except Exception as exc:  # xlrd, openpyxl and zipfile errors share no base class
        raise _unreadable_workbook(p, kind, exc) from exc
    with book:
        sheets = [str(s) for s in book.sheet_names]
        name: str | int = 0
        if sheet is not None:
            match = [s for s in sheets if s == sheet] or [
                s for s in sheets if s.casefold() == sheet.strip().casefold()
            ]
            if not match:
                raise ValueError(f"sheet {sheet!r} not found in {p.name}; its sheets: {sheets}")
            name = match[0]
        try:
            raw = pd.read_excel(book, sheet_name=name, header=None, keep_default_na=False)
        except Exception as exc:  # a damaged sheet inside a readable workbook
            raise _unreadable_workbook(p, kind, exc) from exc
    if sheet is not None or len(sheets) == 1:
        return raw, notes
    filled = raw.map(lambda v: not _is_missing(v)).to_numpy(dtype=bool)
    if int(filled.any(axis=0).sum()) < 2 or int(filled.any(axis=1).sum()) < 2:
        raise ValueError(
            f"the first sheet of {p.name}, {sheets[0]!r}, holds no table (a note or a "
            f"cover page); the workbook's sheets: {sheets}. Pass sheet='<name>' to read "
            "the one with the data."
        )
    return raw, [
        *notes,
        f"The workbook has {len(sheets)} sheets ({', '.join(sheets)}); only the first, "
        f"{sheets[0]!r}, was read. Pass sheet='<name>' for another; sheets are not combined.",
    ]


def _read_stats_file(p: Path, suffix: str) -> tuple[pd.DataFrame, list[str]]:
    """A Stata, SPSS or SAS file as raw cells, its column names in the first row."""
    if suffix == ".dta":
        frame = cast("pd.DataFrame", pd.read_stata(p, convert_categoricals=True))
        what = "Stata"
    elif suffix in (".sav", ".zsav"):
        frame = pd.read_spss(p, convert_categoricals=True)
        what = "SPSS"
    else:
        # pyreadstat reads SAS transport versions 5 and 8 (pandas only 5).
        import pyreadstat

        reader = pyreadstat.read_xport if suffix == ".xpt" else pyreadstat.read_sas7bdat
        frame = cast("pd.DataFrame", reader(str(p))[0])
        what = "SAS"
    values = frame.astype(object).where(frame.notna(), None)
    raw = pd.DataFrame([list(map(str, frame.columns)), *values.to_numpy().tolist()], dtype=object)
    raw.attrs["typed"] = True
    note = f"Read as {'an' if what == 'SPSS' else 'a'} {what} file"
    if what != "SAS":
        note += "; value labels were applied (codes show as their labels)"
    return raw, [note + "."]


def _read_raw(p: Path, sheet: str | None) -> tuple[pd.DataFrame, list[str]]:
    """Every cell as read, no header, nothing converted yet, and notes on the reading."""
    suffixes = [s.lower() for s in p.suffixes]
    suffix = p.suffix.lower()
    if suffix == ".gz" and len(suffixes) > 1 and suffixes[-2] in TEXT_SUFFIXES:
        suffix = suffixes[-2]
    if suffix in EXCEL_SUFFIXES:
        return _read_excel(p, sheet)
    if suffix in TEXT_SUFFIXES:
        return _read_text(p, suffix)
    if suffix in STATS_SUFFIXES:
        return _read_stats_file(p, suffix)
    hint = _UNSUPPORTED_HINTS.get(suffix, "")
    raise ValueError(
        f"unsupported table format {suffix!r}{hint}; use one of {', '.join(SUPPORTED_SUFFIXES)}"
    )


def _find_header(raw: pd.DataFrame) -> int | None:
    """Index of the header row, None when no row looks like one.

    The first row, among the first few, that labels most of the columns with
    text. Rows above it are titles or group labels.
    """
    filled = [
        [not _is_missing(v) for v in raw.iloc[i]] for i in range(min(_HEADER_SCAN_ROWS, len(raw)))
    ]
    widest = max((sum(f) for f in filled), default=0)
    for i, f in enumerate(filled):
        cells = [v for v, ok in zip(raw.iloc[i], f, strict=True) if ok]
        if sum(f) >= 0.6 * widest and cells and not any(_is_number(v) for v in cells):
            return i
    return None


def _first_row_is_data(raw: pd.DataFrame, header: int | None) -> bool:
    """Whether the table has no header row at all (UCI .data files).

    With no text-only row, the first row is data when its cells are numbers
    where the rows below hold numbers. With a text-only first row, it is data
    when most of its cells occur again further down their column ('no',
    'premeno'): a column name does not repeat as a value.
    """
    if len(raw) < 3:
        return False
    first = raw.iloc[0]
    below = raw.iloc[1:51]
    if header is None:
        cols = [j for j, v in enumerate(first) if not _is_missing(v)]
        if not any(_is_number(first.iloc[j]) for j in cols):
            return False
        same = 0
        for j in cols:
            rest = [x for x in below.iloc[:, j] if not _is_missing(x)]
            numeric_below = bool(rest) and sum(map(_is_number, rest)) > len(rest) / 2
            same += _is_number(first.iloc[j]) == numeric_below
        return same >= 0.8 * len(cols)
    if header != 0:
        return False
    cells = [(j, str(v).strip()) for j, v in enumerate(first) if not _is_missing(v)]
    repeated = sum(
        1 for j, v in cells if v in {str(x).strip() for x in raw.iloc[1:, j] if not _is_missing(x)}
    )
    return repeated >= 2 and repeated >= 0.5 * len(cells)


# Labels in the first column of rows below the data: summaries and footnotes.
_FOOTER = re.compile(
    r"^\s*(mean|means|average|median|sd|s\.d\.|std|standard deviation|total|totals|sum|"
    r"summe|gesamt|mittelwert|source|sources|note|notes|quelle|anmerkung|legend|footnote)\b"
    r"|^\s*\*",
    re.IGNORECASE,
)


def _footer_rows(body: pd.DataFrame) -> list[str]:
    """Labels of trailing summary/footnote rows ('Mean', 'Source: ...'), last first."""
    labels: list[str] = []
    n = len(body)
    while n > 1:
        row = body.iloc[n - 1]
        filled = [(j, v) for j, v in enumerate(row) if not _is_missing(v)]
        if not filled:
            n -= 1
            continue
        j, first = filled[0]
        if j != 0 or not isinstance(first, str) or _is_number(first):
            break
        text = first.strip()
        above = {str(x).strip() for x in body.iloc[: n - 1, 0] if not _is_missing(x)}
        sentence = len(filled) == 1 and body.shape[1] >= 3 and (" " in text or ":" in text)
        if text in above or not (_FOOTER.match(text) or sentence):
            break
        labels.append(text)
        n -= 1
    return labels


@dataclass
class _ColumnRead:
    """What :func:`_convert` did to one column, for the read notes."""

    comma: bool = False
    unknown: dict[str, int] = field(default_factory=lambda: {})
    unit: str | None = None
    signs: bool = False
    padded: bool = False
    mixed_separators: bool = False


def _numbers(present: list[object], info: _ColumnRead) -> list[object] | None:
    """*present* as numbers, or None when they are not all numbers."""
    if not all(_is_number(v) for v in present):
        return None
    texts = [v for v in present if isinstance(v, str)]
    digits = [v for v in texts if v.isdigit()]
    if (
        len(digits) == len(present)
        and len({len(v) for v in digits}) == 1
        and len(digits[0]) >= 3
        and any(_ZERO_PADDED.match(v) for v in digits)
    ):
        # Fixed-width integers with leading zeros (0012345) are codes, not amounts:
        # as numbers they would lose the zeros.
        info.padded = True
        return None
    has_comma = [v for v in texts if "," in v]
    if not has_comma:
        return present
    dotted = [v for v in texts if "." in v]
    if all(_NUM_THOUSANDS_COMMA.match(v) or _NUM_THOUSANDS.match(v) for v in dotted):
        info.comma = True
        return [v.replace(".", "").replace(",", ".") if isinstance(v, str) else v for v in present]
    # 28,09 next to 3.5: which one is the decimal separator is a guess; keep the text.
    info.mixed_separators = True
    return None


def _is_unknown(value: object) -> bool:
    return isinstance(value, str) and bool(_UNKNOWN_LABEL.match(value))


def _convert(series: pd.Series) -> tuple[pd.Series, _ColumnRead]:
    """Missing tokens to NaN; a column of numbers becomes numeric.

    A number column is also recognised when some cells say "Unknown" / "Not
    Available" (those become missing) or every cell carries the same unit
    ("74 y"). Returns the column and what was done to it.
    """
    info = _ColumnRead()
    cells = [v.strip() if isinstance(v, str) else v for v in series]
    # Next to '+', '-' is a result (HPV negative), not an empty cell.
    signs = any(v == "+" for v in cells)
    values: list[object] = [
        np.nan if _is_missing(v) and not (signs and v in ("-", "\u2013")) else v for v in cells
    ]
    info.signs = signs and any(v in ("-", "\u2013") for v in values)
    present_idx = [i for i, v in enumerate(values) if not (isinstance(v, float) and np.isnan(v))]
    present = [values[i] for i in present_idx]

    def numeric_out(numbers: list[object], at: list[int]) -> pd.Series:
        full: list[object] = [np.nan] * len(values)
        for i, v in zip(at, numbers, strict=True):
            full[i] = v
        return cast("pd.Series", pd.to_numeric(pd.Series(full, index=series.index)))

    if not present:
        return pd.Series(values, index=series.index, dtype=object), info
    numbers = _numbers(present, info)
    if numbers is not None:
        return numeric_out(numbers, present_idx), info
    if info.padded or info.mixed_separators:
        return pd.Series(values, index=series.index, dtype=object), info
    known = [(i, v) for i, v in zip(present_idx, present, strict=True) if not _is_unknown(v)]
    if 0 < len(known) < len(present):
        numbers = _numbers([v for _, v in known], info)
        if numbers is not None:
            info.unknown = dict(Counter(str(v) for v in present if _is_unknown(v)))
            return numeric_out(numbers, [i for i, _ in known]), info
    if all(isinstance(v, str) for v in present):
        matches = [_NUM_UNIT.match(cast("str", v)) for v in present]
        units = {m.group(2) for m in matches if m}
        if all(matches) and len(units) == 1:
            numbers = _numbers([m.group(1) for m in matches if m], info)
            if numbers is not None:
                info.unit = units.pop()
                return numeric_out(numbers, present_idx), info
    return pd.Series(values, index=series.index, dtype=object), info


def _column_notes(reads: dict[str, _ColumnRead]) -> list[str]:
    notes: list[str] = []
    comma = [c for c, r in reads.items() if r.comma]
    if comma:
        notes.append(f"Decimal commas were read as numbers in: {', '.join(comma)}.")
    unknown = [
        f"{c} ({', '.join(f'{k!r} x{n}' for k, n in r.unknown.items())})"
        for c, r in reads.items()
        if r.unknown
    ]
    if unknown:
        notes.append(
            "Number columns with 'unknown'-type labels, read as numbers with those "
            f"cells missing: {'; '.join(unknown)}."
        )
    units = [f"{c} ({r.unit})" for c, r in reads.items() if r.unit]
    if units:
        notes.append(
            "Every cell carried the same unit, which was removed to read the numbers: "
            f"{', '.join(units)}."
        )
    signs = [c for c, r in reads.items() if r.signs]
    if signs:
        notes.append(
            f"'-' is a result next to '+' (negative), not a missing cell, in: {', '.join(signs)}."
        )
    padded = [c for c, r in reads.items() if r.padded]
    if padded:
        notes.append(f"Zero-padded codes kept as text (not numbers): {', '.join(padded)}.")
    mixed = [c for c, r in reads.items() if r.mixed_separators]
    if mixed:
        notes.append(
            "Decimal commas and decimal points are mixed, so the numbers were kept as "
            f"text: {', '.join(mixed)}. Ask which separator the column uses."
        )
    return notes


def read_table(path: str | Path, sheet: str | None = None) -> pd.DataFrame:
    """Read a table the way a clinician's export usually is.

    - CSV/TSV/text (also gzip-compressed, UTF-8, UTF-16 or Windows-1252), Excel
      ``.xlsx``/``.xlsm`` and legacy ``.xls`` (also an HTML page or CSV saved
      under an Excel name), Stata, SPSS and SAS files. Archives and binary files are
      refused with what to do.
    - The header row is found: title or group-label rows above it are skipped,
      and a units row directly under it (``years``, ``mm3``) becomes part of the
      column names. A file without a header gets ``column_<n>`` names.
    - The delimiter is the one that splits most lines evenly (``;`` exports),
      and a column written with decimal commas (``28,09``, ``1.175,0``) is read
      as numbers, as is one with the same unit in every cell (``74 y``).
    - ``na``, ``-``, ``N/A``, ``?`` and similar cells are missing, not a category;
      'Not Available' / 'Unknown' in a number column is missing too.
    - Empty unnamed columns (a trailing ``;``), empty rows and summary or
      footnote rows after the data are dropped; unnamed columns with values are
      named ``column_<n>``.

    What was done is listed in ``frame.attrs["read_notes"]``, so a result can
    tell the user how the table was read.

    Args:
        path: Absolute path to the table.
        sheet: Excel sheet name (default: the first sheet). Ignored for text files.

    Returns:
        The table with column names as stripped strings.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the format is not supported or the table is empty.
    """
    p = Path(path)
    if p.suffix.lower() == ".h5ad":
        raise ValueError(
            f"{p.name} is a medmcp-cohort cohort file, not a table; run export_cohort "
            "(without scans_dir) on it and pass the clinical_path it returns"
        )
    if not p.is_file():
        raise FileNotFoundError(f"table not found: {p}")
    raw, notes = _read_raw(p, sheet)
    if raw.empty:
        raise ValueError(f"table has no rows: {p}")

    typed = bool(raw.attrs.get("typed"))
    found = 0 if typed else _find_header(raw)
    headerless = not typed and _first_row_is_data(raw, found)
    h = found or 0
    if headerless:
        notes.append(
            f"No header row: the first row holds data like the rows below it, so the "
            f"columns are named column_1 ... column_{raw.shape[1]} in file order. The "
            "dataset's documentation (a README or .names file) says what each one is."
        )
    elif h > 0:
        labels = [str(v).strip() for i in range(h) for v in raw.iloc[i] if not _is_missing(v)]
        notes.append(
            f"The header is row {h + 1}; row(s) above it were skipped as titles or group "
            f"labels: {'; '.join(labels)[:200]}."
        )
    if headerless:
        names = [""] * raw.shape[1]
        body = raw.reset_index(drop=True)
    else:
        names = ["" if _is_missing(v) else str(v).strip() for v in raw.iloc[h]]
        body = raw.iloc[h + 1 :].reset_index(drop=True)
    footer = [] if typed else _footer_rows(body)
    if footer:
        body = body.iloc[: len(body) - len(footer)]
        quoted = ", ".join(repr(t[:40]) for t in reversed(footer))
        notes.append(
            f"{len(footer)} row(s) after the data look like summaries or footnotes and "
            f"were left out: {quoted}."
        )

    # A units row: text under a header whose column is numeric below it.
    if len(body) > 1 and not typed and not headerless:
        first = body.iloc[0]
        rest = body.iloc[1:]
        units = {}
        for j, v in enumerate(first):
            if not isinstance(v, str) or _is_missing(v) or _is_number(v):
                continue
            col_rest = [x for x in rest.iloc[:, j] if not _is_missing(x)]
            if col_rest and all(_is_number(x) for x in col_rest):
                units[j] = v.strip()
        texty = [v for v in first if not _is_missing(v)]
        if units and len(units) >= 0.5 * max(1, len(texty)):
            names = [f"{n} ({units[j]})" if j in units and n else n for j, n in enumerate(names)]
            body = body.iloc[1:].reset_index(drop=True)
            notes.append(f"Row {h + 2} holds units; they were added to the column names.")

    columns: dict[str, pd.Series] = {}
    dropped_empty = 0
    reads: dict[str, _ColumnRead] = {}
    empty_named: list[str] = []
    unnamed: list[str] = []
    for j, name in enumerate(names):
        series, info = _convert(body.iloc[:, j])
        if series.isna().all():
            if not name:
                dropped_empty += 1
                continue
            empty_named.append(name)
        if not name:
            name = f"column_{j + 1}"
            unnamed.append(name)
        base, k = name, 2
        while name in columns:
            name, k = f"{base}_{k}", k + 1
        columns[name] = series
        reads[name] = info
    frame = pd.DataFrame(columns)
    frame = frame.dropna(how="all").reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"table has no rows: {p}")
    notes += _column_notes(reads)
    if dropped_empty:
        notes.append(f"{dropped_empty} empty column(s) without a name were dropped.")
    if empty_named:
        notes.append(f"Column(s) with no values at all: {', '.join(empty_named)}.")
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        notes.append(
            f"{duplicates} row(s) are exact copies of an earlier row (every cell equal). "
            "They were kept; ask whether they are copy-paste duplicates before counting "
            "patients."
        )
    if unnamed and not headerless:
        notes.append(
            f"Column(s) with values but no name: {', '.join(unnamed)}. The header may be "
            "shifted against the values; check the column order."
        )
    frame.attrs["read_notes"] = notes
    return frame


def _norm(name: object) -> str:
    """A column name without case, spaces, underscores or punctuation."""
    return re.sub(r"[^0-9a-z]+", "", str(name).casefold())


class ColumnNotFoundError(KeyError):
    """A column name that matches no column, or several; carries user questions."""

    def __init__(self, message: str, questions: list[str]) -> None:
        """Keep the plain message (KeyError would quote it) and the questions."""
        super().__init__(message)
        self.message = message
        self.questions = questions

    def __str__(self) -> str:
        """The message without KeyError's quotes."""
        return self.message


def _ask(questions: Sequence[str]) -> str:
    return " QUESTIONS for the user (ask, do not guess): " + " ".join(
        f"({i}) {q}" for i, q in enumerate(questions, 1)
    )


def resolve_column(frame: pd.DataFrame, name: str) -> str:
    """Return the actual column name for *name*.

    An exact name wins; then a single match ignoring case, then a single match
    ignoring case, spaces, underscores and punctuation (``disease subtype`` finds
    ``Disease_Subtype``). Several matches, or none, are never guessed.

    Raises:
        ColumnNotFoundError: (a KeyError) If no column or several columns match;
            the message lists the candidates and the question to ask the user.
    """
    if name in frame.columns:
        return name
    columns = [str(c) for c in frame.columns]
    wanted = name.strip().casefold()
    for matches in (
        [c for c in columns if c.casefold() == wanted],
        [c for c in columns if _norm(c) == _norm(name) and _norm(name)],
    ):
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            question = f"Which column is meant by {name!r}: {', '.join(map(repr, matches))}?"
            raise ColumnNotFoundError(
                f"column {name!r} matches several columns: {matches}." + _ask([question]),
                [question],
            )
    by_norm = {_norm(c): c for c in columns}
    close = [by_norm[m] for m in difflib.get_close_matches(_norm(name), list(by_norm), n=3)]
    close += [c for c in columns if _norm(name) and _norm(name) in _norm(c) and c not in close][:3]
    message = (
        f"column {name!r} not found; available columns: {columns}. If the value has to be "
        "computed first (a ratio, a difference, a count per subject) or comes from another "
        "table, make it with medmcp-cohort transform_table (derive, pivot, join), not a "
        "script."
    )
    if close:
        questions = [f"Did you mean {' or '.join(map(repr, close))} for {name!r}?"]
    else:
        questions = [f"Which column holds {name!r}? The table has: {', '.join(columns)}."]
    raise ColumnNotFoundError(message + _ask(questions), questions)


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "`\"'":
        return text[1:-1]
    return text


def _list_items(text: str) -> list[str]:
    """The comma-separated values of an ``in`` list, also written as ``[A, B]`` or ``(A, B)``."""
    text = text.strip()
    if len(text) >= 2 and (text[0], text[-1]) in {("[", "]"), ("(", ")"), ("{", "}")}:
        text = text[1:-1]
    return [v for v in text.split(",") if v.strip()]


def _coerce(values: list[str], series: pd.Series) -> list[object]:
    if pd.api.types.is_numeric_dtype(series):
        try:
            return [float(v) for v in values]
        except ValueError as exc:
            raise ValueError(
                f"column {series.name!r} is numeric; got {values}. Compare it with a "
                "number, or use a text operator (startswith, contains, matches) on it."
            ) from exc
    return list(values)


@dataclass
class _Condition:
    column: str
    op: str  # normalised: ==, !=, <, <=, >, >=, in, startswith, ..., missing
    value: str
    negate: bool = False
    ignore_case: bool = False


def _parse_condition(frame: pd.DataFrame, condition: str) -> _Condition:
    """Split ``<column> <op> <value>``; the column must exist in *frame*.

    Every place an operator could start is tried, left to right, and the first
    split whose left side is a column wins, so column names holding ``in`` or
    ``=`` work unquoted.
    """
    missing = _MISSING_RE.match(condition)
    if missing:
        col = resolve_column(frame, _unquote(missing["col"]))
        return _Condition(col, "missing", "", negate=bool(missing["neg"]))
    first_error: ColumnNotFoundError | None = None
    for found in _OP_FIND.finditer(condition):
        left, right = condition[: found.start()], condition[found.end() :]
        if not left.strip() or not right.strip():
            continue
        try:
            col = resolve_column(frame, _unquote(left))
        except ColumnNotFoundError as exc:
            first_error = first_error or exc
            continue
        op = " ".join(found.group().split()).lower()
        negate = op.startswith("not ")
        op = op.removeprefix("not ").strip()
        if op == "=":
            op = "=="
        ignore_case = False
        if op in {f"i{t}" for t in _TEXT_OPS} | {"iregex"}:
            op, ignore_case = op[1:], True
        if op == "regex":
            op = "matches"
        return _Condition(col, op, _unquote(right), negate, ignore_case)
    unknown = _UNKNOWN_OP_RE.match(condition)
    if unknown:
        try:
            resolve_column(frame, _unquote(unknown["col"]))
        except ColumnNotFoundError:
            pass
        else:
            raise ValueError(
                f"unknown operator {unknown['op']!r} in filter {condition!r}; valid "
                f"operators: {WHERE_OPERATORS}. Example: 'participant_id startswith sub-tbi'."
            )
    if first_error is not None:
        raise ColumnNotFoundError(
            f"filter {condition!r}: {first_error.message}", first_error.questions
        )
    raise ValueError(
        f"cannot parse filter {condition!r}; use '<column> <op> <value>', e.g. "
        f"'age >= 40', 'group in A, B' or 'id startswith sub-tbi'. Valid operators: "
        f"{WHERE_OPERATORS}."
    )


def _labels(series: pd.Series) -> pd.Series:
    """Cells as text for text operators (``2.0`` reads ``2``); missing stays missing."""

    def label(v: object) -> object:
        return None if cast("bool", pd.isna(v)) else category_label(v)

    return series.map(label)


def _text_test(cond: _Condition) -> Callable[[object], bool]:
    """The cell test for a text operator (startswith, endswith, contains, matches)."""
    flags = re.IGNORECASE if cond.ignore_case else 0
    if cond.op == "matches":
        try:
            pattern = re.compile(cond.value, flags)
        except re.error as exc:
            raise ValueError(
                f"filter on {cond.column!r}: {cond.value!r} is not a valid regular "
                f"expression ({exc}). For a plain prefix use startswith."
            ) from exc
    else:
        escaped = re.escape(cond.value)
        pattern = re.compile(
            {"startswith": f"^{escaped}", "endswith": f"{escaped}$"}.get(cond.op, escaped),
            flags,
        )

    def test(value: object) -> bool:
        return _present(value) and pattern.search(str(value)) is not None

    return test


def _present(value: object) -> bool:
    return value is not None and not cast("bool", pd.isna(value))


def _condition_mask(frame: pd.DataFrame, cond: _Condition) -> pd.Series:
    series = cast("pd.Series", frame[cond.column])
    op = cond.op
    if op == "missing":
        hit = series.isna()
    elif op in _TEXT_OPS:
        hit = _labels(series).map(_text_test(cond)).astype(bool)
    elif op == "in":
        values = _coerce([_unquote(v) for v in _list_items(cond.value)], series)
        hit = series.isin(values) | _labels(series).isin([category_label(v) for v in values])
    elif op in ("==", "!="):
        (value,) = _coerce([cond.value], series)
        hit = (series == value) | (_labels(series) == category_label(value))
        if op == "!=":
            hit = ~hit
    else:
        if not pd.api.types.is_numeric_dtype(series):
            raise ValueError(
                f"{op} needs a numeric column; {cond.column!r} is not numeric. For text "
                f"use ==, in, startswith, contains or matches. Valid operators: "
                f"{WHERE_OPERATORS}."
            )
        (value,) = _coerce([cond.value], series)
        number = cast("pd.Series", pd.to_numeric(series, errors="coerce"))
        hit = {
            "<": number < value,
            "<=": number <= value,
            ">": number > value,
            ">=": number >= value,
        }[op]
    hit = cast("pd.Series", hit.fillna(False).astype(bool))
    return ~hit if cond.negate else hit


def _describe(cond: _Condition) -> str:
    prefix = "not " if cond.negate else ""
    if cond.op == "missing":
        return f"{cond.column} is {prefix}missing"
    op = ("i" if cond.ignore_case else "") + cond.op
    return f"{cond.column} {prefix}{op} {cond.value}"


def _case_hint(frame: pd.DataFrame, cond: _Condition) -> str:
    """For a text filter keeping nothing: what ignoring case would keep."""
    if cond.negate or cond.op not in (*_TEXT_OPS, "==", "in"):
        return ""
    series = cast("pd.Series", frame[cond.column])
    if pd.api.types.is_numeric_dtype(series):
        return ""
    text = _labels(series).dropna().astype(str).str.casefold()
    if cond.op in ("==", "in"):
        wanted = (
            {v.strip().casefold() for v in cond.value.split(",")}
            if cond.op == "in"
            else {cond.value.casefold()}
        )
        n = int(text.isin(wanted).sum())
        return f" Ignoring case, {n} row(s) match; check the spelling." if n else ""
    if cond.ignore_case:
        return ""
    loose = _Condition(cond.column, cond.op, cond.value, ignore_case=True)
    n = int(_condition_mask(frame, loose).sum())
    return f" Case-insensitive 'i{cond.op}' keeps {n} row(s)." if n else ""


def apply_where(frame: pd.DataFrame, where: Sequence[str] | None) -> pd.DataFrame:
    """Keep the rows matching every condition in *where* (AND).

    Each condition is ``"<column> <op> <value>"``: ``== != < <= > >=``, ``in`` /
    ``not in`` (comma-separated values; ``in [A, B]`` works too), the text operators
    ``startswith``, ``endswith``, ``contains`` and ``matches`` (a regular expression searched in
    the cell; ``regex`` is the same), each with ``not`` and with an ``i`` prefix
    for any case (``istartswith``), and ``<column> is missing`` / ``is not
    missing``. E.g. ``"sex == F"``, ``"age >= 40"``, ``"subtype in RRMS, SPMS"``,
    ``"participant_id startswith sub-tbi"``. Column names with spaces may be
    quoted with backticks. ``not`` keeps rows with an empty cell in that column;
    add ``is not missing`` to drop them.

    The result's ``attrs`` carry ``where_notes`` (rows kept per condition) and
    ``questions`` (a filter that keeps fewer than a quarter of the rows).

    Raises:
        ValueError: If a condition cannot be parsed (the message lists the valid
            operators), or nothing is left.
        ColumnNotFoundError: (a KeyError) If a column does not exist or is
            ambiguous; the message names the candidates.
    """
    if not where:
        return frame
    mask = pd.Series(True, index=frame.index)
    notes: list[str] = []
    questions: list[str] = []
    n_total = len(frame)
    for condition in where:
        cond = _parse_condition(frame, condition)
        hit = _condition_mask(frame, cond)
        before = int(mask.sum())
        mask &= hit
        after = int(mask.sum())
        label = _describe(cond)
        notes.append(f"Filter '{label}': {after} of {before} rows kept.")
        if after == 0:
            raise ValueError(
                f"no rows left after filtering with {list(where)}: '{label}' kept 0 of "
                f"{before} rows ({int(hit.sum())} of {n_total} match it alone)."
                + _case_hint(frame, cond)
            )
    kept = frame.loc[mask]
    if len(kept) < FEW_ROWS_KEPT * n_total:
        questions.append(
            f"The filters {list(where)} keep {len(kept)} of {n_total} rows "
            f"({100 * len(kept) / n_total:.0f} %). Is that the intended subset?"
        )
    kept.attrs["where_notes"] = notes
    kept.attrs["questions"] = questions
    return kept


def where_mask(frame: pd.DataFrame, conditions: Sequence[str]) -> pd.Series:
    """Which rows match every condition (the :func:`apply_where` syntax).

    Unlike :func:`apply_where` it does not refuse zero matching rows.
    """
    mask = pd.Series(True, index=frame.index)
    for condition in conditions:
        mask &= _condition_mask(frame, _parse_condition(frame, condition))
    return mask


# More groups than this are asked about: a summary per group stops being readable.
MAX_GROUPS = 20
_TRAILING_NUMBER = re.compile(r"[\W_]*\d+$")


def id_prefix_groups(frame: pd.DataFrame, column: str) -> dict[str, tuple[str, int]]:
    """Groups an identifier column's values encode, as ``{prefix: (condition, rows)}``.

    ``sub-tbi01 ... sub-control12`` give ``{"sub-tbi": "participant_id startswith
    sub-tbi", 14), "sub-control": ...}``: the text before a trailing number. Empty when
    the values do not split into 2 to :data:`MAX_GROUPS` prefixes of at least two
    rows each. Only suggested to the user, never applied unasked.
    """
    values = cast("pd.Series", frame[column]).dropna().astype(str)
    if values.empty or not values.str.contains(r"\d$").all():
        return {}
    prefixes = values.str.replace(_TRAILING_NUMBER, "", regex=True)
    counts = prefixes.value_counts()
    if not 2 <= len(counts) <= MAX_GROUPS or (counts < 2).any() or (counts.index == "").any():
        return {}
    names = [str(p) for p in counts.index]
    nested = any(a != b and b.startswith(a) for a in names for b in names)
    quoted = f"`{column}`" if " " in column else column
    return {
        name: (
            (
                f"{quoted} matches ^{re.escape(name)}[\\W_]*\\d+$"
                if nested
                else f"{quoted} startswith {name}"
            ),
            int(counts[name]),
        )
        for name in names
    }


def group_column_questions(frame: pd.DataFrame, column: str) -> list[str]:
    """Questions when *column* is not a usable grouping.

    It identifies rows (one value per row) or has too many groups; empty when it
    is fine to group by.
    """
    series = cast("pd.Series", frame[column]).dropna()
    n_groups = int(series.nunique())
    one_per_row = n_groups == len(series) and len(series) > MAX_GROUPS // 2
    if not (looks_like_id(frame, column) or one_per_row or n_groups > MAX_GROUPS):
        return []
    why = (
        "identifies rows (one value per row)"
        if looks_like_id(frame, column) or one_per_row
        else f"has {n_groups} distinct values (more than {MAX_GROUPS} groups)"
    )
    question = f"{column!r} {why}, so it was not used to group. "
    suggested = id_prefix_groups(frame, column)
    if suggested:
        parts = ", ".join(f"{name} ({n} rows)" for name, (_, n) in suggested.items())
        groups = {name: cond for name, (cond, _) in suggested.items()}
        question += (
            f"Its values start with {len(suggested)} prefixes: {parts}. Group by these, "
            f"i.e. groups={groups}? Or which other column holds the groups?"
        )
    else:
        question += "Which column holds the groups?"
    return [question]


_ID_NAME = re.compile(r"(^|[^a-z])(id|ids|pid|mrn|patient|subject|case)([^a-z]|$)", re.I)
# A name ending in one of these is an identifier even when values repeat (long
# data: one row per visit): patient_nbr, Pat-Nr, subject_id, MRN.
_ID_TAIL = re.compile(r"(^|[^a-z])(id|ids|pid|mrn|nr|nbr)$", re.I)
# R and pandas write the row index as a column: rownames, "Unnamed: 0", or no name.
_ROW_INDEX_NAME = re.compile(r"^(rownames|unnamed: ?\d+|column_1|x|)$", re.I)


def looks_like_id(frame: pd.DataFrame, column: str) -> bool:
    """Whether *column* identifies rows (a patient or subject id) rather than measuring.

    Its name ends in id, nr or mrn (``subject_id``, ``Pat-Nr``), or says patient,
    subject or case and no value repeats, or it is a written-out row index
    (``rownames`` 1, 2, 3, ...). Such a column is left out of summaries and
    imputation even when it is numeric.
    """
    name = str(column).strip()
    series = cast("pd.Series", frame[column]).dropna()
    if series.empty:
        return False
    if _ID_TAIL.search(name):
        return True
    unique = series.nunique() == len(series)
    if _ID_NAME.search(name) and unique:
        return True
    if _ROW_INDEX_NAME.match(name) and unique and pd.api.types.is_numeric_dtype(series):
        values = sorted(series.tolist())
        start = values[0]
        return start in (0, 1) and values == list(range(int(start), int(start) + len(values)))
    return False


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return *column* as numbers.

    Raises:
        ValueError: If the column holds no numeric values at all, or text next to
            its numbers (``<5``, ``>90``, ``12 kg / 150 lb``): dropping those cells
            silently would change the result.
    """
    series = cast("pd.Series", frame[column])
    values = cast("pd.Series", pd.to_numeric(series, errors="coerce"))
    if values.notna().sum() == 0:
        raise ValueError(f"column {column!r} has no numeric values")
    text = cast("pd.Series", series[values.isna() & series.notna()])
    if len(text):
        examples = [str(v) for v in text.value_counts().index.tolist()[:5]]
        message = (
            f"column {column!r} holds {len(text)} value(s) that are not numbers next to "
            f"its numbers: {', '.join(repr(e) for e in examples)}."
        )
        if any(re.match(r"^\s*[<>\u2264\u2265]", e) for e in examples):
            message += (
                " Values like '<5' or '>90' are limits (below or above what could be "
                "measured), not numbers; leaving them out or treating them as the limit "
                "changes the result."
            )
        message += (
            " Ask the user how to treat them. To leave those rows out, filter with "
            f"where=['{column} not in {', '.join(examples)}']; or use a cleaned table."
        )
        raise ValueError(message)
    return values


def category_label(value: object) -> str:
    """A category label: ``2.0`` reads as ``2``."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def as_category(series: pd.Series) -> pd.Series:
    """Return *series* as string labels (missing values stay missing)."""

    def convert(v: object) -> object:
        return v if cast("bool", pd.isna(v)) else category_label(v)

    return series.map(convert)


def natural_order(labels: Sequence[object]) -> list[str]:
    """Order category labels numerically when they are all numbers, else as text."""
    unique = list(dict.fromkeys(str(x) for x in labels))
    try:
        return sorted(unique, key=float)
    except ValueError:
        return sorted(unique)


def resolve_reference(frame: pd.DataFrame, reference: Mapping[str, str] | None) -> dict[str, str]:
    """Reference levels keyed by resolved column name (``{"diagnosis": "HC"}``)."""
    return {resolve_column(frame, k): category_label(v) for k, v in (reference or {}).items()}


def reference_first(levels: Sequence[str], column: str, reference: Mapping[str, str]) -> list[str]:
    """*levels* in natural order, with the user's reference level for *column* first.

    Raises:
        ValueError: If the reference level is not a value of the column.
    """
    ordered = natural_order(levels)
    if column not in reference:
        return ordered
    wanted = reference[column]
    match = [x for x in ordered if x == wanted] or [
        x for x in ordered if x.casefold() == wanted.casefold()
    ]
    if not match:
        raise ValueError(
            f"reference level {wanted!r} is not a value of {column!r} in the rows used; "
            f"present: {ordered[:20]}"
        )
    return [match[0], *[x for x in ordered if x != match[0]]]


def check_order(order: Sequence[str] | None, present: Sequence[str], what: str) -> list[str]:
    """Return the category order, validating a user-supplied one.

    Raises:
        ValueError: If *order* names a level that is not in the data.
    """
    if not order:
        return natural_order(present)
    order = [str(x) for x in order]
    missing = [x for x in order if x not in set(present)]
    if missing:
        raise ValueError(
            f"{what} order names levels not in the data: {missing}; present: {present}"
        )
    return order


def long_format(
    frame: pd.DataFrame,
    *,
    y: str | Sequence[str],
    x: str | None,
    subject: str | None = None,
    variable_name: str = "variable",
) -> tuple[pd.DataFrame, str, str | None, str | None]:
    """Bring data into long form for a group comparison.

    With a single ``y`` the frame is returned with resolved names. With several
    ``y`` columns (wide data, e.g. ``baseline`` and ``month_12``) and no ``x``, the
    columns are stacked so that the column name becomes the group; each row is a
    subject, identified by ``subject`` or by its row number.

    Returns:
        ``(data, y_column, x_column, subject_column)`` with resolved names.
    """
    ys = [y] if isinstance(y, str) else list(y)
    if not ys:
        raise ValueError("y must name at least one column")
    resolved = [resolve_column(frame, c) for c in ys]
    sub = resolve_column(frame, subject) if subject else None
    if len(resolved) == 1:
        return frame, resolved[0], resolve_column(frame, x) if x else None, sub
    if x is not None:
        raise ValueError("several y columns are compared against each other; leave x empty")
    data = frame.copy()
    if sub is None:
        sub = "__row__"
        data[sub] = np.arange(len(data))
    long = data.melt(id_vars=[sub], value_vars=resolved, var_name=variable_name, value_name="value")
    long[variable_name] = pd.Categorical(long[variable_name], categories=resolved)
    long[variable_name] = long[variable_name].astype(str)
    return long, "value", variable_name, sub


def safe_stem(text: str) -> str:
    """A filename stem from free text: letters, digits, ``-`` and ``_`` only."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return stem[:80] or "figure"


# What a caller's ``filename`` may end in: the formats this stack writes. Only these
# are taken off (``table1.csv`` -> ``table1``); other dots stay (``v1.2`` -> ``v1_2``).
_OUTPUT_EXTENSIONS = (
    ".plot.json",
    ".csv",
    ".md",
    ".png",
    ".svg",
    ".pdf",
    ".tiff",
    ".tif",
    ".json",
)


def output_file(
    output_dir: str | Path | None,
    filename: str | None,
    default_stem: str,
    suffix: str,
    *,
    source: str | Path | None = None,
) -> Path:
    """Return ``<folder>/<name><suffix>`` following MedMCP's file convention.

    The folder is *output_dir* as the caller gave it, or else
    ``<workspace>/results/medmcp/stats/`` (created either way). The name is the
    caller's *filename* (without the extension of a format this stack writes: a
    tool adds its own extensions), or else *default_stem*, preceded by the stem of
    *source* when the result is made from one table (``ms_imputed``). A path-like
    filename is reduced to its last component, so writes never leave the folder.
    """
    out = _outputs.results_dir(STACK, output_dir)
    if filename:
        name = Path(filename).name
        for ext in _OUTPUT_EXTENSIONS:
            if name.lower().endswith(ext) and len(name) > len(ext):
                name = name[: -len(ext)]
                break
        stem = safe_stem(name)
    elif source is not None:
        stem = safe_stem(f"{_outputs.source_stem(source)}_{default_stem}")
    else:
        stem = safe_stem(default_stem)
    return out / f"{stem}{suffix}"


# --------------------------------------------------------------------------- #
# Results never overwrite an input
# --------------------------------------------------------------------------- #

# The input files of the tool call in progress (resolved). Every place that writes
# a result file checks its final path against them with :func:`writable_output`.
_INPUTS: ContextVar[tuple[Path, ...]] = ContextVar("medmcp_stats_inputs", default=())

_P = ParamSpec("_P")
_R = TypeVar("_R")


@contextlib.contextmanager
def protect_inputs(*paths: str | Path | None) -> Iterator[None]:
    """Within the block, :func:`writable_output` refuses each of *paths* (adds to outer ones)."""
    resolved = tuple(Path(p).expanduser().resolve() for p in paths if p)
    token = _INPUTS.set(_INPUTS.get() + resolved)
    try:
        yield
    finally:
        _INPUTS.reset(token)


def _same_file(a: Path, b: Path) -> bool:
    if a == b:
        return True
    try:
        return a.exists() and b.exists() and os.path.samefile(a, b)
    except OSError:
        return False


def writable_output(path: str | Path) -> Path:
    """Return *path* unless it is an input of the call in progress (then refuse).

    Raises:
        ValueError: When *path* resolves to (or is a link to) an input file.
    """
    target = Path(path).expanduser().resolve()
    for source in _INPUTS.get():
        if _same_file(target, source):
            raise ValueError(
                f"refusing to write {target}: it is an input of this call, and a result "
                "never overwrites its input. Nothing was changed in it. Pass another "
                "filename, or an output_dir outside the data folder (e.g. "
                "<workspace>/results/<topic>)."
            )
    return Path(path)


def refuses_overwriting_inputs(
    *params: str,
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorate a tool: the files named by its *params* arguments are protected inputs."""

    def decorate(func: Callable[_P, _R]) -> Callable[_P, _R]:
        signature = inspect.signature(func)

        @functools.wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            bound = signature.bind_partial(*args, **kwargs)
            with protect_inputs(
                *(cast("str | Path | None", bound.arguments.get(p)) for p in params)
            ):
                return func(*args, **kwargs)

        return wrapper

    return decorate


# Category labels that record an unknown answer. They are real values in the table
# (not missing cells), so a summary counts them as a level unless told otherwise;
# the user should hear how they were treated.
_UNKNOWN_LABEL = re.compile(
    r"^\s*(unknown|unk|not\s+reported|not\s+recorded|not\s+stated|not\s+specified|"
    r"unspecified|not\s+available|not\s+known|undetermined|declined|refused|"
    r"not\s+collected|not\s+assessed|not\s+done|not\s+tested|not\s+measured|"
    r"prefer\s+not\s+to\s+(say|answer)|other\s*/\s*unknown|unknown\s*/\s*other)\s*$",
    re.IGNORECASE,
)


def unknown_labels(series: pd.Series) -> list[str]:
    """The distinct labels of *series* that mean "unknown" or "not reported"."""
    labels = as_category(series).dropna().unique().tolist()
    return sorted(str(v) for v in labels if _UNKNOWN_LABEL.match(str(v)))
