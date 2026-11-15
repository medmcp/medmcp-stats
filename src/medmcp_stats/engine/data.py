"""Reading tables, resolving column names, filtering rows, and shaping data.

Every tool takes a path to a table in the workspace (CSV, TSV, Excel, Stata,
SPSS or SAS) rather than an intermediate format, so a spreadsheet a clinician
already has can be analysed directly.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

# Delimited text; .data and .dat are what UCI-style repositories call their CSVs.
TEXT_SUFFIXES = (".csv", ".tsv", ".txt", ".tab", ".data", ".dat")
# Statistics-package files, read with pandas and pyreadstat; value labels applied.
STATS_SUFFIXES = (".dta", ".sav", ".zsav", ".xpt", ".sas7bdat")
SUPPORTED_SUFFIXES = (*TEXT_SUFFIXES, ".xlsx", ".xlsm", *STATS_SUFFIXES, ".csv.gz", ".tsv.gz")
_UNSUPPORTED_HINTS = {
    ".xls": " (Excel 97-2003); open it in Excel or LibreOffice and save it as .xlsx",
    ".ods": " (OpenDocument); save it as .xlsx or .csv",
    ".zip": " (an archive); extract it and pass the table inside",
    ".rar": " (an archive); extract it and pass the table inside",
    ".7z": " (an archive); extract it and pass the table inside",
    ".gz": " (compressed); only compressed .csv/.tsv (name.csv.gz) are read",
    ".arff": " (Weka ARFF); convert it to .csv first",
}

# Row filters are parsed, never evaluated: `pandas.query` runs expressions, and a
# filter string reaches here from the model.
_WHERE_RE = re.compile(
    r"^\s*(?P<col>`[^`]+`|\"[^\"]+\"|'[^']+'|.+?)\s*"
    r"(?P<op>==|!=|<=|>=|<|>|=|\s+not\s+in\s+|\s+in\s+)\s*(?P<val>.+?)\s*$",
    re.IGNORECASE,
)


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


def _read_excel(p: Path, sheet: str | None) -> tuple[pd.DataFrame, list[str]]:
    """One sheet as raw cells; other sheets are named, never silently ignored."""
    with pd.ExcelFile(p) as book:
        sheets = [str(s) for s in book.sheet_names]
        if sheet is not None:
            match = [s for s in sheets if s == sheet] or [
                s for s in sheets if s.casefold() == sheet.strip().casefold()
            ]
            if not match:
                raise ValueError(f"sheet {sheet!r} not found in {p.name}; its sheets: {sheets}")
            return pd.read_excel(book, sheet_name=match[0], header=None, keep_default_na=False), []
        raw = pd.read_excel(book, sheet_name=0, header=None, keep_default_na=False)
    if len(sheets) == 1:
        return raw, []
    filled = raw.map(lambda v: not _is_missing(v)).to_numpy(dtype=bool)
    if int(filled.any(axis=0).sum()) < 2 or int(filled.any(axis=1).sum()) < 2:
        raise ValueError(
            f"the first sheet of {p.name}, {sheets[0]!r}, holds no table (a note or a "
            f"cover page); the workbook's sheets: {sheets}. Pass sheet='<name>' to read "
            "the one with the data."
        )
    return raw, [
        f"The workbook has {len(sheets)} sheets ({', '.join(sheets)}); only the first, "
        f"{sheets[0]!r}, was read. Pass sheet='<name>' for another; sheets are not combined."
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
    if suffix in (".xlsx", ".xlsm"):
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
      ``.xlsx``, Stata, SPSS and SAS files. Archives and binary files are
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


def resolve_column(frame: pd.DataFrame, name: str) -> str:
    """Return the actual column name for *name*, matching case-insensitively.

    Raises:
        KeyError: If no column matches, listing the available ones.
    """
    if name in frame.columns:
        return name
    wanted = name.strip().casefold()
    matches = [str(c) for c in frame.columns if str(c).casefold() == wanted]
    if len(matches) == 1:
        return matches[0]
    raise KeyError(f"column {name!r} not found; available columns: {list(frame.columns)}")


def _unquote(text: str) -> str:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "`\"'":
        return text[1:-1]
    return text


def _coerce(values: list[str], series: pd.Series) -> list[object]:
    if pd.api.types.is_numeric_dtype(series):
        try:
            return [float(v) for v in values]
        except ValueError as exc:
            raise ValueError(f"column {series.name!r} is numeric; got {values}") from exc
    return list(values)


def apply_where(frame: pd.DataFrame, where: Sequence[str] | None) -> pd.DataFrame:
    """Keep the rows matching every condition in *where*.

    Each condition is ``"<column> <op> <value>"`` with op one of ``== != < <= > >=``,
    ``in`` or ``not in`` (comma-separated values), e.g. ``"sex == F"``,
    ``"age >= 40"``, ``"subtype in RRMS, SPMS"``. Column names with spaces may be
    quoted with backticks.

    Raises:
        ValueError: If a condition cannot be parsed, or nothing is left.
        KeyError: If a column does not exist.
    """
    if not where:
        return frame
    mask = pd.Series(True, index=frame.index)
    for condition in where:
        match = _WHERE_RE.match(condition)
        if match is None:
            raise ValueError(
                f"cannot parse filter {condition!r}; use '<column> <op> <value>', "
                "e.g. 'age >= 40' or 'group in A, B'"
            )
        col = resolve_column(frame, _unquote(match["col"]))
        op = match["op"].strip().lower()
        series = cast("pd.Series", frame[col])
        raw = _unquote(match["val"])
        if op in ("in", "not in"):
            values = _coerce([_unquote(v) for v in raw.split(",") if v.strip()], series)
            hit = series.isin(values) | series.astype(str).isin([str(v) for v in values])
            mask &= ~hit if op == "not in" else hit
            continue
        (value,) = _coerce([raw], series)
        if op in ("==", "="):
            mask &= (series == value) | (series.astype(str) == str(value))
        elif op == "!=":
            mask &= (series != value) & (series.astype(str) != str(value))
        else:
            if not pd.api.types.is_numeric_dtype(series):
                raise ValueError(f"{op} needs a numeric column; {col!r} is not numeric")
            numeric = cast("pd.Series", pd.to_numeric(series, errors="coerce"))
            compare = {
                "<": numeric < value,
                "<=": numeric <= value,
                ">": numeric > value,
                ">=": numeric >= value,
            }[op]
            mask &= compare
    kept = frame.loc[mask]
    if kept.empty:
        raise ValueError(f"no rows left after filtering with {list(where)}")
    return kept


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


def output_file(
    output_dir: str | Path, filename: str | None, default_stem: str, suffix: str
) -> Path:
    """Return ``output_dir/<name><suffix>``, keeping *filename* inside *output_dir*.

    A path-like filename is reduced to its last component, so writes never leave
    the output directory.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = safe_stem(Path(filename).stem) if filename else safe_stem(default_stem)
    return out / f"{stem}{suffix}"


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
