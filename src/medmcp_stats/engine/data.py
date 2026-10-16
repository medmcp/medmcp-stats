"""Reading tables, resolving column names, filtering rows, and shaping data.

Every tool takes a path to a table in the workspace (CSV, TSV, or Excel) rather
than an intermediate format, so a spreadsheet a clinician already has can be
analysed directly.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

SUPPORTED_SUFFIXES = (".csv", ".tsv", ".txt", ".xlsx", ".xlsm")

# Row filters are parsed, never evaluated: `pandas.query` runs expressions, and a
# filter string reaches here from the model.
_WHERE_RE = re.compile(
    r"^\s*(?P<col>`[^`]+`|\"[^\"]+\"|'[^']+'|.+?)\s*"
    r"(?P<op>==|!=|<=|>=|<|>|=|\s+not\s+in\s+|\s+in\s+)\s*(?P<val>.+?)\s*$",
    re.IGNORECASE,
)


def read_table(path: str | Path, sheet: str | None = None) -> pd.DataFrame:
    """Read a CSV, TSV, or Excel table.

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
    if not p.is_file():
        raise FileNotFoundError(f"table not found: {p}")
    suffix = p.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        frame = pd.read_excel(p, sheet_name=sheet if sheet is not None else 0)
    elif suffix == ".tsv":
        frame = pd.read_csv(p, sep="\t")
    elif suffix in (".csv", ".txt"):
        # sep=None sniffs the delimiter: European exports often use ";".
        frame = pd.read_csv(p, sep=None, engine="python")
    else:
        raise ValueError(
            f"unsupported table format {suffix!r}; use one of {', '.join(SUPPORTED_SUFFIXES)}"
        )
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.empty:
        raise ValueError(f"table has no rows: {p}")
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


def numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    """Return *column* as numbers.

    Raises:
        ValueError: If the column holds no numeric values at all.
    """
    values = cast("pd.Series", pd.to_numeric(frame[column], errors="coerce"))
    if values.notna().sum() == 0:
        raise ValueError(f"column {column!r} has no numeric values")
    return values


def _label(value: object) -> str:
    """A category label: ``2.0`` reads as ``2``."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def as_category(series: pd.Series) -> pd.Series:
    """Return *series* as string labels (missing values stay missing)."""

    def convert(v: object) -> object:
        return v if cast("bool", pd.isna(v)) else _label(v)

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
