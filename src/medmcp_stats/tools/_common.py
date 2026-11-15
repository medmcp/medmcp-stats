"""Shared helpers for the tool adapters."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from medmcp_stats.engine.data import apply_where, read_table, resolve_column, writable_output
from medmcp_stats.engine.plots import format_p

# Every result reminds the model of the same two rules; tools add their own.
PRIVACY = "Report aggregate statistics only, never row-level patient values or identifiers."


# How the table was read (header row found, decimal commas, missing tokens) is
# passed on, so the user knows what the numbers rest on.
TABLE_NOTES_RULE = (
    "If table_notes is not empty, say in one or two lines how the table was read "
    "(for example the header row, decimal commas, empty or unnamed columns) and how "
    "many rows the filters kept.\n"
    "If questions is not empty, ask the user these questions before interpreting the "
    "result; do not answer them yourself."
)


def load(table_path: Path, sheet: str | None, where: list[str] | None) -> pd.DataFrame:
    """Read a table and apply row filters; the reader's notes stay in ``attrs``."""
    frame = read_table(table_path, sheet)
    notes = list(frame.attrs.get("read_notes", []))
    filtered = apply_where(frame, where)
    filtered.attrs["read_notes"] = notes
    return filtered


def table_notes(frame: pd.DataFrame) -> list[str]:
    """What :func:`read_table` did to make the table readable, and the filter counts."""
    notes = list(frame.attrs.get("read_notes", [])) + list(frame.attrs.get("where_notes", []))
    return [str(n) for n in notes]


def questions(frame: pd.DataFrame) -> list[str]:
    """Questions for the user that the filters raised (see :func:`apply_where`)."""
    return [str(q) for q in frame.attrs.get("questions", [])]


def col(frame: pd.DataFrame, name: str) -> str:
    """Resolve a column name (case-insensitive)."""
    return resolve_column(frame, name)


def num(value: float | None, digits: int = 4) -> float | None:
    """Round for display; NaN becomes None (JSON has no NaN)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return round(float(value), digits)


def p_text(p: float) -> str:
    """A p-value as it should be written in a paper."""
    return format_p(p)


def records(frame: pd.DataFrame, digits: int = 4) -> list[dict[str, object]]:
    """A small table as JSON-safe rows, numbers rounded."""
    rows: list[dict[str, object]] = []
    for row in frame.to_dict("records"):
        clean: dict[str, object] = {}
        for k, v in row.items():
            if isinstance(v, float):
                clean[str(k)] = num(v, digits)
            elif hasattr(v, "item"):
                clean[str(k)] = v.item()  # numpy scalar
            else:
                clean[str(k)] = v
        rows.append(clean)
    return rows


def write_csv(frame: pd.DataFrame, path: Path) -> str:
    """Write a results table and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(writable_output(path), index=False)
    return str(path)


def check_output_dir(table_path: Path, output_dir: Path) -> None:
    """Refuse to write results into the folder that holds the table.

    Dataset folders stay as they were downloaded; results go to the folder the
    user named or a results folder outside the data.
    """
    table_dir = Path(table_path).expanduser().resolve().parent
    out = Path(output_dir).expanduser().resolve()
    if out == table_dir:
        raise ValueError(
            f"output_dir is the folder of the table ({table_dir}); results never go into "
            "a dataset folder. Use the folder the user named, or a results folder outside "
            "the data (e.g. <workspace>/results/<topic>)."
        )
