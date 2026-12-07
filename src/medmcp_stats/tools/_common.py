"""Shared helpers for the tool adapters."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from medmcp_stats import _outputs
from medmcp_stats.engine.data import (
    STACK,
    apply_where,
    read_table,
    resolve_column,
    writable_output,
)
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


def sidecars(
    paths: Iterable[str | Path | None],
    *,
    tool: str,
    sources: Sequence[str | Path | None],
    parameters: Mapping[str, object],
) -> list[str]:
    """Write the ``.json`` sidecar of each written file and return the sidecar paths.

    Files that share a stem share one sidecar (``km_os.png``, ``.svg`` and
    ``.pdf`` all get ``km_os.json``), so each is written once. ``parameters``
    are the settings that shaped the result; ``None`` values are left out.
    """
    params = {k: v for k, v in parameters.items() if v is not None}
    srcs = [str(s) for s in sources if s is not None]
    written: list[str] = []
    for path in paths:
        if path is None:
            continue
        target = _outputs.sidecar_path(path)
        if str(target) in written:
            continue
        writable_output(target)
        _outputs.write_sidecar(path, stack=STACK, tool=tool, sources=srcs, parameters=params)
        written.append(str(target))
    return written


def write_analysis_table(
    frame: pd.DataFrame,
    rows: pd.Index,
    derived: dict[str, pd.Series],
    path: Path,
) -> str:
    """Write the rows a model used, with all their columns and the derived ones.

    The subject-level table behind a result (one row per patient or interval), for
    the paper's supplement or a re-analysis; it holds patient-level values, so it is
    written to the workspace and never shown in the answer.
    """
    table = frame.loc[rows].copy()
    for name, values in derived.items():
        table[name] = values.loc[rows]
    return write_csv(table, path)


ANALYSIS_TABLE_RULE = (
    "If analysis_table_path is set, name the file as the table of the rows the model "
    "used; do not show its rows."
)
