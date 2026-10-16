"""Shared helpers for the tool adapters."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from medmcp_stats.engine.data import apply_where, read_table, resolve_column
from medmcp_stats.engine.plots import format_p

# Every result reminds the model of the same two rules; tools add their own.
PRIVACY = "Report aggregate statistics only, never row-level patient values or identifiers."


def load(table_path: Path, sheet: str | None, where: list[str] | None) -> pd.DataFrame:
    """Read a table and apply row filters."""
    return apply_where(read_table(table_path, sheet), where)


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
    frame.to_csv(path, index=False)
    return str(path)
