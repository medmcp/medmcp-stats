"""Frequency tables: counts and percentages of categorical columns (pandas).

Every count and share is ``pandas.Series.value_counts`` (shares with
``normalize=True``, shown as percent). Missing cells are counted as their own row
(``(missing)``), so the counts add up to the rows in the table; the share among
the non-missing values is given alongside. With ``top`` the remaining categories
are pooled into one ``(other: k categories)`` row, so nothing silently drops
out. Nothing is tested here: comparing distributions between groups is
``contingency_test`` or ``table_one``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import pandas as pd

from medmcp_stats.engine.data import as_category, looks_like_id, resolve_column, unknown_labels

MISSING_LABEL = "(missing)"


@dataclass
class Frequencies:
    """One long table of counts for every column (and group)."""

    table: pd.DataFrame
    columns: list[str]
    groupby: str | None
    group_sizes: dict[str, int]
    n: int
    notes: list[str] = field(default_factory=lambda: [])


def _other_label(k: int) -> str:
    return f"(other: {k} categor{'y' if k == 1 else 'ies'})"


def _counts(values: pd.Series, top: int | None, notes: list[str], where: str) -> pd.DataFrame:
    """Counts of one column (in one group): most frequent first, ties by label, missing last."""
    n_valid = values.value_counts(dropna=True)
    share_all = values.value_counts(dropna=False, normalize=True)
    share_valid = values.value_counts(dropna=True, normalize=True)
    order = sorted(n_valid.index, key=lambda k: (-int(n_valid[k]), str(k)))
    keep, rest = (order[:top], order[top:]) if top is not None else (order, [])
    if rest:
        cutoff = int(n_valid[keep[-1]])
        tied = [k for k in rest if int(n_valid[k]) == cutoff]
        if tied:
            notes.append(
                f"{where}: {len(tied)} more categor{'y has' if len(tied) == 1 else 'ies have'} "
                f"the same count ({cutoff}) as the last of the top {top}; the cut follows "
                "label order."
            )
    rows: list[dict[str, object]] = [
        {
            "rank": i,
            "value": str(k),
            "n": int(n_valid[k]),
            "percent": 100 * float(share_all[k]),
            "percent_of_non_missing": 100 * float(share_valid[k]),
        }
        for i, k in enumerate(keep, start=1)
    ]
    if rest:
        rows.append(
            {
                "rank": None,
                "value": _other_label(len(rest)),
                "n": int(n_valid[rest].sum()),
                "percent": 100 * float(share_all[rest].sum()),
                "percent_of_non_missing": 100 * float(share_valid[rest].sum()),
            }
        )
    missing = [k for k in share_all.index if pd.isna(k)]
    if missing:
        rows.append(
            {
                "rank": None,
                "value": MISSING_LABEL,
                "n": int(values.isna().sum()),
                "percent": 100 * float(share_all[missing].sum()),
                "percent_of_non_missing": None,
            }
        )
    # object dtype keeps the ranks integers next to the unranked rows' None.
    return pd.DataFrame(
        rows,
        columns=pd.Index(["rank", "value", "n", "percent", "percent_of_non_missing"]),
        dtype=object,
    )


def frequencies(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    groupby: str | None = None,
    top: int | None = None,
) -> Frequencies:
    """Counts and percentages of each column in *columns*, optionally within groups.

    Percentages are of the rows (of the group, with *groupby*), so a group's
    column adds up to 100 with the ``(missing)`` and ``(other)`` rows.

    Raises:
        ValueError: If no column is given, *top* is below 1, a column is the
            grouping column, or a column identifies patients (a name like
            ``patient_id`` with no repeated value): listing it would list ids.
    """
    if not columns:
        raise ValueError("name at least one column to count")
    if top is not None and top < 1:
        raise ValueError("top must be at least 1")
    cols = [resolve_column(frame, c) for c in columns]
    group = resolve_column(frame, groupby) if groupby else None
    notes: list[str] = []
    for c in cols:
        if c == group:
            raise ValueError(f"{c} is the grouping column; count another column")
        if looks_like_id(frame, c):
            raise ValueError(
                f"{c} identifies patients (no value repeats); its counts would list the ids"
            )
    sizes: dict[str, int] = {}
    parts: list[pd.DataFrame] = []
    if group is not None:
        labels = as_category(cast("pd.Series", frame[group]))
        no_group = int(labels.isna().sum())
        if no_group:
            notes.append(f"{no_group} rows without a value in {group} are not in any group.")
        counts = labels.value_counts()
        groups = sorted(counts.index, key=str)
        sizes = {str(g): int(counts[g]) for g in groups}
    else:
        labels, groups = None, [None]
    for c in cols:
        values = as_category(cast("pd.Series", frame[c]))
        unknown = unknown_labels(values)
        if unknown:
            notes.append(
                f"{c}: {', '.join(repr(u) for u in unknown)} counted as a category of its own, "
                f"not as missing ({MISSING_LABEL} is only empty or NA cells)."
            )
        n_levels = int(values.nunique(dropna=True))
        if top is None and n_levels > 50:
            notes.append(f"{c} has {n_levels} categories; top= shortens the list.")
        for g in groups:
            subset = values if g is None or labels is None else values.loc[labels == g]
            where = c if g is None else f"{c} in {group} = {g}"
            table = _counts(subset, top, notes, where)
            table.insert(0, "n_categories", n_levels if g is None else int(subset.nunique()))
            table.insert(0, "group", pd.Series(g, index=table.index, dtype=object))
            table.insert(0, "column", c)
            table["total"] = len(subset)
            parts.append(table)
    out = pd.concat(parts, ignore_index=True)
    if group is None:
        out = out.drop(columns="group")
    return Frequencies(
        table=out,
        columns=cols,
        groupby=group,
        group_sizes=sizes,
        n=len(frame),
        notes=notes,
    )
