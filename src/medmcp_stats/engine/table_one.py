"""Publication-style Table 1 via tableone.

Every number in the table comes from tableone: counts and percentages, mean (SD)
or median [Q1,Q3], the missing counts, and with a grouping column the p-value of
the test tableone picks per variable (scipy: Welch's t-test or one-way ANOVA,
Kruskal-Wallis for the variables named non-normal, chi-square or Fisher's exact
for categorical ones). The test of each row is named in the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import cast

import pandas as pd
from tableone import TableOne

from medmcp_stats.engine.data import as_category, looks_like_id, resolve_column, unknown_labels

_MAX_CATEGORICAL_LEVELS = 20


@dataclass
class TableOneFit:
    """The rendered Table 1 and what went into it."""

    table: TableOne
    columns: list[str]
    categorical: list[str]
    nonnormal: list[str]
    groupby: str | None
    group_sizes: dict[str, int]
    n: int
    notes: list[str] = field(default_factory=lambda: [])


def table_one(
    frame: pd.DataFrame,
    *,
    columns: list[str] | None = None,
    groupby: str | None = None,
    categorical: list[str] | None = None,
    nonnormal: list[str] | None = None,
) -> TableOneFit:
    """Build a Table 1 of *frame*, optionally stratified by *groupby*.

    Args:
        frame: The table, one row per patient (or visit).
        columns: Variables to summarise. Default: every numeric column plus the
            categorical columns with at most 20 levels, leaving out identifier
            columns (a name like ``patient_id`` and no repeated value).
        groupby: Column to stratify by (adds a column per group, a p-value and
            the test used).
        categorical: Columns to treat as categorical. Default: the non-numeric
            ones among ``columns``; a numeric code (0/1, 1-4) is named here to
            be counted instead of averaged.
        nonnormal: Numeric columns to give as median [Q1,Q3], tested with
            Kruskal-Wallis (skewed or ordinal variables such as EDSS).

    Returns:
        A :class:`TableOneFit`; ``table.tableone`` is the rendered DataFrame.
    """
    data = frame.copy()
    group = resolve_column(data, groupby) if groupby else None
    notes: list[str] = []
    if columns is None:
        chosen: list[str] = []
        skipped_ids: list[str] = []
        skipped_text: list[str] = []
        skipped_empty: list[str] = []
        for column in map(str, data.columns):
            if column == group:
                continue
            if bool(cast("pd.Series", data[column]).isna().all()):
                skipped_empty.append(column)
            elif looks_like_id(data, column):
                skipped_ids.append(column)
            elif (
                pd.api.types.is_numeric_dtype(data[column])
                or data[column].nunique(dropna=True) <= _MAX_CATEGORICAL_LEVELS
            ):
                chosen.append(column)
            else:
                skipped_text.append(column)
        if skipped_ids:
            notes.append(f"Left out as identifiers: {', '.join(skipped_ids)}.")
        if skipped_empty:
            notes.append(f"Left out (no values at all): {', '.join(skipped_empty)}.")
        if skipped_text:
            notes.append(
                f"Left out (text with more than {_MAX_CATEGORICAL_LEVELS} distinct values): "
                f"{', '.join(skipped_text)}. Name them in columns to include them."
            )
        columns = chosen
    else:
        columns = [resolve_column(data, c) for c in columns]
        empty = [c for c in columns if bool(cast("pd.Series", data[c]).isna().all())]
        if empty:
            # tableone's chi-square test fails on them with "observed has size 0".
            raise ValueError(f"column(s) with no values at all: {empty}; leave them out")
    if not columns:
        raise ValueError("no columns to summarise")
    if categorical is None:
        categorical = [c for c in columns if not pd.api.types.is_numeric_dtype(data[c])]
    else:
        categorical = [resolve_column(data, c) for c in categorical]
    nonnormal = [resolve_column(data, c) for c in nonnormal or []]
    for column in categorical:
        data[column] = as_category(cast("pd.Series", data[column]))
        unknown = unknown_labels(cast("pd.Series", data[column]))
        if unknown:
            labels = ", ".join(repr(u) for u in unknown)
            notes.append(
                f"{column}: {labels} kept as a category of its own (a row in the table"
                + (" and part of its test" if group is not None else "")
                + "), not counted as missing. To leave those patients out instead, "
                f"filter with where=['{column} != {unknown[0]}'] (this drops the rows "
                "from the whole table)."
            )

    sizes: dict[str, int] = {}
    if group is not None:
        data[group] = as_category(cast("pd.Series", data[group]))
        missing_group = int(data[group].isna().sum())
        if missing_group:
            notes.append(f"{missing_group} rows without a value in {group} are not in any group.")
        counts = cast("pd.Series", data[group].value_counts())
        sizes = {str(k): int(v) for k, v in counts.sort_index().items()}
        if len(sizes) < 2:
            raise ValueError(f"{group} has fewer than two groups; nothing to compare")

    table = TableOne(
        data,
        columns=columns,
        categorical=categorical,
        nonnormal=nonnormal,
        groupby=group,
        pval=group is not None,
        htest_name=group is not None,
        # Missing values are counted in the Missing column, not shown as a level:
        # "None" can be a real answer (no relapse, no medication).
        include_null=False,
    )
    return TableOneFit(
        table=table,
        columns=columns,
        categorical=categorical,
        nonnormal=nonnormal,
        groupby=group,
        group_sizes=sizes,
        n=len(data),
        notes=notes,
    )
