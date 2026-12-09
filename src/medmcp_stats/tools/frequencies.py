"""Tool: counts and percentages of categorical columns."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs
from medmcp_stats.engine.frequencies import frequencies as count_frequencies
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    questions,
    records,
    sidecars,
    table_notes,
    write_csv,
)


class FrequencyResult(TypedDict):
    """Counts and percentages.

    Attributes:
        n: Rows counted (after filtering).
        columns: The columns counted.
        groupby: The grouping column, if any.
        groups: Group label -> n (empty without ``groupby``).
        top: The number of categories listed per column (None: all).
        frequencies: One row per column (and group) and category: rank, value,
            n, percent of all rows, percent of the non-missing rows, the number of
            categories and the total. ``(missing)`` counts empty or NA cells;
            ``(other: k categories)`` pools the categories beyond ``top``.
        csv_path: The same table as CSV.
        sidecar_paths: The ``.json`` sidecar of each written file (its sources
            and settings).
        notes: Categories that mean unknown, ties at the top-N cut, rows without a
            group.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    n: int
    columns: list[str]
    groupby: str | None
    groups: dict[str, int]
    top: int | None
    frequencies: list[dict[str, object]]
    csv_path: str
    sidecar_paths: list[str]
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def frequencies(
    table_path: Path,
    columns: list[str],
    groupby: str | None = None,
    top: int | None = None,
    where: list[str] | None = None,
    sheet: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> FrequencyResult:
    """Count the categories of one or more columns: n and % per value (value counts).

    Use this for "the five most common tumour types", "how many patients per
    site", "distribution of diagnoses", "frequency table of race by sex",
    "value counts". Never count with bash (``sort | uniq -c``) or a script.

    Each category gets its count, its percentage of all rows and its percentage
    of the non-missing rows, most frequent first (ties in label order). Empty or
    NA cells are their own ``(missing)`` row, so counts add up to n. Labels such
    as "Unknown" or "Not Reported" are real values in the table: they are
    counted as categories (a note names them), not as missing. ``top`` keeps the
    N most frequent categories and pools the rest into one ``(other: k
    categories)`` row. With ``groupby`` the counts and percentages are within
    each group (top-N per group). Counts only, no test: to compare the
    distribution between groups use ``contingency_test`` or ``table_one``.
    Computed by pandas ``value_counts``.

    Args:
        table_path: Absolute path to the table.
        columns: Categorical columns to count.
        groupby: Column to count within (e.g. ``sex``).
        top: Keep only the N most frequent categories per column (and group).
        where: Row filters, e.g. ``["sex == F"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``frequencies_<columns>``).

    Returns:
        A :class:`FrequencyResult`.
    """
    frame = load(table_path, sheet, where)
    res = count_frequencies(frame, columns, groupby=groupby, top=top)
    default = (
        "frequencies_" + "_".join(res.columns[:3]) + (f"_by_{res.groupby}" if res.groupby else "")
    )
    path = output_file(output_dir, filename, default, ".csv")
    csv_path = write_csv(res.table, path)
    sidecar_paths = sidecars(
        [csv_path],
        tool="frequencies",
        sources=[table_path],
        parameters={
            "columns": res.columns,
            "groupby": res.groupby,
            "top": top,
            "where": where,
            "sheet": sheet,
        },
    )
    return FrequencyResult(
        n=res.n,
        columns=res.columns,
        groupby=res.groupby,
        groups=res.group_sizes,
        top=top,
        frequencies=records(res.table, 1),
        csv_path=csv_path,
        sidecar_paths=sidecar_paths,
        notes=res.notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Show the counts as a table: value, n and percent (of all rows; give "
            "percent_of_non_missing too when there is a (missing) row), in the order "
            "given, with the total n. With top, say the list is the top N of "
            "n_categories and give the (other) row. With groupby, say the percentages "
            "are within each group. Relay every note; in particular say that "
            "'Unknown' / 'Not Reported' categories were counted as categories, not as "
            "missing. Give csv_path. These are counts, not a test: do not call "
            "a difference between groups significant from them.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer contingency_test (or table_one with groupby) to compare "
            "the distribution between groups."
        ),
    )
