"""Tool: publication-style Table 1 from a table."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs, writable_output
from medmcp_stats.engine.table_one import table_one as build_table_one
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    questions,
    sidecars,
    table_notes,
)


class TableOneResult(TypedDict):
    """A Table 1.

    Attributes:
        n: Rows summarised (after filtering).
        groupby: The stratifying column, if any.
        groups: Group label -> n (empty without ``groupby``).
        columns: The variables in the table.
        categorical: Variables given as n (%).
        nonnormal: Variables given as median [Q1,Q3].
        table: The Table 1 as Markdown.
        csv_path: The Table 1 as CSV.
        markdown_path: The Table 1 as Markdown file.
        sidecar_paths: The ``.json`` sidecar of the CSV and Markdown (one, as
            they share a stem): sources and settings.
        notes: Columns left out and rows without a group.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    n: int
    groupby: str | None
    groups: dict[str, int]
    columns: list[str]
    categorical: list[str]
    nonnormal: list[str]
    table: str
    csv_path: str
    markdown_path: str
    sidecar_paths: list[str]
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def table_one(
    table_path: Path,
    groupby: str | None = None,
    columns: list[str] | None = None,
    categorical: list[str] | None = None,
    nonnormal: list[str] | None = None,
    where: list[str] | None = None,
    sheet: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> TableOneResult:
    """Build a Table 1 (patient characteristics) from a table, optionally by group.

    Use this for "Table 1", "baseline characteristics", "demographics by group".
    Numeric variables are given as mean (SD), or median [Q1,Q3] for the ones named
    in ``nonnormal`` (skewed or ordinal, e.g. EDSS); categorical ones as n (%),
    with the missing count per variable. With ``groupby`` the table gets a column
    per group, a p-value per variable and the test tableone used (Welch's t-test
    or ANOVA, Kruskal-Wallis for ``nonnormal``, chi-square or Fisher's exact).
    Computed by tableone. Works on any CSV/TSV/Excel table, e.g. the
    ``clinical_path`` that medmcp-cohort's ``export_cohort`` writes.

    Args:
        table_path: Absolute path to the table.
        groupby: Column to stratify by (e.g. ``sex``, ``treatment``).
        columns: Variables to include (default: numeric columns and categorical
            columns with at most 20 levels, without identifier columns).
        categorical: Columns to count as n (%) although numeric (e.g. a 0/1 code).
        nonnormal: Numeric columns to give as median [Q1,Q3] and test with
            Kruskal-Wallis.
        where: Row filters, e.g. ``["age >= 18"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default ``table1`` or
            ``table1_by_<group>``); ``.csv`` and ``.md`` are added.

    Returns:
        A :class:`TableOneResult`.
    """
    frame = load(table_path, sheet, where)
    fit = build_table_one(
        frame, columns=columns, groupby=groupby, categorical=categorical, nonnormal=nonnormal
    )
    rendered = fit.table.tableone
    stem = output_file(
        output_dir, filename, "table1" + (f"_by_{fit.groupby}" if fit.groupby else ""), ""
    )
    csv_path = stem.with_suffix(".csv")
    markdown_path = stem.with_suffix(".md")
    writable_output(markdown_path)
    rendered.to_csv(writable_output(csv_path))
    markdown = str(fit.table.tabulate(tablefmt="github"))
    writable_output(markdown_path).write_text(markdown + "\n")
    sidecar_paths = sidecars(
        [csv_path],
        tool="table_one",
        sources=[table_path],
        parameters={
            "groupby": fit.groupby,
            "columns": fit.columns,
            "categorical": fit.categorical,
            "nonnormal": fit.nonnormal,
            "where": where,
            "sheet": sheet,
        },
    )
    return TableOneResult(
        n=fit.n,
        groupby=fit.groupby,
        groups=fit.group_sizes,
        columns=fit.columns,
        categorical=fit.categorical,
        nonnormal=fit.nonnormal,
        table=markdown,
        csv_path=str(csv_path),
        markdown_path=str(markdown_path),
        sidecar_paths=sidecar_paths,
        notes=fit.notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Show the table as given (Markdown). Say n and, if grouped, the groups with "
            "their n. Relay every note. If there is a P-Value column: the p-values are "
            "unadjusted, one test per row, and mean (SD) rows are tested as if normal; "
            "offer nonnormal for skewed or ordinal variables (median [Q1,Q3], "
            "Kruskal-Wallis).\n" + PRIVACY + "\n" + TABLE_NOTES_RULE + "\n"
            "NEXT ACTION: offer a comparison of a key variable between the groups "
            "(compare_groups) or a model adjusting for the others (regress)."
        ),
    )
