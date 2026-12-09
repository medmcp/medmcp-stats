"""Tool: impute missing numeric values in a table."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs
from medmcp_stats.engine.impute import METHOD_NAMES, ImputeMethod, impute_table
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    questions,
    sidecars,
    table_notes,
    write_csv,
)


class ImputeResult(TypedDict):
    """An imputed copy of the table.

    Attributes:
        imputed_path: The table with the imputed values (CSV); pass it as
            ``table_path`` to the next tool.
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        method: The imputation method, as written in a paper.
        n_rows: Rows in the imputed table (after filtering).
        columns: The columns imputed.
        filled: Column -> number of values imputed (only where > 0).
        total_filled: Total values imputed.
        notes: Columns not imputed and why.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    imputed_path: str
    sidecar_paths: list[str]
    method: str
    n_rows: int
    columns: list[str]
    filled: dict[str, int]
    total_filled: int
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def impute(
    table_path: Path,
    method: ImputeMethod = "median",
    columns: list[str] | None = None,
    n_neighbors: int = 5,
    where: list[str] | None = None,
    sheet: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> ImputeResult:
    """Fill missing numeric values in a table (scikit-learn) and write an imputed copy.

    Imputation changes the data: propose it explicitly, and only when the user
    agrees. ``median`` is usually safer than ``mean`` for skewed clinical values;
    ``knn`` takes the mean of the most similar rows (on the imputed columns,
    unscaled). The original table is not changed; the imputed copy is written to
    ``results/medmcp/stats/<table>_imputed.csv`` (or ``output_dir``) and is the
    ``table_path`` for the analysis that follows. With
    ``where`` only the matching rows are imputed and written.

    Args:
        table_path: Absolute path to the table.
        method: ``median``, ``mean``, ``most_frequent`` or ``knn``.
        columns: Numeric columns to impute (default: all numeric columns except
            identifier columns).
        n_neighbors: Neighbours for ``knn``.
        where: Row filters.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default ``<table>_imputed``).

    Returns:
        An :class:`ImputeResult`.
    """
    frame = load(table_path, sheet, where)
    res = impute_table(frame, method=method, columns=columns, n_neighbors=n_neighbors)
    dest = output_file(output_dir, filename, "imputed", ".csv", source=table_path)
    nonzero = {column: count for column, count in res.filled.items() if count > 0}
    return ImputeResult(
        imputed_path=write_csv(res.frame, dest),
        sidecar_paths=sidecars(
            [dest],
            tool="impute",
            sources=[table_path],
            parameters={
                "method": method,
                "columns": res.columns,
                "n_neighbors": n_neighbors if method == "knn" else None,
                "where": where,
                "sheet": sheet,
            },
        ),
        method=METHOD_NAMES[method] + (f" (k = {n_neighbors})" if method == "knn" else ""),
        n_rows=len(res.frame),
        columns=res.columns,
        filled=nonzero,
        total_filled=sum(res.filled.values()),
        notes=res.notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report the method, total_filled and the filled count per column, and relay "
            "the notes. Say clearly that these values are imputed, not measured, and "
            "that results computed on imputed_path depend on this choice; a paper must "
            "state it.\n" + PRIVACY + "\n" + TABLE_NOTES_RULE + "\n"
            "NEXT ACTION: continue the analysis with imputed_path as table_path, or "
            "compare with the complete-case result on the original table."
        ),
    )
