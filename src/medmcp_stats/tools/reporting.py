"""Tools for the results section: adjust a family of p-values, draw a forest plot."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict, cast

import pandas as pd

from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs, resolve_column
from medmcp_stats.engine.reporting import (
    METHOD_NAMES,
    AdjustMethod,
    Scale,
    adjust,
    forest_data,
    parse_pvalues,
    plot_forest,
)
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    p_text,
    questions,
    records,
    sidecars,
    table_notes,
    write_csv,
)

# Above this many tests the per-test list is left to the CSV.
_MAX_LISTED = 40


class AdjustResult(TypedDict):
    """Adjusted p-values for one family of tests.

    Attributes:
        method: The correction, as written in a paper.
        alpha: Significance level the decisions use.
        n_tests: Size of the family (p-values adjusted together).
        n_significant_raw: Tests with raw p < alpha.
        n_significant_adjusted: Tests that remain significant after correction.
        tests: Per test: label, p, p_adjusted, significant (empty when there are
            more than 40; read results_path).
        results_path: CSV: the input rows with ``p_adjusted`` and ``significant``.
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        notes: Rows left out of the family and other caveats.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    method: str
    alpha: float
    n_tests: int
    n_significant_raw: int
    n_significant_adjusted: int
    tests: list[dict[str, object]]
    results_path: str
    sidecar_paths: list[str]
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def adjust_pvalues(
    table_path: Path | None = None,
    p_column: str | None = None,
    label_column: str | None = None,
    p_values: list[float] | None = None,
    labels: list[str] | None = None,
    method: AdjustMethod = "fdr_bh",
    alpha: float = 0.05,
    where: list[str] | None = None,
    sheet: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> AdjustResult:
    """Correct a family of p-values for multiple testing (FDR, Bonferroni, Holm).

    Use this when several outcomes, regions, biomarkers or regression terms were
    tested and the paper must report how many survive correction: "which of these
    20 associations hold after FDR?", "Bonferroni-correct these p-values". Give a
    results table with a p-value column (``table_path`` + ``p_column``, e.g. the
    CSV of a regression or of several ``compare_groups`` runs), or the numbers
    directly as ``p_values`` -- also when the user just types them in the chat
    ("my reviewer wants a Benjamini-Hochberg correction of these p-values"):
    never adjust them by hand in the answer. All p-values given are one family: leave out rows
    that do not belong (an intercept, a pre-specified primary outcome) with
    ``where``, e.g. ``["term != Intercept"]``. Post-hoc p-values from
    ``compare_groups`` are already corrected; do not correct them again.

    ``fdr_bh`` (Benjamini-Hochberg) controls the false discovery rate and suits
    exploratory screens; ``holm`` and ``bonferroni`` control the family-wise error
    rate (Holm is uniformly more powerful than Bonferroni); ``fdr_by`` controls the
    FDR under any dependence between the tests. Computed by statsmodels
    ``multipletests``.

    Args:
        table_path: Absolute path to a table with a p-value column.
        p_column: The p-value column of that table.
        label_column: Column naming each test (term, outcome, region).
        p_values: P-values given directly instead of a table.
        labels: Names for ``p_values``, in the same order.
        method: ``fdr_bh`` (default), ``holm``, ``bonferroni`` or ``fdr_by``.
        alpha: Significance level (default 0.05).
        where: Row filters for the table, e.g. ``["term != Intercept"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``<table>_<method>``, or ``pvalues_<method>`` for ``p_values``).

    Returns:
        An :class:`AdjustResult`.
    """
    if (table_path is None) == (p_values is None):
        raise ValueError("give either table_path with p_column, or p_values")
    read_notes: list[str] = []
    read_questions: list[str] = []
    if table_path is not None:
        if not p_column:
            raise ValueError("name the p-value column with p_column")
        frame = load(table_path, sheet, where)
        read_notes = table_notes(frame)
        read_questions = questions(frame)
        pcol = resolve_column(frame, p_column)
        lcol = resolve_column(frame, label_column) if label_column else None
        source: Path | None = Path(table_path)
    else:
        values = list(p_values or [])
        if labels is not None and len(labels) != len(values):
            raise ValueError("labels must have one entry per p-value")
        frame = pd.DataFrame(
            {"test": labels or [f"test_{i + 1}" for i in range(len(values))], "p": values}
        )
        pcol, lcol = "p", "test"
        source = None
    p, notes = parse_pvalues(cast("pd.Series", frame[pcol]))
    res = adjust(p, method, alpha)
    out = frame.copy()
    out["p_adjusted"] = res.p_adjusted.reindex(out.index)
    out["significant"] = res.reject.reindex(out.index)
    dest = output_file(
        output_dir, filename, method if source else f"pvalues_{method}", ".csv", source=source
    )
    tests: list[dict[str, object]] = []
    if len(p) <= _MAX_LISTED:
        listing = pd.DataFrame(
            {
                "label": (
                    frame.loc[p.index, lcol].astype(str)
                    if lcol
                    else pd.Series([str(i + 1) for i in range(len(p))], index=p.index)
                ),
                "p": p,
                "p_adjusted": res.p_adjusted,
                "significant": res.reject.astype(bool),
            }
        )
        tests = records(listing, 6)
    else:
        notes.append(f"{len(p)} tests: the per-test list is in results_path.")
    n_raw = int((p < alpha).sum())
    n_adj = int(res.reject.sum())
    name = METHOD_NAMES[method]
    return AdjustResult(
        method=name,
        alpha=alpha,
        n_tests=len(p),
        n_significant_raw=n_raw,
        n_significant_adjusted=n_adj,
        tests=tests,
        results_path=write_csv(out, dest),
        sidecar_paths=sidecars(
            [dest],
            tool="adjust_pvalues",
            sources=[table_path],
            parameters={
                "p_column": p_column,
                "label_column": label_column,
                "n_p_values": len(p_values) if p_values is not None else None,
                "method": method,
                "alpha": alpha,
                "where": where,
                "sheet": sheet,
            },
        ),
        notes=notes,
        table_notes=read_notes,
        questions=read_questions,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            f"Say: {n_adj} of {len(p)} tests remain significant at alpha = {alpha} after "
            f"{name} correction ({n_raw} before correction). If tests is not empty, show a "
            "table of label, p and p_adjusted (written like p values in a paper, e.g. "
            f"{p_text(0.0004)}), marking the significant ones; otherwise point to "
            "results_path. State that all p-values given were adjusted as one family, and "
            "relay every note. An FDR-adjusted p-value (q) is not a family-wise error "
            "rate; say which the method controls.\n" + PRIVACY + "\n" + TABLE_NOTES_RULE + "\n"
            "NEXT ACTION: offer a forest plot of the estimates with forest_plot."
        ),
    )


# ---------------------------------------------------------------- forest plot


class ForestResult(TypedDict):
    """A forest plot drawn from a results table.

    Attributes:
        n_rows: Estimates drawn.
        scale: ``difference`` (null line at 0) or ``ratio`` (null at 1, log axis).
        columns: The table columns used for label, estimate, CI and p.
        rows: What was drawn: label, estimate, ci_low, ci_high (and p).
        figure_path: The forest plot (PNG).
        files: The plot as PNG, SVG and PDF.
        sidecar_paths: The ``.json`` sidecar of the plot (one for all formats).
        caption: Draft figure legend.
        notes: Rows not drawn, the scale choice, and warnings.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    n_rows: int
    scale: str
    columns: dict[str, str]
    rows: list[dict[str, object]]
    figure_path: str
    files: dict[str, str]
    sidecar_paths: list[str]
    caption: str
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def forest_plot(
    table_path: Path,
    estimate: str | None = None,
    ci_low: str | None = None,
    ci_high: str | None = None,
    label: str | None = None,
    p_column: str | None = None,
    scale: Scale = "auto",
    drop_intercept: bool = True,
    where: list[str] | None = None,
    sheet: str | None = None,
    x_label: str | None = None,
    title: str | None = None,
    width: str | float = "onehalf",
    output_dir: Path | None = None,
    filename: str | None = None,
) -> ForestResult:
    """Draw a forest plot from a table of estimates with confidence intervals.

    Use this to show regression coefficients, odds ratios or hazard ratios with
    their 95% CIs as a figure: "forest plot of the regression", "plot the hazard
    ratios". It draws the numbers already in a results table, one row per term, and
    computes nothing; fit the model first (``regress`` writes ``term, coef,
    ci_low, ci_high, p_value``; the Cox table of ``survival_analysis`` writes
    ``covariate, hazard_ratio, ci_low, ci_high, p_value``; a lifelines Cox summary
    has ``covariate, exp(coef), exp(coef) lower 95%, exp(coef) upper 95%``). Columns
    left out are found by these usual names. The null line is at 1 on a log axis
    for ratios (``scale="ratio"``) and at 0 for differences and log-scale
    coefficients (``scale="difference"``); ``auto`` decides from the estimate
    column's name. Coefficients of a logistic or Cox model are log odds / log
    hazard ratios: draw them with null 0, or pick the exponentiated columns. Pick
    the terms with ``where``, e.g. ``["term in age, sex[T.M], lesion_volume"]``.

    Args:
        table_path: Absolute path to the results table (CSV/TSV/Excel).
        estimate: Column with the point estimates.
        ci_low: Column with the lower confidence limits.
        ci_high: Column with the upper confidence limits.
        label: Column naming each row (term, covariate, subgroup).
        p_column: Optional p-value column, printed beside each row.
        scale: ``auto``, ``difference`` (null 0) or ``ratio`` (null 1, log axis).
        drop_intercept: Leave out an intercept / const row (default True).
        where: Row filters, e.g. ``["term != age"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        x_label: X-axis label (default: the estimate column and "(95% CI)").
        title: Figure title (journals usually want none).
        width: ``single``, ``onehalf`` (default), ``double`` or a width in mm.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default ``<table>_forest``).

    Returns:
        A :class:`ForestResult`.
    """
    frame = load(table_path, sheet, where)
    data = forest_data(
        frame,
        label=label,
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        p_column=p_column,
        scale=scale,
        drop_intercept=drop_intercept,
    )
    stem = output_file(output_dir, filename, "forest", "", source=table_path)
    files = plot_forest(data, stem, x_label=x_label, title=title, width=width)
    sidecar_paths = sidecars(
        [files["png"]],
        tool="forest_plot",
        sources=[table_path],
        parameters={
            "columns": data.columns,
            "scale": data.scale,
            "drop_intercept": drop_intercept,
            "where": where,
            "sheet": sheet,
            "x_label": x_label,
            "title": title,
            "width": width,
        },
    )
    null = "1" if data.scale == "ratio" else "0"
    caption = (
        f"Forest plot of {len(data.rows)} estimates with 95% confidence intervals "
        f"(squares and horizontal lines); the dashed line marks no effect ({null})"
        + ("; ratio axis on a log scale." if data.scale == "ratio" else ".")
    )
    return ForestResult(
        n_rows=len(data.rows),
        scale=data.scale,
        columns=data.columns,
        rows=records(data.rows, 4),
        figure_path=files["png"],
        files=files,
        sidecar_paths=sidecar_paths,
        caption=caption,
        notes=data.notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give figure_path; the viewer shows the plot. Say which columns were drawn "
            "(columns) and the scale with its null line. Relay every note; if one starts "
            "with WARNING, say the estimate and interval columns may not belong together "
            "and ask before using the figure. The plot shows the table as given: it "
            "does not re-fit or adjust anything, and the intervals are whatever the "
            "table holds (say if their level is not stated). Quote the caption as a "
            "draft legend.\n" + PRIVACY + "\n" + TABLE_NOTES_RULE + "\n"
            "NEXT ACTION: offer to drop or reorder rows (where), relabel the axis, or "
            "adjust the p-values for multiple testing with adjust_pvalues."
        ),
    )
