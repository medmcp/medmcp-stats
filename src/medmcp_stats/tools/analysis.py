"""Tools: describe a table and run statistical tests on it."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict, cast

import pandas as pd

from medmcp_stats.engine import inference
from medmcp_stats.engine.data import (
    FEW_ROWS_KEPT,
    as_category,
    group_column_questions,
    long_format,
    natural_order,
    output_file,
    refuses_overwriting_inputs,
    where_mask,
    writable_output,
)
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    col,
    load,
    num,
    p_text,
    questions,
    records,
    sidecars,
    table_notes,
    write_csv,
)

# ---------------------------------------------------------------------- describe


class DescribeResult(TypedDict):
    """Column overview of a table, optionally per group.

    Attributes:
        n_rows: Rows after filtering.
        n_columns: Number of columns.
        group_by: The grouping column, ``"groups"`` for groups defined by
            conditions, or None when not grouped.
        groups: Per group: label, n_rows and (for ``groups``) its definition;
            empty when not grouped.
        columns: Per column (and per group when grouped): type, n, missing,
            unique, summary or level counts.
        summary_path: The overview as CSV.
        sidecar_paths: The ``.json`` sidecar of the CSV (sources and settings).
        notes: How the groups were formed (rows without a group, rows in two).
        table_notes: How the table was read (header row, decimal commas, empty
            or unnamed columns) and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    n_rows: int
    n_columns: int
    group_by: str | None
    groups: list[dict[str, object]]
    columns: list[dict[str, object]]
    summary_path: str
    sidecar_paths: list[str]
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


_MISSING_GROUP = "(missing)"


def _group_parts(
    frame: pd.DataFrame,
    group_by: str | None,
    groups: dict[str, str | list[str]] | None,
) -> tuple[str | None, list[tuple[str, pd.DataFrame, str]], list[str], list[str]]:
    """Split *frame* into (label, rows, definition) parts; notes and questions."""
    notes: list[str] = []
    asks: list[str] = []
    if group_by and groups:
        raise ValueError("give group_by (a column) or groups (conditions), not both")
    if groups:
        masks: dict[str, pd.Series] = {}
        for label, conditions in groups.items():
            conds = [conditions] if isinstance(conditions, str) else list(conditions)
            masks[str(label)] = where_mask(frame, conds)
        parts = [
            (label, frame.loc[mask], " AND ".join([c] if isinstance(c, str) else c))
            for (label, mask), c in zip(masks.items(), groups.values(), strict=True)
        ]
        counts = pd.concat(list(masks.values()), axis=1).sum(axis=1)
        if (counts > 1).any():
            asks.append(
                f"{int((counts > 1).sum())} row(s) fall in more than one group and are "
                "counted in each. Should the groups be exclusive?"
            )
        if (counts == 0).any():
            notes.append(f"{int((counts == 0).sum())} row(s) are in none of the groups.")
            if (counts == 0).sum() >= FEW_ROWS_KEPT * len(frame):
                asks.append(
                    f"{int((counts == 0).sum())} of {len(frame)} rows are in none of the "
                    "groups. Is a group missing?"
                )
        empty = [label for label, mask in masks.items() if not mask.any()]
        if empty:
            asks.append(
                f"Group(s) {', '.join(map(repr, empty))} matched no rows. Check the "
                "conditions (spelling, case: istartswith ignores case)."
            )
        return "groups", parts, notes, asks
    if not group_by:
        return None, [], notes, asks
    column = col(frame, group_by)
    asks = group_column_questions(frame, column)
    if asks:
        return None, [], notes, asks
    series = cast("pd.Series", frame[column])
    labels = as_category(series)
    order = natural_order(labels.dropna().tolist())
    rest = frame.drop(columns=[column])
    parts = [(label, rest.loc[labels == label], "") for label in order]
    if series.isna().any():
        parts.append((_MISSING_GROUP, rest.loc[series.isna()], ""))
        notes.append(
            f"{int(series.isna().sum())} row(s) have no {column}; they are the group "
            f"{_MISSING_GROUP}."
        )
    return column, parts, notes, asks


@refuses_overwriting_inputs("table_path")
def describe_table(
    table_path: Path,
    where: list[str] | None = None,
    sheet: str | None = None,
    group_by: str | None = None,
    groups: dict[str, str | list[str]] | None = None,
    output_dir: Path | None = None,
) -> DescribeResult:
    """Summarise every column of a CSV/TSV/Excel table: type, missing values, summary.

    Use this first on a new table to see the column names, which columns are
    numeric or categorical, and how much is missing; it is also the data-quality
    (missingness) report of a clinical table. Numeric columns get mean, SD,
    median, IQR, range and skewness; categorical ones their level counts. Text columns
    with many distinct values (names, ids) are flagged, never listed.

    Per group: ``group_by`` names a column holding the groups (``"sex"``), and
    each group gets its own n, missingness and summaries. When the groups are only
    encoded in another column (ids like ``sub-tbi01`` / ``sub-control01``), define
    them with ``groups``: label -> filter condition(s), e.g. ``{"TBI":
    "participant_id startswith sub-tbi", "control": "participant_id startswith
    sub-control"}``. No splitting the file by hand. Grouping by an identifier
    column is not done; the result then asks the user (``questions``) and suggests
    the groups the id prefixes encode.

    Args:
        table_path: Absolute path to the table.
        where: Row filters (all must hold), e.g. ``["sex == F", "age >= 40",
            "participant_id startswith sub-tbi"]``. Operators: ``== != < <= > >=``,
            ``in`` / ``not in`` (comma list), ``startswith``, ``endswith``,
            ``contains``, ``matches`` (regex); each also ``not ...`` and
            case-insensitive with an ``i`` prefix (``istartswith``);
            ``<column> is missing`` / ``is not missing``.
        sheet: Excel sheet name.
        group_by: Column whose values are the groups.
        groups: Groups defined by filter conditions (label -> condition or list
            of conditions), instead of ``group_by``.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace (``<table>_describe.csv``).

    Returns:
        A :class:`DescribeResult`.
    """
    frame = load(table_path, sheet, where)
    by, parts, group_notes, group_asks = _group_parts(frame, group_by, groups)
    if parts:
        table = inference.describe_by_group([(label, rows) for label, rows, _ in parts])
    else:
        table = inference.describe_table(frame)
    stem = "describe" + (f"_by_{by}" if by else "")
    dest = output_file(output_dir, None, stem, ".csv", source=table_path)
    grouped = (
        "Grouped (group_by is set): show one table with a row per column and a block "
        "of columns per group (n, missing, median [IQR] or level counts), the group "
        "sizes first; skip identifier columns. "
        if by
        else ""
    )
    return DescribeResult(
        n_rows=len(frame),
        n_columns=frame.shape[1],
        group_by=by,
        groups=[
            {"group": label, "n_rows": len(rows), **({"definition": d} if d else {})}
            for label, rows, d in parts
        ],
        columns=[
            {k: v for k, v in row.items() if v not in (None, "")} for row in records(table, 3)
        ],
        summary_path=write_csv(table, dest),
        sidecar_paths=sidecars(
            [dest],
            tool="describe_table",
            sources=[table_path],
            parameters={"where": where, "sheet": sheet, "group_by": by, "groups": groups},
        ),
        notes=group_notes,
        table_notes=table_notes(frame),
        questions=questions(frame) + group_asks,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            + grouped
            + "Show a compact table: column, type, n, missing (and missing_pct), and the "
            "summary (median [IQR] for numeric, level counts for categorical). Point out "
            "columns with many missing values, columns that look ordinal (few distinct "
            "values) and clearly skewed ones (|skewness| > 1: prefer median [IQR] and "
            "non-parametric tests, or a log scale). These are hints; the user chooses. "
            "Relay every note.\n" + PRIVACY + "\n" + TABLE_NOTES_RULE + "\n"
            "NEXT ACTION: if questions is not empty, ask them (grouping was not applied "
            "when group_by is None but a grouping was asked for); otherwise ask which "
            "comparison or figure the user wants."
        ),
    )


# ------------------------------------------------------------------- assumptions


class AssumptionResult(TypedDict):
    """Normality and equal-variance checks.

    Attributes:
        groups: Group label -> n.
        paired: Whether the checks treat the data as paired.
        normality: Per group (or paired difference): test, statistic, p, skew, normal.
        equal_variance: Levene's test (independent groups only), or None.
        parametric_ok: Whether a parametric test looks appropriate.
        recommended_test: The test ``compare_groups`` would choose automatically.
        reason: Why.
        notes: Caveats.
        table_notes: How the table was read (header row, decimal commas, empty
            or unnamed columns) and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    groups: dict[str, int]
    paired: bool
    normality: list[dict[str, object]]
    equal_variance: dict[str, object] | None
    parametric_ok: bool
    recommended_test: str
    reason: str
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


def _groups(
    table_path: Path,
    y: str | list[str],
    x: str | None,
    subject: str | None,
    paired: bool,
    where: list[str] | None,
    sheet: str | None,
    order: list[str] | None,
) -> tuple[inference.GroupData, str, str, list[str], list[str]]:
    frame = load(table_path, sheet, where)
    if isinstance(y, list) and len(y) == 1:
        y = y[0]
    if isinstance(y, str) and x is None:
        raise ValueError("give the grouping column x, or several y columns to compare")
    data, value, group, sub = long_format(frame, y=y, x=x, subject=subject)
    if isinstance(y, list) and not paired and subject is None:
        sub = None
    if paired and isinstance(y, str) and sub is None:
        raise ValueError("paired data in one column need the subject column")
    if group is None:
        raise ValueError("give the grouping column x")
    gd = inference.group_data(data, value=value, group=group, subject=sub, order=order)
    return gd, value, group, table_notes(frame), questions(frame)


def check_assumptions(
    table_path: Path,
    y: str | list[str],
    x: str | None = None,
    subject: str | None = None,
    paired: bool = False,
    where: list[str] | None = None,
    sheet: str | None = None,
    order: list[str] | None = None,
) -> AssumptionResult:
    """Check whether a parametric test (t-test, ANOVA) suits the data.

    Shapiro-Wilk normality per group (for paired data: of the differences) and
    Levene's test for equal variances, with the test these point to.

    Args:
        table_path: Absolute path to the table.
        y: Numeric outcome column, or several columns to compare (wide data).
        x: Grouping column (leave empty when ``y`` lists several columns).
        subject: Subject id column for paired data in long format.
        paired: Several ``y`` columns are repeated measures of each row.
        where: Row filters, e.g. ``["sex == F"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        order: Group order.

    Returns:
        An :class:`AssumptionResult`.
    """
    gd, _, _, notes, asks = _groups(table_path, y, x, subject, paired, where, sheet, order)
    checks = inference.check_assumptions(gd)
    variance: dict[str, object] | None = None
    if checks.variance_test:
        variance = {
            "test": checks.variance_test,
            "statistic": num(checks.variance_statistic),
            "p_value": num(checks.variance_p),
            "equal": checks.equal_variance,
        }
    size = cast("pd.Series", gd.frame.groupby("group").size())
    sizes = {str(g): int(n) for g, n in size.to_dict().items()}
    return AssumptionResult(
        groups={g: sizes.get(g, 0) for g in gd.order},
        paired=gd.paired,
        normality=records(checks.normality),
        equal_variance=variance,
        parametric_ok=checks.parametric_ok,
        recommended_test=inference.TEST_NAMES[checks.recommended],
        reason=checks.reason,
        notes=checks.notes,
        table_notes=notes,
        questions=asks,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report per group: n, Shapiro-Wilk p and whether normality holds; then Levene's "
            "p if present; then the recommended test and the reason. Relay the notes. Make "
            "clear these checks inform the choice; the user decides.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer compare_groups with the recommended test, and a qq figure "
            "(make_figure kind='qq') to inspect normality visually."
        ),
    )


# ---------------------------------------------------------------------- compare


class CompareResult(TypedDict):
    """A group comparison.

    Attributes:
        test: The test run.
        reason: Why this test was used.
        paired: Whether the comparison was paired.
        statistic: e.g. ``"t(38) = 2.41"``.
        p_value: The p-value.
        p_text: The p-value as written in a paper.
        effect_size: Name and value.
        mean_difference: Mean of the first group minus the second, the estimate
            the CI belongs to (t-tests), with the direction and unit.
        mean_difference_ci95: 95 % CI of the mean difference (t-tests).
        groups: Per-group descriptives (n, mean, SD, SEM, median, IQR, range).
        posthoc: Pairwise comparisons (three or more groups).
        posthoc_test: The post-hoc procedure and correction.
        assumptions: Normality / variance summary.
        advisory: Non-binding notes about the choice.
        report_sentence: A results sentence for a manuscript.
        results_path: Descriptives, test and post-hoc tables as CSV.
        sidecar_paths: The ``.json`` sidecar of the CSV (sources and settings).
        table_notes: How the table was read (header row, decimal commas, empty
            or unnamed columns) and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    test: str
    reason: str
    paired: bool
    statistic: str
    p_value: float
    p_text: str
    effect_size: dict[str, object]
    mean_difference: dict[str, object] | None
    mean_difference_ci95: list[float | None] | None
    groups: list[dict[str, object]]
    posthoc: list[dict[str, object]]
    posthoc_test: str
    assumptions: dict[str, object]
    advisory: list[str]
    report_sentence: str
    results_path: str
    sidecar_paths: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


def _sentence(res: inference.Comparison, subject: str, scope: str) -> str:
    """A manuscript results sentence: "<subject> differed <scope> (test, stat, p, effect)"."""
    stat = (
        f"{res.statistic_name}({res.dof}) = {res.statistic:.2f}"
        if res.dof
        else (f"{res.statistic_name} = {res.statistic:.2f}")
    )
    parametric = res.method in (
        "ttest",
        "welch",
        "paired_ttest",
        "anova",
        "welch_anova",
        "rm_anova",
    )
    parts: list[str] = []
    for row in res.groups.to_dict("records"):
        if parametric:
            parts.append(f"{row['group']}: {row['mean']:.2f} ± {row['sd']:.2f} (n = {row['n']})")
        else:
            parts.append(
                f"{row['group']}: {row['median']:.2f} [{row['q1']:.2f}-{row['q3']:.2f}] "
                f"(n = {row['n']})"
            )
    verb = "differed" if res.p_value < inference.ALPHA else "did not differ significantly"
    summary = "mean ± SD" if parametric else "median [IQR]"
    diff = ""
    if res.mean_difference is not None and res.mean_difference_ci is not None:
        lo, hi = res.mean_difference_ci
        diff = f"mean difference {res.mean_difference:.2f} (95% CI {lo:.2f} to {hi:.2f}), "
    effect = (
        f"{res.effect_name} = {res.effect_size:.2f}"
        if res.effect_size is not None
        else "no effect size available"
    )
    return (
        f"{subject} {verb}{scope} ({res.test_name}, {stat}, {p_text(res.p_value)}, "
        f"{diff}{effect}); {summary}: " + "; ".join(parts) + "."
    )


@refuses_overwriting_inputs("table_path")
def compare_groups(
    table_path: Path,
    y: str | list[str],
    x: str | None = None,
    subject: str | None = None,
    paired: bool = False,
    method: inference.CompareMethod = "auto",
    posthoc: inference.PosthocMethod = "auto",
    p_adjust: inference.PAdjust = "holm",
    where: list[str] | None = None,
    sheet: str | None = None,
    order: list[str] | None = None,
    output_dir: Path | None = None,
) -> CompareResult:
    """Test whether a numeric variable differs between groups, with effect size.

    Two groups: t-test, Welch's t-test, Mann-Whitney U; paired: paired t-test,
    Wilcoxon signed-rank. Three or more: one-way ANOVA, Welch's ANOVA,
    Kruskal-Wallis; repeated: repeated-measures ANOVA, Friedman — followed by
    post-hoc pairwise tests (Tukey, Games-Howell, Dunn, or corrected pairwise
    tests). ``method="auto"`` chooses from normality and variance checks and says
    why; an explicit method is always honoured.

    Data layouts: long (``y`` numeric, ``x`` group, optional ``subject`` for
    repeated measures) or wide (``y`` a list of columns, e.g. ``["baseline",
    "month_12"]``, with ``paired=True`` when each row is one subject).

    Args:
        table_path: Absolute path to the table.
        y: Numeric outcome column, or several columns (wide data).
        x: Grouping column (empty for wide data).
        subject: Subject id column for repeated measures in long format.
        paired: Wide columns are repeated measures of each row.
        method: ``auto``, ``ttest``, ``welch``, ``mannwhitney``, ``paired_ttest``,
            ``wilcoxon``, ``anova``, ``welch_anova``, ``kruskal``, ``rm_anova``,
            ``friedman``.
        posthoc: ``auto``, ``tukey``, ``games_howell``, ``dunn``, ``pairwise``, ``none``.
        p_adjust: Correction for pairwise tests: ``holm``, ``bonferroni``, ``fdr_bh``,
            ``none``.
        where: Row filters, e.g. ``["sex == F", "age >= 40"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        order: Group order.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.

    Returns:
        A :class:`CompareResult`.
    """
    gd, value, group, notes, asks = _groups(table_path, y, x, subject, paired, where, sheet, order)
    res = inference.compare(gd, method=method, posthoc=posthoc, p_adjust=p_adjust)
    wide = group == "variable"
    value_label = "_vs_".join(gd.order) if wide else value
    group_label = "columns" if wide else group
    subject_text = " and ".join(gd.order) if wide else value
    if wide:
        scope = ""
    elif gd.paired:
        scope = f" across {group}"
    elif group.lower() in {"group", "groups"}:
        scope = " between groups"  # not "between Group groups"
    else:
        scope = f" between {group} groups"
    stat = (
        f"{res.statistic_name}({res.dof}) = {res.statistic:.3f}"
        if res.dof
        else (f"{res.statistic_name} = {res.statistic:.3f}")
    )
    stem = f"compare_{value_label}_by_{group_label}"
    test_table = pd.DataFrame(
        [
            {
                "test": res.test_name,
                "statistic": res.statistic_name,
                "value": res.statistic,
                "df": res.dof,
                "p_value": res.p_value,
                "effect_size": res.effect_name,
                "effect": res.effect_size,
                "reason": res.reason,
            }
        ]
    )
    dest = output_file(output_dir, None, stem, ".csv")
    with writable_output(dest).open("w") as fh:
        fh.write("# test\n")
        test_table.to_csv(fh, index=False)
        fh.write("\n# groups\n")
        res.groups.to_csv(fh, index=False)
        if res.posthoc is not None:
            fh.write(f"\n# post-hoc: {res.posthoc_name}\n")
            res.posthoc.to_csv(fh, index=False)
    sidecar_paths = sidecars(
        [dest],
        tool="compare_groups",
        sources=[table_path],
        parameters={
            "y": y,
            "x": x,
            "subject": subject,
            "paired": paired,
            "method": method,
            "test": res.test_name,
            "posthoc": posthoc,
            "p_adjust": p_adjust,
            "where": where,
            "sheet": sheet,
            "order": order,
        },
    )
    ci = list(res.mean_difference_ci) if res.mean_difference_ci else None
    checks = res.assumptions
    posthoc_label = ""
    if res.posthoc_name:
        correction = (
            "adjusted within the procedure"
            if res.p_adjust == "built in"
            else f"{inference.ADJUST_NAMES[res.p_adjust]} correction"
        )
        posthoc_label = f"{res.posthoc_name} ({correction})"
    return CompareResult(
        test=res.test_name,
        reason=res.reason,
        paired=res.paired,
        statistic=stat,
        p_value=res.p_value,
        p_text=p_text(res.p_value),
        effect_size={"name": res.effect_name, "value": num(res.effect_size, 3)},
        mean_difference=(
            {
                "estimate": num(res.mean_difference, 4),
                "direction": f"{gd.order[0]} minus {gd.order[1]}",
                "unit": f"the unit of {subject_text}",
            }
            if res.mean_difference is not None and len(gd.order) == 2
            else None
        ),
        mean_difference_ci95=[num(c, 4) for c in ci] if ci else None,
        groups=records(res.groups, 3),
        posthoc=records(res.posthoc) if res.posthoc is not None else [],
        posthoc_test=posthoc_label,
        assumptions={
            "parametric_ok": checks.parametric_ok,
            "normality": records(
                cast("pd.DataFrame", checks.normality[["group", "n", "p_value", "normal"]])
            ),
            "equal_variance": checks.equal_variance,
            "levene_p": num(checks.variance_p),
            "notes": checks.notes,
        },
        advisory=res.advisory,
        report_sentence=_sentence(res, subject_text, scope),
        results_path=str(dest),
        sidecar_paths=sidecar_paths,
        table_notes=notes,
        questions=asks,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "State the test and why it was used, then statistic, p_text and effect size. "
            "Show the per-group table (n, mean ± SD or median [IQR]). For two groups never "
            "stop at the p-value: give the size of the difference — the mean_difference "
            "with its direction and mean_difference_ci95 in the variable's unit (t-tests), "
            "or the medians — and the effect size by name (Cohen's d, rank-biserial r), "
            "and say how large it is in plain words. Cohen's 0.2 / 0.5 / 0.8 (d) and "
            "0.1 / 0.3 / 0.5 (r) are conventions, not rules; with large samples a tiny "
            "difference is significant, so say when a significant difference is "
            "negligible (e.g. d below 0.2, or about one year of age) and leave clinical "
            "relevance to the user. If the groups differ in composition (e.g. sex-specific "
            "diagnoses, different sites or disease types), say the difference may be "
            "confounded and offer regress to adjust. With post-hoc results, "
            "list each pair with its adjusted p-value. Relay every advisory verbatim. Offer "
            "the report_sentence as a draft for the manuscript.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer a figure with make_figure (e.g. box or strip with "
            "significance='stars') using the same test."
        ),
    )


# ------------------------------------------------------------------ correlation


class CorrelationResult(TypedDict):
    """A correlation.

    Attributes:
        method: pearson, spearman or kendall.
        reason: Why this method was used.
        n: Complete observations.
        r: Coefficient.
        ci95: 95 % confidence interval.
        p_value: Two-sided p-value.
        p_text: The p-value as written in a paper.
        covariates: Variables partialled out.
        advisory: Non-binding notes.
        report_sentence: A results sentence for a manuscript.
        table_notes: How the table was read (header row, decimal commas, empty
            or unnamed columns) and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    method: str
    reason: str
    n: int
    r: float | None
    ci95: list[float | None]
    p_value: float
    p_text: str
    covariates: list[str]
    advisory: list[str]
    report_sentence: str
    table_notes: list[str]
    questions: list[str]
    _render: str


def correlate(
    table_path: Path,
    x: str,
    y: str,
    method: inference.CorrMethod = "auto",
    covariates: list[str] | None = None,
    where: list[str] | None = None,
    sheet: str | None = None,
) -> CorrelationResult:
    """Correlate two numeric columns (Pearson, Spearman, Kendall), optionally partial.

    ``method="auto"`` uses Spearman for ordinal or non-normal data and Pearson
    otherwise, and says why. With ``covariates``, the partial correlation
    controls for them (e.g. age).

    Args:
        table_path: Absolute path to the table.
        x: First numeric column.
        y: Second numeric column.
        method: ``auto``, ``pearson``, ``spearman`` or ``kendall``.
        covariates: Columns to control for (partial correlation).
        where: Row filters, e.g. ``["subtype == RRMS"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.

    Returns:
        A :class:`CorrelationResult`.
    """
    frame = load(table_path, sheet, where)
    xc, yc = col(frame, x), col(frame, y)
    covs = [col(frame, c) for c in covariates or []]
    res = inference.correlate(frame, xc, yc, method=method, covariates=covs)
    symbol = {"pearson": "r", "spearman": "ρ", "kendall": "τ"}[res.method]
    name = {"pearson": "Pearson", "spearman": "Spearman", "kendall": "Kendall"}[res.method]
    partial = f", controlling for {', '.join(covs)}" if covs else ""
    sentence = (
        f"{xc} and {yc} were {'' if res.p_value < inference.ALPHA else 'not significantly '}"
        f"correlated ({name}{' partial' if covs else ''} {symbol} = {res.r:.2f}, "
        f"95% CI {res.ci95[0]:.2f} to {res.ci95[1]:.2f}, {p_text(res.p_value)}, "
        f"n = {res.n}{partial})."
    )
    return CorrelationResult(
        method=res.method,
        reason=res.reason,
        n=res.n,
        r=num(res.r, 4),
        ci95=[num(res.ci95[0], 4), num(res.ci95[1], 4)],
        p_value=res.p_value,
        p_text=p_text(res.p_value),
        covariates=covs,
        advisory=res.advisory,
        report_sentence=sentence,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Report method and why, coefficient with 95% CI, p_text and n. Relay every "
            "advisory. Correlation does not imply causation; say so only if the user "
            "draws a causal conclusion. Offer the report_sentence as a draft.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer a scatter figure (make_figure kind='scatter' with the "
            "same correlation method)."
        ),
    )


# ------------------------------------------------------------------ contingency


class ContingencyResult(TypedDict):
    """Association between two categorical columns.

    Attributes:
        test: The test run.
        reason: Why.
        observed: Counts table (rows x columns).
        expected: Expected counts under independence.
        statistic: Chi-square statistic with df, or "" for Fisher.
        p_value: The p-value.
        p_text: The p-value as written in a paper.
        cramers_v: Cramér's V effect size.
        odds_ratio: Odds ratio with 95 % CI (2x2 only).
        report_sentence: A results sentence for a manuscript.
        advisory: Non-binding notes.
        results_path: The tables as CSV.
        sidecar_paths: The ``.json`` sidecar of the CSV (sources and settings).
        table_notes: How the table was read (header row, decimal commas, empty
            or unnamed columns) and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    test: str
    reason: str
    observed: dict[str, dict[str, int]]
    expected: dict[str, dict[str, float | None]]
    statistic: str
    p_value: float
    p_text: str
    cramers_v: float | None
    odds_ratio: dict[str, object] | None
    report_sentence: str
    advisory: list[str]
    results_path: str
    sidecar_paths: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def contingency_test(
    table_path: Path,
    rows: str,
    columns: str,
    method: inference.ContingencyMethod = "auto",
    where: list[str] | None = None,
    sheet: str | None = None,
    output_dir: Path | None = None,
) -> ContingencyResult:
    """Test association between two categorical columns (chi-square or Fisher's exact).

    E.g. sex by treatment response, or relapse (yes/no) by subtype. ``auto``
    uses Fisher's exact test for a 2x2 table with small expected counts and
    chi-square otherwise. Reports Cramér's V and, for 2x2 tables, the odds ratio.

    Args:
        table_path: Absolute path to the table.
        rows: Categorical column for the table rows.
        columns: Categorical column for the table columns.
        method: ``auto``, ``chi2`` or ``fisher``.
        where: Row filters.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.

    Returns:
        A :class:`ContingencyResult`.
    """
    frame = load(table_path, sheet, where)
    rc, cc = col(frame, rows), col(frame, columns)
    res = inference.contingency(frame, rc, cc, method=method)
    dest = output_file(output_dir, None, f"contingency_{rc}_by_{cc}", ".csv")
    with writable_output(dest).open("w") as fh:
        fh.write("# observed\n")
        res.observed.to_csv(fh)
        fh.write("\n# expected\n")
        res.expected.round(3).to_csv(fh)
    sidecar_paths = sidecars(
        [dest],
        tool="contingency_test",
        sources=[table_path],
        parameters={
            "rows": rc,
            "columns": cc,
            "method": method,
            "test": res.test_name,
            "where": where,
            "sheet": sheet,
        },
    )
    observed = {
        str(r): {str(c): int(v) for c, v in row.items()}
        for r, row in res.observed.to_dict("index").items()
    }
    expected = {
        str(r): {str(c): num(float(v), 2) for c, v in row.items()}
        for r, row in res.expected.to_dict("index").items()
    }
    odds: dict[str, object] | None = None
    if res.odds_ratio is not None and res.odds_ratio_ci is not None:
        odds = {
            "value": num(res.odds_ratio, 3),
            "ci95": [num(res.odds_ratio_ci[0], 3), num(res.odds_ratio_ci[1], 3)],
        }
    statistic = f"χ²({res.dof}) = {res.statistic:.3f}" if res.statistic is not None else ""
    parts = [res.test_name, *([statistic] if statistic else []), p_text(res.p_value)]
    parts.append(f"Cramér's V = {res.cramers_v:.2f}")
    if res.odds_ratio is not None and res.odds_ratio_ci is not None:
        parts.append(
            f"odds ratio {res.odds_ratio:.2f} (95% CI {res.odds_ratio_ci[0]:.2f} to "
            f"{res.odds_ratio_ci[1]:.2f})"
        )
    associated = (
        "were associated"
        if res.p_value < inference.ALPHA
        else ("were not significantly associated")
    )
    sentence = (
        f"{rc} and {cc} {associated} ({', '.join(parts)}; "
        f"n = {int(res.observed.to_numpy().sum())})."
    )
    return ContingencyResult(
        test=res.test_name,
        reason=res.reason,
        observed=observed,
        expected=expected,
        statistic=statistic,
        p_value=res.p_value,
        p_text=p_text(res.p_value),
        cramers_v=num(res.cramers_v, 3),
        odds_ratio=odds,
        report_sentence=sentence,
        advisory=res.advisory,
        results_path=str(dest),
        sidecar_paths=sidecar_paths,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Show the observed counts table, then the test and why, the statistic, p_text, "
            "Cramér's V, and the odds ratio with 95% CI when present. Relay every "
            "advisory. Offer the report_sentence as a draft.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer a bar figure of the proportions or a related comparison."
        ),
    )
