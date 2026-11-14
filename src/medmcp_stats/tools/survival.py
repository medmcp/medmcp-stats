"""Tool: Kaplan-Meier survival from a table, with the curve."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from medmcp_stats.engine.data import output_file
from medmcp_stats.engine.survival import fit_survival, plot_survival, survival_data
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    num,
    p_text,
    records,
    table_notes,
    write_csv,
)


class SurvivalResult(TypedDict):
    """Kaplan-Meier estimates, the log-rank test, and the curve.

    Attributes:
        n: Rows used.
        events: Events among them (the rest are censored).
        summary: Per group: n, events, censored, median survival with its CI
            (None = not reached).
        logrank_p: Log-rank p-value across groups, None for one group.
        logrank_p_text: The p-value as written in a paper.
        logrank_statistic: Log-rank chi-square statistic.
        figure_path: The Kaplan-Meier curve (PNG) with numbers at risk.
        files: The curve as PNG, SVG and PDF.
        summary_path: The summary as CSV.
        caption: Draft figure legend.
        notes: How events and censoring were derived and which rows were left out.
        table_notes: How the table was read.
        _render: Mandatory display instructions for this result.
    """

    n: int
    events: int
    summary: list[dict[str, object]]
    logrank_p: float | None
    logrank_p_text: str | None
    logrank_statistic: float | None
    figure_path: str
    files: dict[str, str]
    summary_path: str
    caption: str
    notes: list[str]
    table_notes: list[str]
    _render: str


def survival_analysis(
    table_path: Path,
    output_dir: Path,
    duration: str,
    event: str,
    event_values: list[str] | None = None,
    censor_duration: str | None = None,
    groups: str | None = None,
    where: list[str] | None = None,
    sheet: str | None = None,
    time_unit: str = "days",
    title: str | None = None,
    filename: str | None = None,
) -> SurvivalResult:
    """Kaplan-Meier survival from a table: median survival, log-rank test, and the curve.

    Use this for "median overall survival", "do group A live longer", "Kaplan-Meier
    curve". Works on the table directly (CSV/TSV/Excel). The event column may be
    0/1, yes/no, or text: give the values that mean the event happened with
    ``event_values`` (e.g. ``["Deceased"]``); every other value counts as censored
    and is listed in ``notes``. If censored rows keep their follow-up time in a
    separate column (alive / lost to follow-up), pass it as ``censor_duration``.
    Restrict to the groups to compare with ``where``, e.g.
    ``["MGMT in Methylated, Unmethylated"]``.

    Args:
        table_path: Absolute path to the table.
        output_dir: Workspace directory for the curve and the summary CSV.
        duration: Column with the time to the event (or to censoring).
        event: Column saying whether the event happened.
        event_values: Values of ``event`` that mean the event happened.
        censor_duration: Column with the follow-up time of censored rows, used
            where ``duration`` is empty for them.
        groups: Column to compare (one curve per value, log-rank test).
        where: Row filters, e.g. ``["MGMT in Methylated, Unmethylated"]``.
        sheet: Excel sheet name.
        time_unit: Unit of the time columns, for the axis label.
        title: Figure title.
        filename: Output file stem.

    Returns:
        A :class:`SurvivalResult`.
    """
    frame = load(table_path, sheet, where)
    data, notes = survival_data(
        frame,
        duration=duration,
        event=event,
        event_values=event_values,
        censor_duration=censor_duration,
        groups=groups,
    )
    fit = fit_survival(data)
    stem_name = filename or f"km_{duration}" + (f"_by_{groups}" if groups else "")
    stem = output_file(output_dir, None, stem_name, "")
    files = plot_survival(fit, stem, time_label=f"Time ({time_unit})", title=title)
    summary_path = write_csv(fit.summary, stem.with_name(f"{stem.name}_summary.csv"))
    caption = (
        "Kaplan-Meier estimate of survival"
        + (f" by {groups}" if groups else "")
        + f" (n = {fit.n}, {fit.events} events); shaded bands are 95% confidence "
        "intervals, ticks mark censored observations, numbers at risk below the axis."
        + (f" Log-rank test {p_text(fit.logrank_p)}." if fit.logrank_p is not None else "")
    )
    return SurvivalResult(
        n=fit.n,
        events=fit.events,
        summary=records(fit.summary, 1),
        logrank_p=num(fit.logrank_p, 12),
        logrank_p_text=p_text(fit.logrank_p) if fit.logrank_p is not None else None,
        logrank_statistic=num(fit.logrank_statistic, 3),
        figure_path=files["png"],
        files=files,
        summary_path=summary_path,
        caption=caption,
        notes=notes,
        table_notes=table_notes(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give n and events, then per group the median survival with its 95% CI "
            f"in {time_unit} (None = median not reached), then the log-rank result as "
            "logrank_p_text. Say how events and censoring were derived (every note). "
            "Give figure_path; the viewer shows the curve. Quote the caption as a draft "
            "legend. A log-rank test compares whole curves; it does not adjust for "
            "other factors. If a note starts with WARNING and names a censor_duration "
            "column, run again with it before answering.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer a different grouping or restricting the rows."
        ),
    )
