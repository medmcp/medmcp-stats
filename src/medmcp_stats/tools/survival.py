"""Tool: Kaplan-Meier survival from a table, with the curve, and a Cox model."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict, cast

import pandas as pd

from medmcp_stats.engine.cox import fit_cox
from medmcp_stats.engine.data import (
    output_file,
    refuses_overwriting_inputs,
    resolve_column,
    resolve_reference,
)
from medmcp_stats.engine.survival import fit_survival, plot_survival, survival_data
from medmcp_stats.tools._common import (
    ANALYSIS_TABLE_RULE,
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    num,
    p_text,
    questions,
    records,
    sidecars,
    table_notes,
    write_analysis_table,
    write_csv,
)


class SurvivalResult(TypedDict):
    """Kaplan-Meier estimates, the log-rank test, the curve, and optionally a Cox model.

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
        cox: The Cox model (None unless requested): n, events, and per term the
            hazard ratio with its 95% CI, p-value and proportional-hazards test p.
        cox_path: The Cox table as CSV (``covariate, hazard_ratio, ci_low,
            ci_high, coef, se, p_value, ph_test_p``), readable by ``forest_plot``.
        vif: Variance inflation factor per Cox term (None unless ``vif``).
        vif_path: The VIFs as CSV (``term, vif``).
        analysis_table_path: The rows the model used with all their columns plus
            ``analysis_time`` and ``analysis_event`` (0/1), as CSV (None unless
            ``analysis_table``).
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        notes: How events and censoring were derived, which rows were left out,
            reference levels and Cox caveats.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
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
    cox: dict[str, object] | None
    cox_path: str | None
    vif: list[dict[str, object]] | None
    vif_path: str | None
    analysis_table_path: str | None
    sidecar_paths: list[str]
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def survival_analysis(
    table_path: Path,
    duration: str,
    event: str,
    event_values: list[str] | None = None,
    censor_duration: str | None = None,
    groups: str | None = None,
    covariates: list[str] | None = None,
    cox: bool = False,
    reference: dict[str, str] | None = None,
    vif: bool = False,
    analysis_table: bool = False,
    where: list[str] | None = None,
    sheet: str | None = None,
    time_unit: str = "days",
    title: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> SurvivalResult:
    """Survival from a table: Kaplan-Meier median, log-rank test, curve, and Cox hazard ratios.

    Use this for "median overall survival", "do group A live longer", "Kaplan-Meier
    curve". Works on the table directly (CSV/TSV/Excel). The event column may be
    0/1, yes/no, or text: give the values that mean the event happened with
    ``event_values`` (e.g. ``["Deceased"]``); every other value counts as censored
    and is listed in ``notes``. If censored rows keep their follow-up time in a
    separate column (alive / lost to follow-up), pass it as ``censor_duration``.
    Restrict to the groups to compare with ``where``, e.g.
    ``["MGMT in Methylated, Unmethylated"]``.

    For hazard ratios ("adjusted for age", "hazard ratio of MGMT") a Cox
    proportional-hazards model is fitted on the same rows when ``covariates`` are
    given or ``cox=True``: the ``groups`` column and the covariates (numeric as
    they are, text against its first level, or the level named in ``reference``,
    e.g. ``{"ms_type": "RRMS"}``). Each hazard ratio comes with lifelines'
    proportional-hazards test. ``vif=True`` adds variance inflation factors of
    the terms (collinearity, statsmodels). ``analysis_table=True`` writes the rows
    the model used. A log-transformed covariate (log lesion volume) or a time
    computed from dates is made first with medmcp-cohort ``transform_table``
    (``derive``). For a treatment that starts during follow-up use
    ``cox_time_varying``. All estimates from lifelines.

    Args:
        table_path: Absolute path to the table.
        duration: Column with the time to the event (or to censoring).
        event: Column saying whether the event happened.
        event_values: Values of ``event`` that mean the event happened.
        censor_duration: Column with the follow-up time of censored rows, used
            where ``duration`` is empty for them.
        groups: Column to compare (one curve per value, log-rank test; a term of
            the Cox model).
        covariates: Columns to adjust for in a Cox model (implies ``cox``).
        cox: Fit a Cox model even without covariates (hazard ratio of ``groups``).
        reference: Reference level per categorical column of the Cox model,
            e.g. ``{"ms_type": "RRMS"}``; a numeric column named here is treated
            as a category.
        vif: Add variance inflation factors of the Cox terms.
        analysis_table: Write the rows used (all columns plus the derived time
            and event) as CSV.
        where: Row filters, e.g. ``["MGMT in Methylated, Unmethylated"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        time_unit: Unit of the time columns, for the axis label.
        title: Figure title.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``km_<duration>[_by_<groups>]``); the summary, Cox, VIF and analysis
            tables add ``_summary.csv``, ``_cox.csv``, ``_vif.csv`` and
            ``_analysis_table.csv`` to it.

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
        covariates=covariates,
    )
    fit = fit_survival(data)
    stem = output_file(
        output_dir, filename, f"km_{duration}" + (f"_by_{groups}" if groups else ""), ""
    )
    files = plot_survival(fit, stem, time_label=f"Time ({time_unit})", title=title)
    summary_path = write_csv(fit.summary, stem.with_name(f"{stem.name}_summary.csv"))
    cox_result: dict[str, object] | None = None
    cox_path: str | None = None
    vif_rows: list[dict[str, object]] | None = None
    vif_path: str | None = None
    used = data.index
    if vif and not (cox or covariates):
        raise ValueError("vif needs a Cox model: give covariates or cox=True")
    if cox or covariates:
        covs = [str(c) for c in data.columns if c not in ("dur", "ev", "grp")]
        cox_fit = fit_cox(
            data,
            covariates=covs,
            group=resolve_column(frame, groups) if groups else None,
            reference=resolve_reference(frame, reference),
            vif=vif,
        )
        notes += cox_fit.notes
        used = cox_fit.rows
        if cox_fit.vif is not None:
            vif_rows = records(cox_fit.vif, 3)
            vif_path = write_csv(cox_fit.vif, stem.with_name(f"{stem.name}_vif.csv"))
        cox_path = write_csv(cox_fit.summary, stem.with_name(f"{stem.name}_cox.csv"))
        terms = records(cox_fit.summary, 4)
        for row, p, ph in zip(
            terms,
            cox_fit.summary["p_value"].tolist(),
            cox_fit.summary["ph_test_p"].tolist(),
            strict=True,
        ):
            row["p_value"] = num(p, 12)
            row["p_text"] = p_text(float(p))
            row["ph_test_p"] = num(ph, 4)
        cox_result = {"n": cox_fit.n, "events": cox_fit.events, "terms": terms}
    analysis_path: str | None = None
    if analysis_table:
        analysis_path = write_analysis_table(
            frame,
            used,
            {
                "analysis_time": cast("pd.Series", data["dur"]),
                "analysis_event": cast("pd.Series", data["ev"]).astype(int),
            },
            stem.with_name(f"{stem.name}_analysis_table.csv"),
        )
    sidecar_paths = sidecars(
        [files["png"], summary_path, cox_path, vif_path, analysis_path],
        tool="survival_analysis",
        sources=[table_path],
        parameters={
            "duration": duration,
            "event": event,
            "event_values": event_values,
            "censor_duration": censor_duration,
            "groups": groups,
            "covariates": covariates,
            "reference": reference,
            "vif": vif,
            "analysis_table": analysis_table,
            "cox": bool(cox or covariates),
            "where": where,
            "sheet": sheet,
            "time_unit": time_unit,
            "title": title,
        },
    )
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
        cox=cox_result,
        cox_path=cox_path,
        vif=vif_rows,
        vif_path=vif_path,
        analysis_table_path=analysis_path,
        sidecar_paths=sidecar_paths,
        notes=notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give n and events, then per group the median survival with its 95% CI "
            f"in {time_unit} (None = median not reached), then the log-rank result as "
            "logrank_p_text. Say how events and censoring were derived (every note). "
            "Give figure_path; the viewer shows the curve. Quote the caption as a draft "
            "legend. A log-rank test compares whole curves; it does not adjust for "
            "other factors. If a note starts with WARNING and names a censor_duration "
            "column, run again with it before answering.\n"
            "If cox is present: give its n and events, then per term the hazard ratio "
            "with 95% CI and p_text, read as the multiplicative change in the hazard "
            "(per unit, or against the reference level), holding the other terms fixed. "
            "Relay the notes about events per coefficient and the proportional-hazards "
            "test.\n"
            "If vif is present: give the VIF per term and relay the notes on it; a "
            "threshold (5 or 10) is a convention, not a test.\n"
            + ANALYSIS_TABLE_RULE
            + "\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer a different grouping, restricting the rows, a Cox model "
            "adjusting for covariates, or a forest plot of the hazard ratios "
            "(forest_plot on cox_path)."
        ),
    )
