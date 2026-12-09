"""Tool: Cox model with time-varying covariates (a treatment started during follow-up)."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict, cast

import pandas as pd

from medmcp_stats.engine.data import (
    as_category,
    numeric,
    output_file,
    read_table,
    refuses_overwriting_inputs,
    resolve_column,
    resolve_reference,
)
from medmcp_stats.engine.survival import event_indicator
from medmcp_stats.engine.time_varying import (
    EVENT,
    ID,
    RESERVED,
    START,
    STOP,
    TIME,
    fit_time_varying,
    intervals_from_periods,
)
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    num,
    p_text,
    questions,
    records,
    sidecars,
    table_notes,
    write_csv,
)

_DATES = (
    " Times must be numbers on one scale (e.g. days since baseline); compute them "
    "from dates first with medmcp-cohort transform_table (days_between)."
)


class TimeVaryingResult(TypedDict):
    """Hazard ratios from a Cox model on start/stop intervals.

    Attributes:
        subjects: Subjects in the model.
        intervals: Start/stop intervals (rows) in the model.
        events: Events among them.
        terms: Per term: hazard_ratio with 95% CI (ci_low, ci_high), coef, se,
            p_value and p_text.
        cox_path: The terms as CSV (``covariate, hazard_ratio, ci_low, ci_high,
            coef, se, p_value``), readable by ``forest_plot``.
        intervals_path: The start/stop table the model used (one row per subject
            and interval) as CSV.
        vif: Variance inflation factor per term (None unless ``vif``).
        vif_path: The VIFs as CSV (``term, vif``).
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        notes: Rows and periods left out or merged, reference levels, caveats.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    subjects: int
    intervals: int
    events: int
    terms: list[dict[str, object]]
    cox_path: str
    intervals_path: str
    vif: list[dict[str, object]] | None
    vif_path: str | None
    sidecar_paths: list[str]
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


def _times(frame: pd.DataFrame, column: str) -> pd.Series:
    """A time column as numbers, with the hint for dates."""
    try:
        return numeric(frame, column)
    except ValueError as exc:
        raise ValueError(f"{exc}{_DATES}") from None


def _columns(frame: pd.DataFrame, names: list[str]) -> list[str]:
    resolved = [resolve_column(frame, c) for c in names]
    reserved = [c for c in resolved if c in RESERVED]
    if reserved:
        raise ValueError(f"rename the column(s) {reserved}; the names are used internally")
    return resolved


@refuses_overwriting_inputs("table_path", "periods_path")
def cox_time_varying(
    table_path: Path,
    subject: str,
    event: str,
    covariates: list[str] | None = None,
    start: str | None = None,
    stop: str | None = None,
    duration: str | None = None,
    periods_path: Path | None = None,
    period_start: str | None = None,
    period_stop: str | None = None,
    exposure: str = "exposed",
    event_values: list[str] | None = None,
    reference: dict[str, str] | None = None,
    vif: bool = False,
    where: list[str] | None = None,
    sheet: str | None = None,
    periods_sheet: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> TimeVaryingResult:
    """Cox model with time-varying covariates, e.g. a treatment started during follow-up.

    Use this when a covariate changes during follow-up, typically a therapy
    started (and maybe stopped) after baseline ("sensitivity analysis with
    high-efficacy therapy as a time-varying covariate"). A fixed yes/no for such a
    treatment counts the time before it as treated (immortal time bias). Fitted
    with lifelines ``CoxTimeVaryingFitter``, the same model as R
    ``coxph(Surv(start, stop, event) ~ ...)``.

    Two ways to give the data:

    - A table already in start/stop form: one row per subject and interval, with
      ``start``, ``stop``, the covariate values during that interval, and
      ``event`` = 1 only on the interval where the event happened.
    - One row per subject (``duration`` = follow-up time, ``event``, baseline
      covariates) plus ``periods_path``: a table with one row per exposure period
      (``subject``, ``period_start``, optional ``period_stop``; empty stop = until
      the end of follow-up). The tool builds the intervals (lifelines
      ``to_long_format``, ``add_covariate_to_timeline``) with a 0/1 column named
      ``exposure`` (1 inside a period) and adds it to the model. Times in both
      tables are numbers on the same scale, e.g. days since baseline.

    Covariates: numeric as they are, text against their first level or the level
    in ``reference``. ``vif=True`` adds variance inflation factors. No
    proportional-hazards test exists for this model in lifelines; for the main
    (fixed-covariate) model use ``survival_analysis``.

    Args:
        table_path: Absolute path to the start/stop table, or to the table with
            one row per subject.
        subject: Patient id column (in both tables).
        event: Column saying whether the event happened (0/1, yes/no, or text
            with ``event_values``).
        covariates: Model columns (with periods, ``exposure`` is added).
        start: Interval start column (start/stop table).
        stop: Interval end column (start/stop table).
        duration: Follow-up time column (one row per subject).
        periods_path: Absolute path to the exposure-period table.
        period_start: Column with the start of each period.
        period_stop: Column with the end of each period (empty = ongoing).
        exposure: Name of the 0/1 exposure term built from the periods.
        event_values: Values of ``event`` that mean the event happened.
        reference: Reference level per categorical covariate, e.g.
            ``{"sex": "F"}``.
        vif: Add variance inflation factors of the terms.
        where: Row filters on ``table_path``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet of ``table_path``.
        periods_sheet: Excel sheet of ``periods_path``.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``cox_time_varying_<event>``); the intervals and VIF tables add
            ``_intervals.csv`` and ``_vif.csv`` to it.

    Returns:
        A :class:`TimeVaryingResult`.
    """
    long_form = start is not None or stop is not None
    with_periods = duration is not None or periods_path is not None
    if long_form == with_periods:
        raise ValueError(
            "give either start and stop (a start/stop table), or duration with "
            "periods_path and period_start (one row per subject plus exposure periods)"
        )
    frame = load(table_path, sheet, where)
    sub_col = resolve_column(frame, subject)
    ev_col = resolve_column(frame, event)
    covs = _columns(frame, list(covariates or []))
    ev, notes = event_indicator(cast("pd.Series", frame[ev_col]), event_values)
    reference_levels = resolve_reference(frame, reference)
    if long_form:
        if start is None or stop is None:
            raise ValueError("a start/stop table needs both start and stop")
        intervals = pd.DataFrame(
            {
                ID: frame[sub_col],
                START: _times(frame, resolve_column(frame, start)),
                STOP: _times(frame, resolve_column(frame, stop)),
                EVENT: ev,
            }
        )
        for c in covs:
            intervals[c] = frame[c]
        model_terms = covs
    else:
        if duration is None or periods_path is None or period_start is None:
            raise ValueError("with periods give duration, periods_path and period_start")
        if exposure in covs or exposure in RESERVED:
            raise ValueError(f"exposure name {exposure!r} is already a column; choose another")
        base = pd.DataFrame(
            {ID: frame[sub_col], TIME: _times(frame, resolve_column(frame, duration)), EVENT: ev}
        )
        for c in covs:
            base[c] = frame[c]
        before = len(base)
        base = base.dropna(subset=[ID, TIME, EVENT])
        base = cast("pd.DataFrame", base[base[TIME] > 0])
        if len(base) < before:
            notes.append(
                f"{before - len(base)} of {before} subjects left out: no id, event or "
                "positive follow-up time."
            )
        dupes = int(base[ID].duplicated().sum())
        if dupes:
            raise ValueError(
                f"{dupes} subjects have more than one row; with periods the table needs "
                "one row per subject (or give a start/stop table with start and stop)"
            )
        periods_frame = read_table(periods_path, periods_sheet)
        p_sub = resolve_column(periods_frame, subject)
        p_stop = (
            _times(periods_frame, resolve_column(periods_frame, period_stop))
            if period_stop
            else pd.Series(float("nan"), index=periods_frame.index)
        )
        periods = pd.DataFrame(
            {
                ID: periods_frame[p_sub],
                START: _times(periods_frame, resolve_column(periods_frame, period_start)),
                STOP: p_stop,
            }
        )
        unusable = periods[START].isna() | (periods[STOP] < periods[START])
        if bool(unusable.any()):
            notes.append(
                f"{int(unusable.sum())} exposure periods left out: no start, or a stop "
                "before the start."
            )
            periods = cast("pd.DataFrame", periods[~unusable])
        # Ids compare as text, so 7 in one table matches 7.0 in the other.
        base[ID] = as_category(cast("pd.Series", base[ID]))
        periods[ID] = as_category(cast("pd.Series", periods[ID]))
        intervals, built = intervals_from_periods(base, periods, exposure=exposure)
        notes += built
        model_terms = [*covs, exposure]
    fit = fit_time_varying(intervals, covariates=model_terms, reference=reference_levels, vif=vif)
    notes += fit.notes
    stem = output_file(output_dir, filename, f"cox_time_varying_{event}", "")
    cox_path = write_csv(fit.summary, stem.with_name(f"{stem.name}.csv"))
    written = intervals.rename(columns={ID: sub_col, START: "start", STOP: "stop", EVENT: "event"})[
        [sub_col, "start", "stop", "event", *model_terms]
    ]
    written = cast("pd.DataFrame", written)
    intervals_path = write_csv(written, stem.with_name(f"{stem.name}_intervals.csv"))
    vif_path = (
        write_csv(fit.vif, stem.with_name(f"{stem.name}_vif.csv")) if fit.vif is not None else None
    )
    sidecar_paths = sidecars(
        [cox_path, intervals_path, vif_path],
        tool="cox_time_varying",
        sources=[table_path, periods_path],
        parameters={
            "subject": subject,
            "event": event,
            "covariates": covariates,
            "start": start,
            "stop": stop,
            "duration": duration,
            "period_start": period_start,
            "period_stop": period_stop,
            "exposure": exposure if with_periods else None,
            "event_values": event_values,
            "reference": reference,
            "vif": vif,
            "where": where,
            "sheet": sheet,
            "periods_sheet": periods_sheet,
        },
    )
    terms = records(fit.summary, 4)
    for row, p in zip(terms, fit.summary["p_value"].tolist(), strict=True):
        row["p_value"] = num(p, 12)
        row["p_text"] = p_text(float(p))
    return TimeVaryingResult(
        subjects=fit.subjects,
        intervals=fit.intervals,
        events=fit.events,
        terms=terms,
        cox_path=cox_path,
        intervals_path=intervals_path,
        vif=records(fit.vif, 3) if fit.vif is not None else None,
        vif_path=vif_path,
        sidecar_paths=sidecar_paths,
        notes=notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give subjects, intervals and events, then per term the hazard ratio with "
            "95% CI and p_text, read as the multiplicative change in the hazard while "
            "the covariate has that value (for the exposure: during exposed time "
            "against unexposed time), holding the other terms fixed. Say the model is a "
            "Cox model with time-varying covariates (counting-process form). Relay "
            "every note (periods merged or left out, reference levels, events per "
            "coefficient, no proportional-hazards test). If vif is present, give the "
            "VIF per term; a threshold (5 or 10) is a convention, not a test. Name "
            "intervals_path as the start/stop table the model used; do not show its "
            "rows.\n" + PRIVACY + "\n" + TABLE_NOTES_RULE + "\n"
            "NEXT ACTION: offer a forest plot (forest_plot on cox_path), or comparing "
            "the hazard ratios with the fixed-covariate model from survival_analysis."
        ),
    )
