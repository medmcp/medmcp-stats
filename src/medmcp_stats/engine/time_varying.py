"""Cox model with time-varying covariates (lifelines ``CoxTimeVaryingFitter``).

The data are in counting-process form: one row per subject and interval
(``start``, ``stop``], the covariate values that hold during it, and the event
on the subject's last interval only -- what R writes as
``coxph(Surv(start, stop, event) ~ ...)``. Such a table is either given as it is,
or built from one row per subject plus a table of exposure periods (a treatment
started and possibly stopped during follow-up) with lifelines'
``to_long_format`` and ``add_covariate_to_timeline``. The exposure is 1 inside a
period and 0 outside it; overlapping or touching periods of one subject are
merged first. Hazard ratios, confidence intervals and p-values are read from
the fitted model's summary; lifelines has no proportional-hazards test for this
model, so none is reported.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

import numpy as np
import pandas as pd
from lifelines import CoxTimeVaryingFitter
from lifelines.utils import add_covariate_to_timeline, to_long_format

from medmcp_stats.engine.collinearity import vif_notes, vif_table
from medmcp_stats.engine.cox import (
    design_matrix,
    events_note,
    hazard_table,
    lifelines_warnings,
    not_estimable_note,
)

# Internal column names; a user column with one of these names is refused.
ID, START, STOP, EVENT, TIME = "__id", "__start", "__stop", "__event", "__time"
RESERVED = {ID, START, STOP, EVENT, TIME}


@dataclass
class TimeVaryingFit:
    """Hazard ratios from intervals, and what was done to the rows."""

    summary: pd.DataFrame
    subjects: int
    intervals: int
    events: int
    terms: list[str]
    vif: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=lambda: [])


def merge_periods(periods: pd.DataFrame) -> pd.DataFrame:
    """Merge overlapping or touching ``(start, stop)`` periods per subject.

    A missing stop means the period lasts to the end of follow-up.
    """
    merged: list[dict[str, object]] = []
    ordered = periods.sort_values([ID, START], kind="stable")
    for subject, rows in ordered.groupby(ID, sort=False):
        current: list[float] | None = None
        for start, stop in zip(rows[START].tolist(), rows[STOP].tolist(), strict=True):
            stop = np.inf if pd.isna(stop) else float(stop)
            if current is not None and start <= current[1]:
                current[1] = max(current[1], stop)
                continue
            if current is not None:
                merged.append({ID: subject, START: current[0], STOP: current[1]})
            current = [float(start), stop]
        if current is not None:
            merged.append({ID: subject, START: current[0], STOP: current[1]})
    return pd.DataFrame(merged, columns=pd.Index([ID, START, STOP]))


def intervals_from_periods(
    base: pd.DataFrame, periods: pd.DataFrame, *, exposure: str
) -> tuple[pd.DataFrame, list[str]]:
    """Counting-process rows from one row per subject plus exposure periods.

    Args:
        base: One row per subject: ``ID``, ``TIME`` (follow-up time), ``EVENT``
            (0/1), and the baseline covariates.
        periods: ``ID``, ``START``, ``STOP`` (missing = to the end of follow-up),
            on the same time scale as ``TIME`` (time since baseline).
        exposure: Name of the 0/1 exposure column to add.

    Returns:
        The intervals (``ID``, ``START``, ``STOP``, ``EVENT``, covariates,
        *exposure*) and notes on the periods used.
    """
    notes: list[str] = []
    known = cast("pd.Series", periods[ID]).isin(base[ID].tolist())
    unknown = cast("pd.Series", periods.loc[~known, ID])
    if len(unknown):
        notes.append(
            f"{len(unknown)} exposure periods belong to {unknown.nunique()} subjects "
            "not in the analysis rows and are left out."
        )
    periods = cast("pd.DataFrame", periods[known])
    merged = merge_periods(periods)
    if len(merged) < len(periods):
        notes.append(
            f"{len(periods) - len(merged)} overlapping or touching exposure periods merged."
        )
    follow = cast("pd.Series", base.set_index(ID)[TIME])
    ends = cast("pd.Series", merged[ID]).map(follow)
    late = merged[merged[START] >= ends]
    if len(late):
        notes.append(
            f"{len(late)} exposure periods start at or after the end of follow-up and "
            "do not change any interval."
        )
    # Exposure 0 from time 0 for everyone, then 1 at each period start and 0 at
    # each stop; a period starting at (or before) 0 overrides the initial 0.
    changes = [pd.DataFrame({ID: base[ID], TIME: 0.0, exposure: 0.0})]
    if len(merged):
        changes.append(
            pd.DataFrame({ID: merged[ID], TIME: merged[START].clip(lower=0.0), exposure: 1.0})
        )
        stops = merged[np.isfinite(merged[STOP].to_numpy(dtype=float))]
        changes.append(pd.DataFrame({ID: stops[ID], TIME: stops[STOP], exposure: 0.0}))
    cv = pd.concat(changes, ignore_index=True).sort_values([ID, TIME], kind="stable")
    cv = cv.drop_duplicates([ID, TIME], keep="last")
    clash = {"start", "stop"} & set(base.columns)
    if clash:
        raise ValueError(f"rename the column(s) {sorted(clash)}; the names are used internally")
    long = to_long_format(base, duration_col=TIME).rename(columns={"start": START, "stop": STOP})
    intervals = add_covariate_to_timeline(
        long, cv, id_col=ID, duration_col=TIME, event_col=EVENT, start_col=START, stop_col=STOP
    )
    intervals[EVENT] = intervals[EVENT].astype(float)
    exposed = int(intervals.loc[intervals[exposure] == 1, ID].nunique())
    notes.append(
        f"{exposed} of {len(base)} subjects have {exposure} = 1 for part of their "
        "follow-up (built with lifelines to_long_format and add_covariate_to_timeline)."
    )
    if exposed and len(intervals) == intervals[ID].nunique():
        notes.append(
            f"No subject's {exposure} changes during follow-up (every exposure period covers "
            "the whole follow-up), so the time-varying model equals a Cox model with "
            f"{exposure} as a fixed covariate; it is not an independent sensitivity analysis."
        )
    return intervals.reset_index(drop=True), notes


def fit_time_varying(
    intervals: pd.DataFrame,
    *,
    covariates: list[str],
    reference: Mapping[str, str] | None = None,
    vif: bool = False,
    alpha: float = 0.05,
) -> TimeVaryingFit:
    """Fit ``Surv(start, stop, event) ~ covariates`` on counting-process rows.

    Args:
        intervals: ``ID``, ``START``, ``STOP``, ``EVENT`` (0/1) and *covariates*.
        covariates: Model columns: numeric as they are, others as indicators
            against their reference level.
        reference: Reference level per categorical column (else the first level).
        vif: Also compute variance inflation factors (on the interval rows).
        alpha: 1 - confidence level of the intervals.

    Raises:
        ValueError: Without covariates, complete rows or valid intervals.
    """
    if not covariates:
        raise ValueError("give at least one covariate")
    notes: list[str] = []
    frame = cast("pd.DataFrame", intervals[[ID, START, STOP, EVENT, *covariates]])
    before = len(frame)
    frame = frame.dropna()
    if len(frame) < before:
        notes.append(f"{before - len(frame)} of {before} intervals left out for a missing value.")
    if frame.empty:
        raise ValueError("no complete intervals for the model")
    bad = int((frame[STOP] <= frame[START]).sum())
    if bad:
        raise ValueError(
            f"{bad} intervals end at or before they start (stop <= start); every interval "
            "needs start < stop"
        )
    built = design_matrix(cast("pd.DataFrame", frame[covariates]), reference)
    notes += built.notes
    if not built.terms:
        raise ValueError("no covariate with more than one value")
    design = pd.concat([frame[[ID, START, STOP, EVENT]], built.columns], axis=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ctv = CoxTimeVaryingFitter(alpha=alpha).fit(
            design, event_col=EVENT, start_col=START, stop_col=STOP, id_col=ID
        )
    notes += lifelines_warnings(caught)
    table = hazard_table(ctv.summary, alpha)
    notes += not_estimable_note(table)
    events = int(design[EVENT].sum())
    notes += events_note(events, len(built.terms))
    notes.append(
        "No proportional-hazards test is reported: lifelines has none for the time-varying model."
    )
    vifs: pd.DataFrame | None = None
    if vif:
        vifs = vif_table(built.columns)
        notes += vif_notes(vifs, multilevel=built.multilevel)
        notes.append("The VIFs are computed on the interval rows.")
    return TimeVaryingFit(
        summary=pd.DataFrame(table),
        subjects=int(design[ID].nunique()),
        intervals=len(design),
        events=events,
        terms=built.terms,
        vif=vifs,
        notes=notes,
    )
