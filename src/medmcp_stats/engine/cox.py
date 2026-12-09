"""Cox proportional-hazards model from a table (lifelines).

Hazard ratios, their confidence intervals and p-values come from
``CoxPHFitter.summary``; the check of the proportional-hazards assumption per
term is lifelines' ``proportional_hazard_test`` (scaled Schoenfeld residuals,
rank-transformed time). The rows are the ones :func:`survival_data` prepared, so
the event and censoring are derived the same way as for the Kaplan-Meier curve.
Variance inflation factors (optional) come from statsmodels on the same design.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import cast

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from medmcp_stats.engine.collinearity import vif_notes, vif_table
from medmcp_stats.engine.data import as_category, reference_first

# Rule of thumb for a Cox model: about ten events per estimated coefficient.
EVENTS_PER_TERM = 10


@dataclass
class CoxFit:
    """Hazard ratios per term and what was done to the rows."""

    summary: pd.DataFrame
    n: int
    events: int
    terms: list[str]
    rows: pd.Index
    vif: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=lambda: [])


@dataclass
class Design:
    """Model columns: numeric as they are, categories as indicators."""

    columns: pd.DataFrame
    terms: list[str]
    categorical: list[str]
    notes: list[str]
    multilevel: bool = False


def design_matrix(frame: pd.DataFrame, reference: Mapping[str, str] | None = None) -> Design:
    """Numeric columns as they are; other columns as indicators against a reference level.

    The reference level is the user's (``reference``) or else the first level in
    natural order. A column with a single value is left out (named in the notes).
    """
    parts: list[pd.DataFrame] = []
    terms: list[str] = []
    categorical: list[str] = []
    notes: list[str] = []
    multilevel = False
    for column in frame.columns:
        series = cast("pd.Series", frame[column])
        if pd.api.types.is_numeric_dtype(series) and column not in (reference or {}):
            parts.append(series.astype(float).to_frame(str(column)))
            terms.append(str(column))
            continue
        labels = as_category(series).astype(str)
        levels = reference_first(labels.tolist(), str(column), reference or {})
        if len(levels) < 2:
            notes.append(f"{column} has a single value ({levels[0]}) and is left out.")
            continue
        dummies = pd.get_dummies(
            pd.Categorical(labels, categories=levels),
            prefix=str(column),
            prefix_sep=": ",
            drop_first=True,
            dtype=float,
        )
        dummies.index = frame.index
        parts.append(dummies)
        terms += [str(c) for c in dummies.columns]
        categorical.append(str(column))
        multilevel = multilevel or len(levels) > 2
        notes.append(f"Reference level of {column}: {levels[0]}.")
    columns = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=frame.index)
    return Design(
        columns=columns,
        terms=terms,
        categorical=categorical,
        notes=notes,
        multilevel=multilevel,
    )


def _estimable(hr: float, low: float, high: float) -> bool:
    """A hazard ratio whose interval is bounded away from 0 and infinity."""
    return all(math.isfinite(v) for v in (hr, low, high)) and low > 0


def hazard_table(summary: pd.DataFrame, alpha: float) -> list[dict[str, object]]:
    """Per term: hazard ratio with CI, coefficient and p-value, read from lifelines.

    A term whose interval runs from 0 or to infinity (complete or quasi-complete
    separation, e.g. a level in which every row or no row has an event) has no
    usable estimate: its hazard ratio and interval are left empty.
    """
    level = f"{round(100 * (1 - alpha))}%"
    rows: list[dict[str, object]] = []
    for term in summary.index:
        hr = float(summary.loc[term, "exp(coef)"])
        low = float(summary.loc[term, f"exp(coef) lower {level}"])
        high = float(summary.loc[term, f"exp(coef) upper {level}"])
        if not _estimable(hr, low, high):
            hr = low = high = math.nan
        rows.append(
            {
                "covariate": str(term),
                "hazard_ratio": hr,
                "ci_low": low,
                "ci_high": high,
                "coef": float(summary.loc[term, "coef"]),
                "se": float(summary.loc[term, "se(coef)"]),
                "p_value": float(summary.loc[term, "p"]),
            }
        )
    return rows


def not_estimable_note(rows: list[dict[str, object]]) -> list[str]:
    """Name the terms :func:`hazard_table` left empty and what to do about them."""
    empty = [str(r["covariate"]) for r in rows if math.isnan(cast("float", r["hazard_ratio"]))]
    if not empty:
        return []
    return [
        f"No hazard ratio for {', '.join(empty)}: the confidence interval runs from 0 or to "
        "infinity, usually because every row or no row in that level has an event, or the "
        "level has very few rows. Do not report these terms; merge the level with another "
        "or leave the covariate out, then fit again. The other terms are adjusted for a "
        "model that is not stable, so report them only after refitting."
    ]


def lifelines_warnings(caught: list[warnings.WarningMessage]) -> list[str]:
    """Only the library's own warnings (convergence, boundary, singular fit)."""
    own = [w for w in caught if w.category.__module__.startswith("lifelines")]
    return [
        f"lifelines warned: {m[:300]}" for m in dict.fromkeys(str(w.message).strip() for w in own)
    ]


def events_note(events: int, terms: int) -> list[str]:
    """The ten-events-per-coefficient rule of thumb."""
    if events < EVENTS_PER_TERM * terms:
        return [
            f"Only {events} events for {terms} coefficients (fewer than "
            f"{EVENTS_PER_TERM} per coefficient); the hazard ratios may be unstable."
        ]
    return []


def fit_cox(
    data: pd.DataFrame,
    *,
    covariates: list[str],
    group: str | None = None,
    reference: Mapping[str, str] | None = None,
    vif: bool = False,
    alpha: float = 0.05,
) -> CoxFit:
    """Fit a Cox model of ``dur``/``ev`` on the group (``grp``) and *covariates*.

    Args:
        data: Rows from :func:`survival_data` with ``dur``, ``ev``, optionally
            ``grp``, and one column per covariate.
        covariates: Covariate columns of *data*. Numeric columns enter as they
            are; other columns as indicators against their reference level.
        group: Name of the grouping column, used to label ``grp``.
        reference: Reference level per categorical column (else the first level).
        vif: Also compute variance inflation factors of the terms.
        alpha: 1 - confidence level of the intervals.

    Returns:
        A :class:`CoxFit`.

    Raises:
        ValueError: If there is nothing to model or no complete rows.
    """
    columns = ["dur", "ev"]
    names: dict[str, str] = {}
    if "grp" in data:
        names["grp"] = group or "group"
        columns.append("grp")
    columns += covariates
    if len(columns) == 2:
        raise ValueError("a Cox model needs a group column or at least one covariate")
    notes: list[str] = []
    frame = cast("pd.DataFrame", data[columns]).rename(columns=names)
    before = len(frame)
    frame = frame.dropna()
    if len(frame) < before:
        notes.append(
            f"Cox model: {before - len(frame)} of {before} rows left out for a missing "
            "covariate value."
        )
    if frame.empty:
        raise ValueError("no complete rows for the Cox model")

    built = design_matrix(frame.drop(columns=["dur", "ev"]), reference)
    notes += built.notes
    if not built.terms:
        raise ValueError("no covariate with more than one value")
    design = pd.concat([frame[["dur", "ev"]], built.columns], axis=1)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cph = CoxPHFitter(alpha=alpha).fit(design, duration_col="dur", event_col="ev")
        ph = proportional_hazard_test(cph, design, time_transform="rank").summary
    notes += lifelines_warnings(caught)
    ph_p = {str(k): float(v) for k, v in cast("pd.Series", ph["p"]).items()}
    rows = hazard_table(cast("pd.DataFrame", cph.summary), alpha)
    for row in rows:
        row["ph_test_p"] = ph_p.get(str(row["covariate"]), float("nan"))
    notes += not_estimable_note(rows)
    events = int(design["ev"].sum())
    notes += events_note(events, len(built.terms))
    violated = [str(r["covariate"]) for r in rows if cast("float", r["ph_test_p"]) < 0.05]
    if violated:
        notes.append(
            "The proportional-hazards test is significant (p < 0.05) for "
            f"{', '.join(violated)}: the hazard ratio may change over time."
        )
    vifs: pd.DataFrame | None = None
    if vif:
        vifs = vif_table(built.columns)
        notes += vif_notes(vifs, multilevel=built.multilevel)
    return CoxFit(
        summary=pd.DataFrame(rows),
        n=len(design),
        events=events,
        terms=built.terms,
        rows=frame.index,
        vif=vifs,
        notes=notes,
    )
