"""Cox proportional-hazards model from a table (lifelines).

Hazard ratios, their confidence intervals and p-values come from
``CoxPHFitter.summary``; the check of the proportional-hazards assumption per
term is lifelines' ``proportional_hazard_test`` (scaled Schoenfeld residuals,
rank-transformed time). The rows are the ones :func:`survival_data` prepared, so
the event and censoring are derived the same way as for the Kaplan-Meier curve.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import cast

import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

from medmcp_stats.engine.data import natural_order

# Rule of thumb for a Cox model: about ten events per estimated coefficient.
_EVENTS_PER_TERM = 10


@dataclass
class CoxFit:
    """Hazard ratios per term and what was done to the rows."""

    summary: pd.DataFrame
    n: int
    events: int
    terms: list[str]
    notes: list[str] = field(default_factory=lambda: [])


def fit_cox(
    data: pd.DataFrame, *, covariates: list[str], group: str | None = None, alpha: float = 0.05
) -> CoxFit:
    """Fit a Cox model of ``dur``/``ev`` on the group (``grp``) and *covariates*.

    Args:
        data: Rows from :func:`survival_data` with ``dur``, ``ev``, optionally
            ``grp``, and one column per covariate.
        covariates: Covariate columns of *data*. Numeric columns enter as they
            are; other columns as indicators against their first level.
        group: Name of the grouping column, used to label ``grp``.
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

    parts: list[pd.DataFrame] = [cast("pd.DataFrame", frame[["dur", "ev"]])]
    terms: list[str] = []
    for column in [c for c in frame.columns if c not in ("dur", "ev")]:
        series = cast("pd.Series", frame[column])
        if pd.api.types.is_numeric_dtype(series):
            parts.append(series.astype(float).to_frame(column))
            terms.append(column)
            continue
        levels = natural_order(series.astype(str).tolist())
        if len(levels) < 2:
            notes.append(f"{column} has a single value ({levels[0]}) and is left out.")
            continue
        dummies = pd.get_dummies(
            pd.Categorical(series.astype(str), categories=levels),
            prefix=column,
            prefix_sep=": ",
            drop_first=True,
            dtype=float,
        )
        dummies.index = frame.index
        parts.append(dummies)
        terms += [str(c) for c in dummies.columns]
        notes.append(f"Reference level of {column}: {levels[0]}.")
    design = pd.concat(parts, axis=1)
    if not terms:
        raise ValueError("no covariate with more than one value")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cph = CoxPHFitter(alpha=alpha).fit(design, duration_col="dur", event_col="ev")
        ph = proportional_hazard_test(cph, design, time_transform="rank").summary
    # Only the library's own warnings (convergence, boundary, singular fit).
    own = [w for w in caught if w.category.__module__.startswith("lifelines")]
    for message in dict.fromkeys(str(w.message).strip() for w in own):
        notes.append(f"lifelines warned: {message[:300]}")
    summary = cast("pd.DataFrame", cph.summary)
    ph_p = {str(k): float(v) for k, v in cast("pd.Series", ph["p"]).items()}
    level = f"{round(100 * (1 - alpha))}%"
    rows: list[dict[str, object]] = []
    for term in summary.index:
        rows.append(
            {
                "covariate": str(term),
                "hazard_ratio": float(summary.loc[term, "exp(coef)"]),
                "ci_low": float(summary.loc[term, f"exp(coef) lower {level}"]),
                "ci_high": float(summary.loc[term, f"exp(coef) upper {level}"]),
                "coef": float(summary.loc[term, "coef"]),
                "p_value": float(summary.loc[term, "p"]),
                "ph_test_p": ph_p.get(str(term), float("nan")),
            }
        )
    events = int(design["ev"].sum())
    if events < _EVENTS_PER_TERM * len(terms):
        notes.append(
            f"Only {events} events for {len(terms)} coefficients (fewer than "
            f"{_EVENTS_PER_TERM} per coefficient); the hazard ratios may be unstable."
        )
    violated = [str(r["covariate"]) for r in rows if cast("float", r["ph_test_p"]) < 0.05]
    if violated:
        notes.append(
            "The proportional-hazards test is significant (p < 0.05) for "
            f"{', '.join(violated)}: the hazard ratio may change over time."
        )
    return CoxFit(
        summary=pd.DataFrame(rows), n=len(design), events=events, terms=terms, notes=notes
    )
