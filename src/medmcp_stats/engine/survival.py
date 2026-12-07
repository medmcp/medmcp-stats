"""Time-to-event analysis from a table: Kaplan-Meier, log-rank, and the curve.

Every estimate comes from lifelines: ``KaplanMeierFitter`` for the survival
function and its confidence band, ``median_survival_times`` for the median and its
confidence interval, ``multivariate_logrank_test`` for the group comparison, and
``add_at_risk_counts`` for the numbers-at-risk table under the curve.

Clinical exports rarely carry a ready 0/1 event column. The event can be given as
the values that mean "event happened" (``Deceased``), and a separate column can
hold the follow-up time of the censored rows (alive, lost to follow-up), the way
many registries and TCIA tables store it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.plotting import add_at_risk_counts
from lifelines.statistics import multivariate_logrank_test
from lifelines.utils import median_survival_times

from medmcp_stats.engine.data import category_label, resolve_column, writable_output

_TRUE = {"1", "1.0", "true", "yes", "y"}
_FALSE = {"0", "0.0", "false", "no", "n"}


@dataclass
class SurvivalFit:
    """Kaplan-Meier per group, the log-rank test, and what was done to the rows."""

    summary: pd.DataFrame
    logrank_p: float | None
    logrank_statistic: float | None
    n: int
    events: int
    fitters: list[KaplanMeierFitter]
    notes: list[str] = field(default_factory=lambda: [])


def _text(value: object) -> str | None:
    """A cell as stripped text, None when missing; ``2.0`` reads as ``2``.

    A numeric column with a gap is stored as floats, so its event code 2 must
    still match ``event_values=["2"]`` and its groups be named 1 and 2.
    """
    return None if pd.isna(cast("float", value)) else category_label(value).strip()


def event_indicator(
    series: pd.Series, event_values: list[str] | None
) -> tuple[pd.Series, list[str]]:
    """1 = event, 0 = censored, NaN = unknown."""
    notes: list[str] = []
    texts: list[str | None] = [_text(v) for v in series.tolist()]
    present = [t for t in texts if t is not None]
    if event_values:
        wanted = {v.strip().casefold() for v in event_values}
        others = sorted({t for t in present if t.casefold() not in wanted})
        if others:
            notes.append(
                f"Counted as censored (no event): {', '.join(others)}. Pass event_values "
                "differently if any of these is an event."
            )
        values = [None if t is None else float(t.casefold() in wanted) for t in texts]
        return pd.Series(values, index=series.index, dtype=float), notes
    if {t.casefold() for t in present} <= (_TRUE | _FALSE):
        values = [None if t is None else float(t.casefold() in _TRUE) for t in texts]
        return pd.Series(values, index=series.index, dtype=float), notes
    raise ValueError(
        f"the event column holds {sorted(set(present))[:12]}; say which values mean the "
        "event happened with event_values, e.g. event_values=['Deceased']"
    )


_CENSOR_NAME = re.compile(r"censor|follow|last.?(contact|seen|visit)", re.I)


def _censor_time_hint(
    frame: pd.DataFrame, dur: pd.Series, ev: pd.Series, *, exclude: set[str]
) -> str | None:
    """Name the column that likely holds censored rows' time when ``duration`` lacks it.

    Leaving censored rows out drops exactly the patients who lived longest, so the
    curve and the median come out too low. A numeric column with a value on most of
    those rows is the usual place their follow-up time is kept.
    """
    missing = (ev == 0) & dur.isna()
    n = int(missing.sum())
    if not n:
        return None
    candidates: list[str] = []
    for col in frame.columns:
        if col in exclude:
            continue
        vals = cast(
            "pd.Series", pd.to_numeric(cast("pd.Series", frame.loc[missing, col]), errors="coerce")
        )
        if float(vals.notna().mean()) >= 0.5 and bool((vals.dropna() >= 0).all()):
            candidates.append(str(col))
    # A name that says censoring or follow-up wins over any other numeric column
    # (an age column also has a value on every row).
    named = [c for c in candidates if _CENSOR_NAME.search(c)]
    candidates = named or candidates[:3]
    where = (
        f" Their follow-up time is probably in {', '.join(candidates)}; pass it as "
        "censor_duration and run again."
        if candidates
        else " If their follow-up time is in another column, pass it as censor_duration."
    )
    return (
        f"WARNING: {n} censored rows have no value in the duration column and are left "
        "out; leaving out censored patients biases the median survival downward." + where
    )


def survival_data(
    frame: pd.DataFrame,
    *,
    duration: str,
    event: str,
    event_values: list[str] | None = None,
    censor_duration: str | None = None,
    groups: str | None = None,
    covariates: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Rows as ``dur``, ``ev`` (and ``grp``); rows without a usable time are left out.

    The rows keep the index of *frame*.

    For a censored row (no event), ``censor_duration`` is used when it has a value,
    else ``duration``. Covariates (for a Cox model) are carried along under their
    column names; a missing covariate does not drop the row here.
    """
    dur_col = resolve_column(frame, duration)
    ev_col = resolve_column(frame, event)
    ev, notes = event_indicator(cast("pd.Series", frame[ev_col]), event_values)
    dur = cast("pd.Series", pd.to_numeric(frame[dur_col], errors="coerce"))
    if censor_duration:
        cen = cast(
            "pd.Series",
            pd.to_numeric(frame[resolve_column(frame, censor_duration)], errors="coerce"),
        )
        use = (ev == 0) & cen.notna()
        dur = dur.where(~use, cen)
        notes.append(
            f"Censored rows take their time from {censor_duration} ({int(use.sum())} rows)."
        )
    else:
        hint = _censor_time_hint(frame, dur, ev, exclude={dur_col, ev_col})
        if hint:
            notes.append(hint)
    data = pd.DataFrame({"dur": dur, "ev": ev})
    if groups:
        grp_col = resolve_column(frame, groups)
        data["grp"] = pd.Series(
            [_text(v) for v in cast("pd.Series", frame[grp_col]).tolist()], index=frame.index
        )
    for name in covariates or []:
        column = resolve_column(frame, name)
        if column in ("dur", "ev", "grp"):
            raise ValueError(f"rename the column {column!r}; the name is used internally")
        data[column] = frame[column]
    before = len(data)
    data = data.dropna(subset=[c for c in ("dur", "ev", "grp") if c in data])
    negative = int((data["dur"] < 0).sum())
    data = cast("pd.DataFrame", data[data["dur"] >= 0])
    left_out = before - len(data)
    if left_out:
        notes.append(
            f"{left_out} of {before} rows left out: no usable time, event or group"
            + (f" ({negative} with a negative time)" if negative else "")
            + "."
        )
    if data.empty:
        raise ValueError("no rows with a usable time and event")
    # The index stays the table's, so the rows used can be written out with all
    # their columns (``analysis_table``).
    return data, notes


def _num(value: object) -> float | None:
    f = float(cast("float", value))
    return f if math.isfinite(f) else None


def fit_survival(data: pd.DataFrame, *, alpha: float = 0.05) -> SurvivalFit:
    """Kaplan-Meier for all rows or per ``grp``, with a log-rank test across groups."""
    labels = sorted(data["grp"].unique()) if "grp" in data else ["all"]
    rows: list[dict[str, object]] = []
    fitters: list[KaplanMeierFitter] = []
    for label in labels:
        sub = data if label == "all" and "grp" not in data else data[data["grp"] == label]
        kmf = KaplanMeierFitter(alpha=alpha).fit(
            sub["dur"], event_observed=sub["ev"], label=str(label)
        )
        ci = cast("pd.DataFrame", median_survival_times(kmf.confidence_interval_))
        rows.append(
            {
                "group": str(label),
                "n": len(sub),
                "events": int(sub["ev"].sum()),
                "censored": int((sub["ev"] == 0).sum()),
                "median": _num(kmf.median_survival_time_),
                "median_ci_low": _num(ci.iloc[0, 0]),
                "median_ci_high": _num(ci.iloc[0, 1]),
            }
        )
        fitters.append(kmf)
    p: float | None = None
    stat: float | None = None
    if len(labels) >= 2:
        test = multivariate_logrank_test(data["dur"], data["grp"], data["ev"])
        p, stat = float(test.p_value), float(test.test_statistic)
    return SurvivalFit(
        summary=pd.DataFrame(rows),
        logrank_p=p,
        logrank_statistic=stat,
        n=len(data),
        events=int(data["ev"].sum()),
        fitters=fitters,
    )


def plot_survival(
    fit: SurvivalFit,
    stem: Path,
    *,
    time_label: str,
    title: str | None = None,
    font_size: float = 9.0,
    width_mm: float = 120.0,
    height_mm: float = 95.0,
) -> dict[str, str]:
    """Draw the Kaplan-Meier curves with confidence bands and numbers at risk."""
    with plt.rc_context({"font.size": font_size, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
        for kmf in fit.fitters:
            kmf.plot_survival_function(
                ax=ax, ci_show=True, show_censors=True, censor_styles={"marker": "|", "ms": 5}
            )
        ax.set_xlabel(time_label)
        ax.set_ylabel("Survival probability")
        ax.set_ylim(0, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        if len(fit.fitters) == 1:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()
        if title:
            ax.set_title(title)
        add_at_risk_counts(*fit.fitters, ax=ax, rows_to_show=["At risk"])
        fig.tight_layout()
        files: dict[str, str] = {}
        for fmt in ("png", "svg", "pdf"):
            path = stem.with_suffix(f".{fmt}")
            fig.savefig(
                writable_output(path), dpi=300 if fmt == "png" else None, bbox_inches="tight"
            )
            files[fmt] = str(path)
        plt.close(fig)
    return files
