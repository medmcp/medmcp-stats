"""Results-section helpers: multiple-testing correction and forest plots.

The adjusted p-values come from ``statsmodels.stats.multitest.multipletests``;
nothing is computed here beyond reading the p-values and passing them on. The
forest plot draws estimates and confidence intervals exactly as they stand in a
results table (for example the coefficients CSV of a regression, or a Cox model
summary); it computes no statistic.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from statsmodels.stats.multitest import multipletests

from medmcp_stats.engine.data import resolve_column, writable_output
from medmcp_stats.engine.plots import format_p, pretty
from medmcp_stats.engine.style import INK, OKABE_ITO, Style, figure_context

AdjustMethod = Literal["fdr_bh", "bonferroni", "holm", "fdr_by"]
METHOD_NAMES: dict[str, str] = {
    "fdr_bh": "Benjamini-Hochberg false discovery rate",
    "fdr_by": "Benjamini-Yekutieli false discovery rate",
    "bonferroni": "Bonferroni",
    "holm": "Holm",
}

Scale = Literal["auto", "difference", "ratio"]


# ------------------------------------------------------------------ p-values


@dataclass
class Adjusted:
    """Adjusted p-values for one family of tests."""

    p: pd.Series  # raw, index = rows of the family
    p_adjusted: pd.Series
    reject: pd.Series
    method: str
    alpha: float
    notes: list[str] = field(default_factory=lambda: [])


def parse_pvalues(values: pd.Series) -> tuple[pd.Series, list[str]]:
    """Numeric p-values; empty cells are left out, text such as ``<0.001`` is refused.

    A p-value reported only as a bound cannot be adjusted exactly, and leaving it
    out would shrink the family and make every other adjusted p-value too small.
    """
    notes: list[str] = []
    numeric = cast("pd.Series", pd.to_numeric(values, errors="coerce"))
    bad = values.notna() & numeric.isna()
    if bool(bad.any()):
        shown = sorted({str(v) for v in values[bad].tolist()})[:6]
        raise ValueError(
            f"{int(bad.sum())} p-values are not numbers ({', '.join(shown)}); p-values "
            "written as bounds such as '<0.001' cannot be adjusted exactly. Use the exact "
            "p-values, or filter those rows out deliberately with where."
        )
    missing = int(numeric.isna().sum())
    if missing:
        notes.append(f"{missing} rows have no p-value and are not part of the family.")
    numeric = numeric.dropna()
    if numeric.empty:
        raise ValueError("no p-values to adjust")
    if bool(((numeric < 0) | (numeric > 1)).any()):
        raise ValueError("p-values must lie between 0 and 1")
    return numeric, notes


def adjust(p: pd.Series, method: AdjustMethod = "fdr_bh", alpha: float = 0.05) -> Adjusted:
    """Adjust one family of p-values with statsmodels ``multipletests``."""
    if method not in METHOD_NAMES:
        raise ValueError(f"method must be one of {list(METHOD_NAMES)}")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")
    reject, p_adj, _, _ = multipletests(p.to_numpy(dtype=float), alpha=alpha, method=method)
    return Adjusted(
        p=p,
        p_adjusted=pd.Series(p_adj, index=p.index),
        reject=pd.Series(reject, index=p.index),
        method=method,
        alpha=alpha,
    )


# --------------------------------------------------------------- forest plot

# Column names seen in regression and Cox output, tried in order when the caller
# leaves a column out. regress writes term/coef/ci_low/ci_high, the Cox table of
# survival_analysis covariate/hazard_ratio/ci_low/ci_high; lifelines'
# CoxPHFitter.summary writes covariate/exp(coef)/... .
_CANDIDATES: dict[str, list[str]] = {
    "label": ["term", "covariate", "variable", "name", "label", "group"],
    "estimate": [
        "exp(coef)",
        "hazard_ratio",
        "hr",
        "odds_ratio",
        "or",
        "estimate",
        "coef",
        "mean_difference",
    ],
    "ci_low": ["exp(coef) lower 95%", "ci_low", "ci_lower", "lower", "coef lower 95%"],
    "ci_high": ["exp(coef) upper 95%", "ci_high", "ci_upper", "upper", "coef upper 95%"],
}
_RATIO_NAME = re.compile(r"exp\(|ratio|hazard|odds|^(hr|or|rr|irr)$", re.I)


def find_column(frame: pd.DataFrame, given: str | None, role: str) -> str:
    """The column for *role*: the given name, else the first known name present."""
    if given:
        return resolve_column(frame, given)
    lower = {str(c).casefold(): str(c) for c in frame.columns}
    for name in _CANDIDATES[role]:
        if name.casefold() in lower:
            return lower[name.casefold()]
    raise ValueError(
        f"no {role} column found; name it with {role}=... (columns: {list(frame.columns)})"
    )


@dataclass
class ForestData:
    """The rows to draw, the scale, and what was done to the table."""

    rows: pd.DataFrame  # label, estimate, ci_low, ci_high (+ p)
    scale: Literal["difference", "ratio"]
    columns: dict[str, str]
    notes: list[str] = field(default_factory=lambda: [])


def forest_data(
    frame: pd.DataFrame,
    *,
    label: str | None,
    estimate: str | None,
    ci_low: str | None,
    ci_high: str | None,
    p_column: str | None,
    scale: Scale,
    drop_intercept: bool,
) -> ForestData:
    """Pick the columns, check the intervals and decide the null value."""
    cols = {
        "label": find_column(frame, label, "label"),
        "estimate": find_column(frame, estimate, "estimate"),
        "ci_low": find_column(frame, ci_low, "ci_low"),
        "ci_high": find_column(frame, ci_high, "ci_high"),
    }
    notes: list[str] = []
    rows = pd.DataFrame(
        {
            "label": frame[cols["label"]].astype(str).str.strip(),
            "estimate": pd.to_numeric(frame[cols["estimate"]], errors="coerce"),
            "ci_low": pd.to_numeric(frame[cols["ci_low"]], errors="coerce"),
            "ci_high": pd.to_numeric(frame[cols["ci_high"]], errors="coerce"),
        }
    )
    if p_column:
        cols["p"] = resolve_column(frame, p_column)
        rows["p"] = pd.to_numeric(frame[cols["p"]], errors="coerce")
    if drop_intercept:
        is_icpt = rows["label"].str.casefold().isin({"intercept", "(intercept)", "const"})
        if bool(is_icpt.any()):
            notes.append("The intercept row is not drawn (it is not an effect).")
            rows = cast("pd.DataFrame", rows[~is_icpt])
    incomplete = cast("pd.Series", rows[["estimate", "ci_low", "ci_high"]].isna().any(axis=1))
    if bool(incomplete.any()):
        notes.append(
            f"{int(incomplete.sum())} rows without an estimate or interval are not drawn: "
            + ", ".join(rows.loc[incomplete, "label"].tolist()[:8])
            + "."
        )
        rows = cast("pd.DataFrame", rows[~incomplete])
    if rows.empty:
        raise ValueError("no rows with an estimate and both interval limits")
    outside = (rows["ci_low"] > rows["estimate"]) | (rows["ci_high"] < rows["estimate"])
    if bool(outside.any()):
        notes.append(
            "WARNING: for "
            + ", ".join(rows.loc[outside, "label"].tolist()[:8])
            + " the estimate lies outside its interval; check that the estimate and CI "
            "columns belong together (same scale: log or exponentiated)."
        )
    if scale == "auto":
        scale = "ratio" if _RATIO_NAME.search(cols["estimate"]) else "difference"
        notes.append(
            f"Scale {scale!r} chosen from the column name {cols['estimate']!r} "
            f"(null line at {1 if scale == 'ratio' else 0}); pass scale to override."
        )
    if scale == "ratio" and bool((rows[["estimate", "ci_low", "ci_high"]] <= 0).any().any()):
        raise ValueError(
            "a ratio scale needs positive estimates and limits; these look like log "
            "ratios or differences: use scale='difference'"
        )
    if scale == "difference" and re.search(r"^coef|log", cols["estimate"], re.I):
        notes.append(
            "Coefficients of logistic or Cox models are log odds / log hazard ratios; "
            "the null line at 0 is right for them. Use the exponentiated columns, if the "
            "table has them, to draw odds or hazard ratios."
        )
    return ForestData(rows=rows.reset_index(drop=True), scale=scale, columns=cols, notes=notes)


_RATIO_TICKS = [0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10, 20, 50, 100]


def _tick(value: float, _pos: int | None = None) -> str:
    return f"{value:g}"


def _fmt(value: float) -> str:
    a = abs(value)
    text = f"{value:.2g}" if a != 0 and (a < 0.01 or a >= 1000) else f"{value:.2f}"
    return text.replace("-", "\u2212")  # typographic minus


def plot_forest(
    data: ForestData,
    stem: Path,
    *,
    x_label: str | None = None,
    title: str | None = None,
    width: str | float = "onehalf",
    show_values: bool = True,
) -> dict[str, str]:
    """Draw the estimates with their intervals, one row each, and the null line."""
    rows = data.rows
    n = len(rows)
    style = Style(width=width, height_mm=max(35.0, 12.0 + 6.5 * n), title=title)
    null = 1.0 if data.scale == "ratio" else 0.0
    with figure_context(style):
        fig, ax = plt.subplots(figsize=style.size_inches())
        ypos = np.arange(n)[::-1]
        est = rows["estimate"].to_numpy(dtype=float)
        lo = rows["ci_low"].to_numpy(dtype=float)
        hi = rows["ci_high"].to_numpy(dtype=float)
        ax.hlines(ypos, lo, hi, color=OKABE_ITO[0], linewidth=1.2)
        ax.plot(est, ypos, "s", color=OKABE_ITO[0], markersize=4.5)
        ax.axvline(null, color=INK, linewidth=0.8, linestyle="--")
        ax.set_yticks(ypos)
        ax.set_yticklabels([pretty(str(t)) for t in rows["label"]])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        if data.scale == "ratio":
            ax.set_xscale("log")
            low, high = ax.get_xlim()
            ticks = [t for t in _RATIO_TICKS if low <= t <= high]
            if len(ticks) >= 2:
                ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.xaxis.set_major_formatter(FuncFormatter(_tick))
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set_ylim(-0.7, n - 0.3)
        default = pretty(data.columns["estimate"]) + " (95% CI)"
        ax.set_xlabel(x_label or default)
        if show_values:
            texts: list[str] = []
            for i in range(n):
                text = f"{_fmt(est[i])} ({_fmt(lo[i])} to {_fmt(hi[i])})"
                if "p" in rows and not math.isnan(float(rows["p"].iloc[i])):
                    text += f"   {format_p(float(rows['p'].iloc[i]))}"
                texts.append(text)
            for y, text in zip(ypos, texts, strict=True):
                ax.annotate(
                    text,
                    xy=(1.02, float(y)),
                    xycoords=("axes fraction", "data"),
                    va="center",
                    ha="left",
                    fontsize=style.font_size - 1,
                )
        if title:
            ax.set_title(title)
        fig.tight_layout()
        files = save_tight(fig, stem, style)
        plt.close(fig)
    return files


def save_tight(fig: Figure, stem: Path, style: Style) -> dict[str, str]:
    """PNG, SVG and PDF, cropped to the drawing so text beside the axes is kept."""
    paths: dict[str, str] = {}
    for fmt in ("png", "svg", "pdf"):
        path = stem.with_suffix(f".{fmt}")
        fig.savefig(
            writable_output(path),
            format=fmt,
            dpi=style.dpi if fmt == "png" else None,
            bbox_inches="tight",
            facecolor="white",
        )
        paths[fmt] = str(path)
    return paths
