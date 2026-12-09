"""Render publication figures from a :class:`PlotSpec`.

A spec holds everything needed to draw a figure again — the table, filters,
variables, statistics and style — and is saved as JSON beside the figure. That
is what lets a figure be restyled (colours, labels, size) without redoing the
analysis, and what makes a figure reproducible from its files alone.

Every figure comes with a draft caption naming what the marks show (median and
IQR, mean ± SD …), the test behind any significance marks, the correction for
multiple comparisons, and the group sizes.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
from itertools import combinations
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from scipy import stats

from medmcp_stats.engine import inference
from medmcp_stats.engine.data import (
    apply_where,
    as_category,
    check_order,
    long_format,
    numeric,
    output_file,
    protect_inputs,
    read_table,
    resolve_column,
    writable_output,
)
from medmcp_stats.engine.style import (
    INK,
    Style,
    color_map,
    colormap_name,
    figure_context,
    place_legend,
    resolved_font,
    save,
    single_color,
)

PlotKind = Literal[
    "box",
    "violin",
    "strip",
    "swarm",
    "bar",
    "point",
    "scatter",
    "line",
    "hist",
    "kde",
    "ecdf",
    "heatmap",
    "bland_altman",
    "qq",
]
ErrorBar = Literal["sd", "sem", "ci95", "none"]
Significance = Literal["none", "stars", "p"]
CATEGORICAL_KINDS = {"box", "violin", "strip", "swarm", "bar", "point"}
SPEC_SUFFIX = ".plot.json"
SPEC_VERSION = 1

_ERROR_TEXT = {
    "sd": "mean ± SD",
    "sem": "mean ± SEM",
    "ci95": "mean with 95% confidence interval",
}


@dataclass
class PlotSpec:
    """What to draw. Saved beside the figure as ``<name>.plot.json``.

    Attributes:
        table_path: The table the figure is drawn from.
        kind: The plot type.
        y: Numeric outcome column, or several columns (compared side by side,
            Bland-Altman pair, heatmap set).
        x: Grouping column (categorical kinds), x variable (scatter, line), or
            the variable for distributions when ``y`` is empty.
        hue: Second grouping, shown as colour.
        subject: Subject id column; paired data get lines joining each subject.
        paired: Treat several ``y`` columns as repeated measures of each row.
        where: Row filters, e.g. ``["sex == F", "age >= 40"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        order: Order of the x groups.
        hue_order: Order of the hue groups.
        error: Error bars for bar/point/line and the mean marker on strip/swarm.
        show_points: Overlay individual observations on box/violin/bar.
        regression: Fit line with 95 % band on scatter plots.
        correlation: Correlation shown on scatter/heatmap.
        significance: Significance brackets: none, stars, or p-values.
        comparisons: Pairs of x groups to compare (default: all pairs).
        control: Compare every group against this one instead of all pairs.
        test: Two-group test behind the brackets.
        p_adjust: Correction for multiple comparisons.
        bins: Histogram bins.
        stat: Histogram scale: count, percent or density.
        filename: Output name (without extension).
        style: The look of the figure.
    """

    table_path: str
    kind: PlotKind
    y: str | list[str] | None = None
    x: str | None = None
    hue: str | None = None
    subject: str | None = None
    paired: bool = False
    where: list[str] = field(default_factory=list[str])
    sheet: str | None = None
    order: list[str] | None = None
    hue_order: list[str] | None = None
    error: ErrorBar = "sd"
    show_points: bool = True
    regression: bool = True
    correlation: inference.CorrMethod | Literal["none"] = "none"
    significance: Significance = "none"
    comparisons: list[list[str]] | None = None
    control: str | None = None
    test: inference.PairTest = "auto"
    p_adjust: inference.PAdjust = "holm"
    bins: int | None = None
    stat: Literal["count", "percent", "density"] = "count"
    filename: str | None = None
    style: Style = field(default_factory=Style)

    def to_json(self) -> str:
        """The spec as JSON (with a format version)."""
        return json.dumps({"medmcp_stats_plot": SPEC_VERSION, **asdict(self)}, indent=2)

    @classmethod
    def from_json(cls, text: str) -> PlotSpec:
        """Load a spec written by :meth:`to_json`.

        Raises:
            ValueError: If the JSON is not a medmcp-stats figure spec.
        """
        raw = json.loads(text)
        if not isinstance(raw, dict) or "medmcp_stats_plot" not in raw:
            raise ValueError("not a medmcp-stats figure spec (.plot.json)")
        data = cast("dict[str, object]", raw)
        data.pop("medmcp_stats_plot")
        style_raw = cast("dict[str, object]", data.pop("style", {}) or {})
        known = {f.name for f in fields(Style)}
        style = Style(**{k: v for k, v in style_raw.items() if k in known})  # type: ignore[arg-type]
        spec_known = {f.name for f in fields(cls)}
        return cls(style=style, **{k: v for k, v in data.items() if k in spec_known})  # type: ignore[arg-type]


@dataclass
class Rendered:
    """A drawn figure.

    Attributes:
        files: Format -> path of each written file.
        spec_path: Path of the saved spec (for restyling).
        n: Observations drawn.
        group_sizes: n per group, when the figure has groups.
        caption: Draft figure caption.
        statistics: Pairwise tests behind significance marks, if any.
        notes: Things the person should know (dropped rows, font fallback …).
    """

    files: dict[str, str]
    spec_path: str
    n: int
    group_sizes: dict[str, int]
    caption: str
    statistics: pd.DataFrame | None
    notes: list[str]


# ------------------------------------------------------------------------ helpers


def pretty(name: str) -> str:
    """A column name as an axis label: underscores become spaces."""
    return name.replace("_", " ")


def stars(p: float) -> str:
    """Conventional significance stars (``ns`` when p ≥ 0.05)."""
    if p < 0.0001:
        return "****"
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def format_p(p: float) -> str:
    """``p < 0.001``, ``p = 0.049`` or ``p = 0.34``."""
    if math.isnan(p):
        return "p = n/a"
    if p < 0.001:
        return "p < 0.001"
    if p < 0.1:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"


def _t_ci(values: Sequence[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    m = float(arr.mean())
    if arr.size < 2:
        return m, m
    low, high = stats.t.interval(0.95, arr.size - 1, loc=m, scale=stats.sem(arr))
    return float(low), float(high)


def _errorbar(error: ErrorBar) -> Any:
    """Seaborn's errorbar argument: a name, a callable (t-based 95 % CI), or None."""
    return {"sd": "sd", "sem": "se", "ci95": _t_ci, "none": None}[error]


def _versioned(stem: Path) -> Path:
    """The next free version of the figure *stem*: ``fig`` or ``fig_v2`` -> ``fig_v<N>``.

    Versions count from the original, so restyling ``fig_v2`` gives a version of
    ``fig`` (not ``fig_v2_v2``). ``N`` is one above the highest version that has
    any file beside it (a figure in any format, its recipe or its statistics), so
    no earlier version is overwritten and the numbers follow the order the
    versions were made in.
    """
    match = re.fullmatch(r"(.*)_v(\d+)", stem.name)
    base = match[1] if match else stem.name
    version_file = re.compile(re.escape(base) + r"_v(\d+)(?:\.|_statistics\.csv$)")
    taken = [
        int(found[1])
        for path in stem.parent.iterdir()
        if (found := version_file.match(path.name)) is not None
    ]
    return stem.with_name(f"{base}_v{max([1, *taken]) + 1}")


def _default_stem(spec: PlotSpec) -> str:
    ys = [spec.y] if isinstance(spec.y, str) else list(spec.y or [])
    parts = [spec.kind, *ys[:3]]
    if spec.x:
        parts += ["by" if spec.kind in CATEGORICAL_KINDS else "vs", spec.x]
    if spec.hue:
        parts += ["by", spec.hue]
    return "_".join(parts)


@dataclass
class _Prepared:
    data: pd.DataFrame
    y: str | None
    x: str | None
    hue: str | None
    subject: str | None
    order: list[str] | None
    hue_order: list[str] | None
    dropped: int


def _categories(data: pd.DataFrame, col: str, order: list[str] | None, what: str) -> list[str]:
    data[col] = as_category(cast("pd.Series", data[col]))
    present = data[col].dropna().unique().tolist()
    return check_order(order, [str(p) for p in present], what)


def _prepare(spec: PlotSpec, frame: pd.DataFrame) -> _Prepared:
    """Resolve columns, reshape wide data, and drop rows that cannot be drawn."""
    kind = spec.kind
    before = len(frame)
    hue = resolve_column(frame, spec.hue) if spec.hue else None
    if kind in CATEGORICAL_KINDS:
        if spec.y is None:
            raise ValueError(f"{kind} plots need y (the numeric outcome)")
        data, y, x, sub = long_format(frame, y=spec.y, x=spec.x, subject=spec.subject)
        if not spec.paired and spec.subject is None and isinstance(spec.y, list):
            sub = None
        data = data.copy()
        data[y] = numeric(data, y)
        keep = [c for c in (y, x, hue, sub) if c]
        data = data.dropna(subset=keep)
        order = _categories(data, x, spec.order, "x") if x else None
        if x and order:
            data = data.loc[data[x].isin(order)]
        hue_order = _categories(data, hue, spec.hue_order, "hue") if hue else None
        if hue and hue_order:
            data = data.loc[data[hue].isin(hue_order)]
        dropped = 0 if isinstance(spec.y, list) else before - len(data)
        return _Prepared(data, y, x, hue, sub, order, hue_order, dropped)

    data = frame.copy()
    ys = [spec.y] if isinstance(spec.y, str) else list(spec.y or [])
    y_cols = [resolve_column(data, c) for c in ys]
    x = resolve_column(data, spec.x) if spec.x else None
    sub = resolve_column(data, spec.subject) if spec.subject else None
    if kind in ("hist", "kde", "ecdf", "qq"):
        var = y_cols[0] if y_cols else x
        if var is None:
            raise ValueError(f"{kind} plots need one numeric variable (y)")
        if len(y_cols) > 1:
            raise ValueError(f"{kind} plots show one variable; use hue to split it by group")
        data[var] = numeric(data, var)
        data = data.dropna(subset=[c for c in (var, hue) if c])
        hue_order = _categories(data, hue, spec.hue_order, "hue") if hue else None
        return _Prepared(data, var, None, hue, None, None, hue_order, before - len(data))
    if kind in ("scatter", "line"):
        if not y_cols or x is None or len(y_cols) != 1:
            raise ValueError(f"{kind} plots need one y and one x column")
        y = y_cols[0]
        data[y] = numeric(data, y)
        if kind == "scatter" or pd.api.types.is_numeric_dtype(data[x]):
            data[x] = pd.to_numeric(data[x], errors="coerce")
        data = data.dropna(subset=[c for c in (x, y, hue, sub) if c])
        hue_order = _categories(data, hue, spec.hue_order, "hue") if hue else None
        return _Prepared(data, y, x, hue, sub, None, hue_order, before - len(data))
    if kind == "bland_altman":
        if len(y_cols) != 2:
            raise ValueError("bland_altman needs y = [method_a, method_b]")
        for c in y_cols:
            data[c] = numeric(data, c)
        data = data.dropna(subset=[*y_cols, *([hue] if hue else [])])
        hue_order = _categories(data, hue, spec.hue_order, "hue") if hue else None
        return _Prepared(data, None, None, hue, None, None, hue_order, before - len(data))
    if kind == "heatmap":
        return _Prepared(data, None, None, None, None, None, None, 0)
    raise ValueError(f"unknown plot kind {kind!r}")


# ----------------------------------------------------------------------- drawing


def _group_sizes(p: _Prepared) -> dict[str, int]:
    for column, levels in ((p.x, p.order), (p.hue, p.hue_order)):
        if column and levels:
            size = cast("pd.Series", p.data.groupby(column).size())
            counts = {str(k): int(v) for k, v in size.to_dict().items()}
            return {g: counts.get(g, 0) for g in levels}
    return {}


def _paired_lines(ax: Axes, p: _Prepared) -> None:
    assert p.x and p.y and p.subject and p.order
    pos = {g: i for i, g in enumerate(p.order)}
    wide = p.data.pivot_table(index=p.subject, columns=p.x, values=p.y, aggfunc="mean")
    cols = [g for g in p.order if g in wide.columns]
    positions = np.array([pos[g] for g in cols])
    for row in wide[cols].to_numpy(dtype=float):
        seen = ~np.isnan(row)
        ax.plot(positions[seen], row[seen], color="#9A9A9A", linewidth=0.5, alpha=0.6, zorder=1)


def _draw_categorical(ax: Axes, spec: PlotSpec, p: _Prepared, style: Style) -> list[str]:
    """Box/violin/strip/swarm/bar/point; returns caption fragments."""
    assert p.y is not None
    color_by = p.hue or p.x
    levels = (p.hue_order if p.hue else p.order) or []
    palette = color_map(style, levels) if color_by else None
    common: dict[str, Any] = {"data": p.data, "y": p.y, "ax": ax}
    if p.x:
        common.update({"x": p.x, "order": p.order})
    if color_by:
        common.update({"hue": color_by, "palette": palette})
        if p.hue:
            common["hue_order"] = p.hue_order
        else:
            common["hue_order"] = p.order
            common["legend"] = False
    else:
        common["color"] = single_color(style)
    dodge = p.hue is not None
    paired = p.subject is not None and p.x is not None and not p.hue
    caption: list[str] = []
    err = _errorbar(spec.error)

    if paired:
        _paired_lines(ax, p)
        caption.append("lines join measurements from the same subject")

    point_kw: dict[str, Any] = {
        "data": p.data,
        "x": p.x,
        "y": p.y,
        "ax": ax,
        "order": p.order,
        "size": 2.5,
        "color": INK,
        "alpha": 0.55,
        "linewidth": 0,
        "zorder": 3,
        "legend": False,
    }
    if p.hue:
        point_kw.update(
            {
                "hue": p.hue,
                "hue_order": p.hue_order,
                "dodge": True,
                "palette": {k: INK for k in levels},
            }
        )

    if spec.kind == "box":
        sns.boxplot(
            **common,
            saturation=1,  # exact palette colours; seaborn fades fills by default
            width=0.6,
            linewidth=0.8,
            linecolor=INK,
            showfliers=not spec.show_points,
            fliersize=2,
            dodge=dodge,
        )
        caption.insert(
            0,
            "Boxes show the median and interquartile range; whiskers extend to "
            "the most extreme values within 1.5 × IQR",
        )
        if not spec.show_points:
            caption.append("points beyond the whiskers are shown individually")
    elif spec.kind == "violin":
        sns.violinplot(
            **common,
            saturation=1,  # exact palette colours; seaborn fades fills by default
            cut=0,
            inner="quart",
            linewidth=0.8,
            linecolor=INK,
            density_norm="width",
            dodge=dodge,
        )
        caption.insert(
            0,
            "Violins show the distribution (kernel density, cut at the observed "
            "range); dashed lines mark the median and quartiles",
        )
    elif spec.kind == "bar":
        sns.barplot(
            **common,
            saturation=1,  # exact palette colours; seaborn fades fills by default
            errorbar=err,
            capsize=0.25,
            linewidth=0.8,
            edgecolor=INK,
            err_kws={"linewidth": 0.8, "color": INK},
            dodge=dodge,
        )
        caption.insert(
            0,
            f"Bars show the {_ERROR_TEXT.get(spec.error, 'mean')}"
            if spec.error != "none"
            else "Bars show the mean",
        )
    elif spec.kind == "point":
        sns.pointplot(
            **common,
            errorbar=err,
            capsize=0.15,
            markersize=4,
            linewidth=1.0,
            err_kws={"linewidth": 0.8},
            dodge=cast("bool", 0.3 if dodge else False),  # seaborn takes a float offset
        )
        caption.insert(0, f"Points show the {_ERROR_TEXT.get(spec.error, 'mean')}")
    elif spec.kind in ("strip", "swarm"):
        draw = sns.stripplot if spec.kind == "strip" else sns.swarmplot
        kw = dict(common)
        kw.update({"size": 3.5, "alpha": 0.85, "linewidth": 0.3, "edgecolor": INK, "zorder": 3})
        if spec.kind == "strip":
            kw["jitter"] = 0 if paired else 0.15
        if dodge:
            kw["dodge"] = True
        draw(**kw)
        caption.insert(0, "Each point is one observation")
        if spec.error != "none":
            mean_kw: dict[str, Any] = {
                "data": p.data,
                "x": p.x,
                "y": p.y,
                "ax": ax,
                "order": p.order,
                "errorbar": err,
                "color": INK,
                "markers": "_",
                "markersize": 14,
                "linestyle": "none",
                "capsize": 0.15,
                "err_kws": {"linewidth": 0.9},
                "zorder": 4,
            }
            if p.hue:
                mean_kw.update(
                    {
                        "hue": p.hue,
                        "hue_order": p.hue_order,
                        "dodge": 0.4,
                        "palette": {k: INK for k in levels},
                        "legend": False,
                    }
                )
            sns.pointplot(**mean_kw)
            caption.append(f"black bars show the {_ERROR_TEXT[spec.error]}")
    if spec.show_points and spec.kind in ("box", "violin", "bar"):
        sns.stripplot(**point_kw, jitter=0 if paired else 0.12)
        caption.append("points are individual observations")
    return caption


def _correlation_label(res: inference.Correlation) -> str:
    symbol = {"pearson": "r", "spearman": "ρ", "kendall": "τ"}[res.method]
    return f"{symbol} = {res.r:.2f}, {format_p(res.p_value)}, n = {res.n}"


def _draw_scatter(
    ax: Axes, spec: PlotSpec, p: _Prepared, style: Style, notes: list[str]
) -> list[str]:
    assert p.x and p.y
    caption = ["Each point is one observation"]
    if p.hue and p.hue_order:
        palette = color_map(style, p.hue_order)
        sns.scatterplot(
            data=p.data,
            x=p.x,
            y=p.y,
            hue=p.hue,
            hue_order=p.hue_order,
            palette=palette,
            ax=ax,
            s=14,
            alpha=0.85,
            linewidth=0.3,
            edgecolor="white",
            zorder=3,
        )
        if spec.regression:
            for level in p.hue_order:
                sub = p.data.loc[p.data[p.hue] == level]
                if len(sub) >= 3:
                    sns.regplot(
                        data=sub,
                        x=p.x,
                        y=p.y,
                        ax=ax,
                        scatter=False,
                        ci=95,
                        seed=0,
                        logx=style.log_x,
                        color=palette[level],
                        line_kws={"linewidth": 1.0},
                    )
    else:
        color = single_color(style)
        sns.scatterplot(
            data=p.data,
            x=p.x,
            y=p.y,
            ax=ax,
            s=14,
            alpha=0.85,
            linewidth=0.3,
            edgecolor="white",
            color=color,
            zorder=3,
        )
        if spec.regression and len(p.data) >= 3:
            sns.regplot(
                data=p.data,
                x=p.x,
                y=p.y,
                ax=ax,
                scatter=False,
                ci=95,
                seed=0,
                logx=style.log_x,
                color=INK,
                line_kws={"linewidth": 1.0},
            )
    if spec.regression:
        against = f" against log({pretty(p.x)})" if style.log_x else ""
        caption.append(f"the line is a least-squares fit{against} with its 95% confidence band")
    if spec.correlation != "none":
        res = inference.correlate(p.data, p.x, p.y, method=spec.correlation)
        ax.text(
            0.03,
            0.97,
            _correlation_label(res),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=style.font_size - 1,
        )
        name = {"pearson": "Pearson's r", "spearman": "Spearman's ρ", "kendall": "Kendall's τ"}
        caption.append(f"{name[res.method]} with two-sided p-value")
        notes.extend(res.advisory)
    return caption


def _draw_line(ax: Axes, spec: PlotSpec, p: _Prepared, style: Style) -> list[str]:
    assert p.x and p.y
    err = _errorbar(spec.error)
    caption: list[str] = []
    palette = color_map(style, p.hue_order) if p.hue and p.hue_order else None
    color = None if palette else single_color(style)
    if p.subject:
        sns.lineplot(
            data=p.data,
            x=p.x,
            y=p.y,
            units=p.subject,
            estimator=None,
            hue=p.hue,
            hue_order=p.hue_order,
            palette=palette,
            color=color if not palette else None,
            linewidth=0.5,
            alpha=0.35,
            ax=ax,
            legend=False,
        )
        caption.append("thin lines are individual subjects")
    if spec.error != "none" or not p.subject:
        sns.lineplot(
            data=p.data,
            x=p.x,
            y=p.y,
            hue=p.hue,
            hue_order=p.hue_order,
            palette=palette,
            color=color,
            errorbar=err,
            err_style="bars",
            marker="o",
            markersize=4,
            linewidth=1.2,
            ax=ax,
            err_kws={"capsize": 2, "elinewidth": 0.8},
        )
        caption.insert(
            0, f"Lines show the {_ERROR_TEXT.get(spec.error, 'mean')} at each {pretty(p.x)}"
        )
    return caption


def _draw_distribution(ax: Axes, spec: PlotSpec, p: _Prepared, style: Style) -> list[str]:
    assert p.y
    palette = color_map(style, p.hue_order) if p.hue and p.hue_order else None
    common: dict[str, Any] = {"data": p.data, "x": p.y, "ax": ax}
    if palette:
        common.update({"hue": p.hue, "hue_order": p.hue_order, "palette": palette})
    else:
        common["color"] = single_color(style)
    if spec.kind == "hist":
        if palette:
            sns.histplot(
                **common,
                bins=spec.bins or "auto",
                stat=spec.stat,
                element="step",
                common_norm=False,
                fill=True,
                alpha=0.25,
                linewidth=1.0,
            )
        else:
            sns.histplot(
                **common,
                bins=spec.bins or "auto",
                stat=spec.stat,
                edgecolor="white",
                linewidth=0.4,
                alpha=0.9,
            )
        return [f"Histogram ({spec.stat})"]
    if spec.kind == "kde":
        sns.kdeplot(**common, fill=True, alpha=0.3, linewidth=1.0, common_norm=False, cut=0)
        return ["Kernel density estimates, cut at the observed range"]
    if spec.kind == "ecdf":
        sns.ecdfplot(**common, linewidth=1.2)
        return ["Empirical cumulative distribution"]
    # qq
    groups = p.hue_order if p.hue and p.hue_order else [None]
    for level in groups:
        values = p.data[p.y] if level is None else p.data.loc[p.data[p.hue] == level, p.y]
        fitted = cast(
            "tuple[tuple[np.ndarray, np.ndarray], tuple[float, float, float]]",
            stats.probplot(values.to_numpy(dtype=float)),
        )
        (osm, osr), (slope, intercept, _r) = fitted
        color = palette[level] if palette and level is not None else single_color(style)
        ax.scatter(osm, osr, s=10, color=color, alpha=0.85, linewidth=0, label=level, zorder=3)
        line = np.array([min(osm), max(osm)])
        ax.plot(line, slope * line + intercept, color=color if palette else INK, linewidth=0.9)
    if palette:
        ax.legend()
    ax.set_xlabel("Theoretical quantiles (normal)")
    ax.set_ylabel(f"Observed {pretty(p.y)}")
    return ["Normal Q-Q plot; points on the line indicate normally distributed data"]


def _draw_bland_altman(
    ax: Axes, spec: PlotSpec, frame: pd.DataFrame, p: _Prepared, style: Style
) -> tuple[list[str], dict[str, float]]:
    ys = cast("list[str]", spec.y)
    a_col, b_col = (resolve_column(frame, c) for c in ys)
    a = p.data[a_col].to_numpy(dtype=float)
    b = p.data[b_col].to_numpy(dtype=float)
    mean = (a + b) / 2
    diff = a - b
    # Bias and limits from pingouin (via the agreement engine), the SD from scipy;
    # imported here because the agreement engine imports this module indirectly.
    from medmcp_stats.engine.agreement import limits_of_agreement

    lim = limits_of_agreement(pd.Series(a), pd.Series(b))
    bias, lo, hi = lim.bias, lim.loa_lower, lim.loa_upper
    sd = float(stats.tstd(diff))
    if p.hue and p.hue_order:
        palette = color_map(style, p.hue_order)
        for level in p.hue_order:
            m = (p.data[p.hue] == level).to_numpy()
            ax.scatter(
                mean[m],
                diff[m],
                s=12,
                color=palette[level],
                alpha=0.85,
                linewidth=0,
                label=level,
                zorder=3,
            )
        ax.legend()
    else:
        ax.scatter(mean, diff, s=12, color=single_color(style), alpha=0.85, linewidth=0, zorder=3)
    for value, dash, label in ((bias, "-", "Mean"), (lo, "--", "−1.96 SD"), (hi, "--", "+1.96 SD")):
        ax.axhline(value, color=INK, linewidth=0.8, linestyle=dash)
        ax.annotate(
            f"{label}: {value:.3g}",
            xy=(1.0, value),
            xycoords=("axes fraction", "data"),
            xytext=(2, 0),
            textcoords="offset points",
            va="center",
            ha="left",
            fontsize=style.font_size - 1.5,
        )
    ax.axhline(0, color="#AAAAAA", linewidth=0.5, zorder=0)
    ax.set_xlabel(f"Mean of {pretty(a_col)} and {pretty(b_col)}")
    ax.set_ylabel(f"{pretty(a_col)} − {pretty(b_col)}")
    caption = [
        f"Bland-Altman plot of {pretty(a_col)} against {pretty(b_col)}: difference versus mean "
        f"of each pair; the solid line is the mean difference (bias = {bias:.3g}) and dashed "
        f"lines the 95% limits of agreement ({lo:.3g} to {hi:.3g})"
    ]
    return caption, {"bias": bias, "sd_difference": sd, "loa_lower": lo, "loa_upper": hi}


def _draw_heatmap(
    ax: Axes, spec: PlotSpec, frame: pd.DataFrame, style: Style, notes: list[str]
) -> tuple[list[str], int, pd.DataFrame]:
    if spec.y:
        cols = [resolve_column(frame, c) for c in ([spec.y] if isinstance(spec.y, str) else spec.y)]
    else:
        cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c])]
    if len(cols) < 2:
        raise ValueError("a heatmap needs at least 2 numeric columns")
    if len(cols) > 30:
        raise ValueError(f"{len(cols)} columns is too many for a readable heatmap; pick up to 30")
    data = pd.DataFrame({c: numeric(frame, c) for c in cols})
    method = "pearson" if spec.correlation in ("none", "auto") else spec.correlation
    r = data.corr(method=method)
    rows: list[dict[str, object]] = []
    for a, b in combinations(cols, 2):
        pair = cast("pd.DataFrame", data[[a, b]]).dropna()
        if len(pair) >= 3:
            res = inference.correlate(pair, a, b, method=method)
            rows.append(
                {"variable_a": a, "variable_b": b, "n": res.n, "r": res.r, "p_value": res.p_value}
            )
    table = pd.DataFrame(rows)
    if not table.empty and spec.p_adjust != "none" and len(table) > 1:
        from statsmodels.stats.multitest import multipletests

        method_map = {"holm": "holm", "bonferroni": "bonferroni", "fdr_bh": "fdr_bh"}
        table["p_adjusted"] = multipletests(table["p_value"], method=method_map[spec.p_adjust])[1]
    elif not table.empty:
        table["p_adjusted"] = table["p_value"]
    annot = r.map(lambda v: f"{v:.2f}")
    if spec.significance != "none" and not table.empty:
        for _, row in table.iterrows():
            mark = stars(float(cast("float", row["p_adjusted"])))
            if mark != "ns":
                for i, j in (
                    (row["variable_a"], row["variable_b"]),
                    (row["variable_b"], row["variable_a"]),
                ):
                    annot.loc[i, j] = f"{annot.loc[i, j]}{mark}"
    mask = np.triu(np.ones_like(r, dtype=bool), k=1)
    cmap = colormap_name(style.palette, "RdBu_r")
    labels = [pretty(c) for c in cols]
    sns.heatmap(
        r,
        mask=mask,
        cmap=cmap,
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        annot=annot.to_numpy(),
        fmt="",
        annot_kws={"fontsize": max(style.font_size - 2, 4)},
        linewidths=0.5,
        linecolor="white",
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={"shrink": 0.7, "label": f"{method.capitalize()} correlation"},
        ax=ax,
    )
    ax.tick_params(length=0)
    sns.despine(ax=ax, left=True, bottom=True)
    caption = [f"{method.capitalize()} correlation matrix (pairwise complete observations)"]
    if spec.significance != "none":
        adj = inference.ADJUST_NAMES[spec.p_adjust]
        caption.append(
            f"stars mark {adj}-corrected significance (* p < 0.05, ** p < 0.01, "
            "*** p < 0.001, **** p < 0.0001)"
        )
    n_total = int(data.dropna(how="all").shape[0])
    return caption, n_total, table


# -------------------------------------------------------------------- brackets


def _pairs(spec: PlotSpec, order: list[str]) -> list[tuple[str, str]]:
    if spec.comparisons:
        pairs: list[tuple[str, str]] = []
        for pair in spec.comparisons:
            if len(pair) != 2:
                raise ValueError(f"each comparison is a pair of groups; got {pair}")
            pairs.append((str(pair[0]), str(pair[1])))
        return pairs
    if spec.control is not None:
        control = str(spec.control)
        if control not in order:
            raise ValueError(f"control {control!r} is not a group; groups: {order}")
        return [(control, g) for g in order if g != control]
    pairs = list(combinations(order, 2))
    if len(pairs) > 6:
        raise ValueError(
            f"{len(order)} groups give {len(pairs)} pairs, too many brackets for a readable "
            "figure; pass comparisons (the pairs that matter) or a control group"
        )
    return pairs


def _draw_brackets(
    ax: Axes,
    table: pd.DataFrame,
    order: list[str],
    mode: Significance,
    log_y: bool,
    data_top: float,
    font_size: float,
) -> None:
    pos = {g: i for i, g in enumerate(order)}
    lo, hi = ax.get_ylim()

    def fwd(v: float) -> float:
        return math.log10(v) if log_y else v

    def back(v: float) -> float:
        return 10**v if log_y else v

    top = fwd(data_top)
    span = max(fwd(hi), top) - fwd(lo)
    step = span * 0.09
    tick = span * 0.02

    def span_of(row: dict[str, Any]) -> int:
        return abs(pos[str(row["group_a"])] - pos[str(row["group_b"])])

    rows = sorted(cast("list[dict[str, Any]]", table.to_dict("records")), key=span_of)
    levels: list[list[tuple[int, int]]] = []
    for row in rows:
        a, b = sorted((pos[str(row["group_a"])], pos[str(row["group_b"])]))
        level = 0
        while level < len(levels) and any(not (b < s or a > e) for s, e in levels[level]):
            level += 1
        if level == len(levels):
            levels.append([])
        levels[level].append((a, b))
        y = top + step * 0.5 + level * step
        ax.plot(
            [a, a, b, b],
            [back(y), back(y + tick), back(y + tick), back(y)],
            color=INK,
            linewidth=0.8,
            clip_on=False,
        )
        p = float(row["p_adjusted"])
        label = stars(p) if mode == "stars" else format_p(p)
        ax.text(
            (a + b) / 2,
            back(y + tick),
            label,
            ha="center",
            va="bottom",
            fontsize=font_size - (0 if mode == "stars" and label != "ns" else 1),
        )
    new_top = top + step * (len(levels) + 0.7)
    ax.set_ylim(lo, back(new_top))
    # Keep the axis line and ticks to the data range; brackets sit above it.
    ax.spines["left"].set_bounds(lo, back(top))
    ax.set_yticks([t for t in ax.get_yticks() if fwd(lo) - 1e-9 <= fwd(t) <= top + 1e-9])
    ax.set_ylim(lo, back(new_top))


# ------------------------------------------------------------------------ render


def _apply_axes(
    ax: Axes, spec: PlotSpec, p: _Prepared | None, style: Style, sizes: dict[str, int]
) -> None:
    if spec.kind in ("heatmap",):
        if style.title:
            ax.set_title(style.title)
        return
    if style.log_x:
        ax.set_xscale("log")
    if style.log_y:
        ax.set_yscale("log")
    if style.x_min is not None or style.x_max is not None:
        ax.set_xlim(left=style.x_min, right=style.x_max)
    if style.y_min is not None or style.y_max is not None:
        ax.set_ylim(bottom=style.y_min, top=style.y_max)
    if p is not None and spec.kind not in ("qq", "bland_altman"):
        if spec.kind in ("hist", "kde", "ecdf"):
            default_x = pretty(p.y or "")
            default_y = {
                "hist": spec.stat.capitalize(),
                "kde": "Density",
                "ecdf": "Cumulative proportion",
            }[spec.kind]
        else:
            default_x = pretty(p.x) if p.x and p.x not in ("variable",) else ""
            default_y = pretty(p.y) if p.y and p.y != "value" else "Value"
        ax.set_xlabel(default_x)
        ax.set_ylabel(default_y)
    if style.x_label is not None:
        ax.set_xlabel(style.x_label)
    if style.y_label is not None:
        ax.set_ylabel(style.y_label)
    if style.title:
        ax.set_title(style.title)
    if spec.kind in CATEGORICAL_KINDS and p is not None and p.x and p.order:
        names = [pretty(g) if p.x == "variable" else g for g in p.order]
        labels = [f"{g}\n(n = {sizes.get(g, 0)})" if style.show_n else g for g in names]
        ax.set_xticks(range(len(p.order)), labels)
        rotation = style.x_tick_rotation
        if rotation is None:
            # Rotate only when the labels would run into each other: compare the
            # widest label (≈0.6 em per character) with the space per group.
            slot_pt = style.size_inches()[0] * 72 * 0.8 / len(names)
            widest_pt = max(len(g) for g in names) * (style.font_size - 1) * 0.6
            rotation = 30.0 if widest_pt > slot_pt * 0.9 else 0.0
        if rotation:
            plt.setp(ax.get_xticklabels(), rotation=rotation, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0)


def render(
    spec: PlotSpec, output_dir: str | Path | None = None, *, stem: Path | None = None
) -> Rendered:
    """Draw *spec* and write the figure files and the spec.

    Args:
        spec: What to draw.
        output_dir: Directory for every output file, used as given; ``None`` for
            ``results/medmcp/stats/`` (MedMCP's file convention).
        stem: Explicit output path without extension (used when restyling).

    Returns:
        The written files, caption, and statistics.
    """
    style = spec.style
    style.validate()
    frame = read_table(spec.table_path, spec.sheet)
    frame = apply_where(frame, spec.where)
    notes: list[str] = []
    if spec.significance != "none" and spec.kind not in CATEGORICAL_KINDS | {"heatmap"}:
        raise ValueError("significance brackets apply to box, violin, strip, swarm, bar and point")

    if stem is None:
        stem = output_file(output_dir, spec.filename, _default_stem(spec), "")
    stem.parent.mkdir(parents=True, exist_ok=True)

    aspect = 1.0 if spec.kind == "heatmap" else None
    extra: dict[str, float] = {}
    statistics: pd.DataFrame | None = None
    with figure_context(style), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        # seaborn calls matplotlib APIs that 3.11 deprecates; nothing to act on here.
        warnings.simplefilter("ignore", category=DeprecationWarning)
        warnings.simplefilter("ignore", category=PendingDeprecationWarning)
        fig, ax = plt.subplots(figsize=style.size_inches(aspect), layout="constrained")
        p: _Prepared | None = None
        sizes: dict[str, int] = {}
        if spec.kind == "heatmap":
            caption, n, statistics = _draw_heatmap(ax, spec, frame, style, notes)
        else:
            p = _prepare(spec, frame)
            if p.data.empty:
                raise ValueError("no complete rows to plot")
            n = (
                len(p.data)
                if not (p.subject and spec.kind in CATEGORICAL_KINDS)
                else int(cast("pd.Series", p.data[p.subject]).nunique())
            )
            sizes = _group_sizes(p)
            if spec.kind in CATEGORICAL_KINDS:
                caption = _draw_categorical(ax, spec, p, style)
            elif spec.kind == "scatter":
                caption = _draw_scatter(ax, spec, p, style, notes)
            elif spec.kind == "line":
                caption = _draw_line(ax, spec, p, style)
            elif spec.kind == "bland_altman":
                caption, extra = _draw_bland_altman(ax, spec, frame, p, style)
            else:
                caption = _draw_distribution(ax, spec, p, style)
            if p.dropped:
                notes.append(f"{p.dropped} rows with missing or non-numeric values were left out")

        _apply_axes(ax, spec, p, style, sizes)

        if spec.significance != "none" and spec.kind in CATEGORICAL_KINDS:
            assert p is not None and p.y is not None
            if p.hue or not p.x or not p.order:
                raise ValueError("significance brackets need groups on x and no hue")
            gd = inference.group_data(
                p.data, value=p.y, group=p.x, subject=p.subject, order=p.order
            )
            pairs = _pairs(spec, p.order)
            statistics, used = inference.pairwise(gd, pairs, test=spec.test, p_adjust=spec.p_adjust)
            # dataLim covers every drawn artist (points, whiskers, error bars).
            data_top = max(float(ax.dataLim.y1), float(cast("pd.Series", p.data[p.y]).max()))
            _draw_brackets(
                ax, statistics, p.order, spec.significance, style.log_y, data_top, style.font_size
            )
            how = inference.TEST_NAMES[used]
            corrected = (
                f", {inference.ADJUST_NAMES[spec.p_adjust]}-corrected for {len(pairs)} comparisons"
                if spec.p_adjust != "none" and len(pairs) > 1
                else ""
            )
            reason = " (chosen from the normality checks)" if spec.test == "auto" else ""
            marks = (
                "ns p ≥ 0.05, * p < 0.05, ** p < 0.01, *** p < 0.001, **** p < 0.0001"
                if spec.significance == "stars"
                else "p-values shown"
            )
            caption.append(f"groups compared with {how}{reason}{corrected}; {marks}")

        legend_title = style.legend_title
        if legend_title is None and p is not None and p.hue:
            legend_title = pretty(p.hue)
        entries = len(p.hue_order) if p is not None and p.hue_order else 0
        place_legend(ax, style, legend_title, entries)

        files = save(fig, stem, style)
        plt.close(fig)

    if sizes:
        caption.append("n = " + ", ".join(f"{v} ({k})" for k, v in sizes.items()))
    else:
        caption.append(f"n = {n}")
    text = "; ".join(c for c in caption if c)
    text = text[0].upper() + text[1:] + "."
    font = resolved_font(style.font)
    wanted = style.font if style.font not in ("sans", "serif") else None
    if wanted and font != wanted:
        notes.append(f"font {wanted!r} is not installed; used {font}")
    if extra:
        notes.append("Bland-Altman: " + ", ".join(f"{k} = {v:.4g}" for k, v in extra.items()))
    spec_path = stem.with_name(stem.name + SPEC_SUFFIX)
    writable_output(spec_path).write_text(spec.to_json())
    return Rendered(files, str(spec_path), n, sizes, text, statistics, notes)


def restyle(spec_path: str | Path, changes: dict[str, object]) -> tuple[PlotSpec, Rendered]:
    """Re-draw a saved figure with changes, as a new version beside the old one.

    ``changes`` may hold any :class:`Style` field and the display-only spec
    fields (order, error, show_points, significance, …); ``None`` values mean
    "keep".

    Raises:
        ValueError: If a change names an unknown setting.
    """
    path = Path(spec_path)
    if not path.name.endswith(SPEC_SUFFIX):
        raise ValueError(f"expected a {SPEC_SUFFIX} file written next to a figure")
    spec = PlotSpec.from_json(path.read_text())
    style_fields = {f.name for f in fields(Style)}
    spec_fields = {f.name for f in fields(PlotSpec)} - {"table_path", "style", "filename"}
    for key, value in changes.items():
        if value is None:
            continue
        if key in style_fields:
            setattr(spec.style, key, value)
        elif key in spec_fields:
            setattr(spec, key, value)
        else:
            raise ValueError(f"unknown setting {key!r}")
    old_stem = path.with_name(path.name[: -len(SPEC_SUFFIX)])
    new_stem = _versioned(old_stem)
    with protect_inputs(path, spec.table_path):
        return spec, render(spec, path.parent, stem=new_stem)
