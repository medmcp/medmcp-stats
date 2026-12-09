"""Tools: draw a publication figure from a table, and restyle a drawn figure."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Literal, TypedDict

from medmcp_stats.engine import inference
from medmcp_stats.engine.data import refuses_overwriting_inputs
from medmcp_stats.engine.plots import ErrorBar, PlotKind, PlotSpec, Rendered, Significance, restyle
from medmcp_stats.engine.plots import render as _render
from medmcp_stats.engine.style import Style
from medmcp_stats.tools._common import PRIVACY, records, sidecars, write_csv

Width = Literal["single", "onehalf", "double"]
Legend = Literal["auto", "right", "top", "inside", "none"]
Format = Literal["png", "svg", "pdf", "tiff"]


class FigureResult(TypedDict):
    """A drawn figure.

    Attributes:
        figure_path: The PNG, shown in the workspace viewer.
        files: Every written file by format (vector SVG/PDF for journals).
        spec_path: The figure's recipe; pass it to ``restyle_figure``.
        n: Observations (or subjects, for paired data) drawn.
        group_sizes: n per group.
        caption: Draft figure legend describing marks, test and n.
        statistics: Pairwise tests behind significance marks (or heatmap
            correlations), if any.
        statistics_path: Those statistics as CSV, if any.
        sidecar_paths: The ``.json`` sidecar of the figure (one for all its
            formats) and of the statistics CSV: sources and settings.
        notes: Things to tell the user (left-out rows, font fallback …).
        _render: Mandatory display instructions for this result.
    """

    figure_path: str
    files: dict[str, str]
    spec_path: str
    n: int
    group_sizes: dict[str, int]
    caption: str
    statistics: list[dict[str, object]]
    statistics_path: str | None
    sidecar_paths: list[str]
    notes: list[str]
    _render: str


_RENDER = (
    "DISPLAY RULES — follow exactly:\n"
    "Say the figure is ready and give figure_path (the viewer shows the PNG) and the "
    "vector files (svg/pdf) for journal submission. Quote the caption as a draft figure "
    "legend. If statistics are present, report the adjusted p-values per pair. Relay "
    "every note.\n" + PRIVACY + "\n"
    "NEXT ACTION: offer changes with restyle_figure (colours, labels, order, size, font, "
    "error bars, significance marks) or the matching test with compare_groups."
)


def _result(
    rendered: Rendered, spec: PlotSpec, *, tool: str, sources: list[str | Path]
) -> FigureResult:
    stats_rows: list[dict[str, object]] = []
    stats_path: str | None = None
    if rendered.statistics is not None and not rendered.statistics.empty:
        stats_rows = records(rendered.statistics)
        stem = Path(rendered.spec_path).name.removesuffix(".plot.json")
        stats_path = write_csv(
            rendered.statistics, Path(rendered.spec_path).with_name(f"{stem}_statistics.csv")
        )
    # The recipe (.plot.json) holds every setting itself; the figure's sidecar
    # names the table it was drawn from and repeats the settings.
    settings = {k: v for k, v in asdict(spec).items() if k not in ("table_path", "filename")}
    sidecar_paths = sidecars(
        [rendered.files["png"], stats_path], tool=tool, sources=sources, parameters=settings
    )
    return FigureResult(
        figure_path=rendered.files["png"],
        files=rendered.files,
        spec_path=rendered.spec_path,
        n=rendered.n,
        group_sizes=rendered.group_sizes,
        caption=rendered.caption,
        statistics=stats_rows,
        statistics_path=stats_path,
        sidecar_paths=sidecar_paths,
        notes=rendered.notes,
        _render=_RENDER,
    )


@refuses_overwriting_inputs("table_path")
def make_figure(
    table_path: Path,
    kind: PlotKind,
    y: str | list[str] | None = None,
    x: str | None = None,
    hue: str | None = None,
    subject: str | None = None,
    paired: bool = False,
    where: list[str] | None = None,
    sheet: str | None = None,
    order: list[str] | None = None,
    hue_order: list[str] | None = None,
    error: ErrorBar = "sd",
    show_points: bool = True,
    regression: bool = True,
    correlation: inference.CorrMethod | Literal["none"] = "none",
    significance: Significance = "none",
    comparisons: list[list[str]] | None = None,
    control: str | None = None,
    test: inference.PairTest = "auto",
    p_adjust: inference.PAdjust = "holm",
    bins: int | None = None,
    stat: Literal["count", "percent", "density"] = "count",
    width: Width | float = "single",
    height_mm: float | None = None,
    font: str = "sans",
    font_size: float = 8.0,
    palette: str | None = None,
    colors: dict[str, str] | None = None,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    legend: Legend = "auto",
    legend_title: str | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    x_min: float | None = None,
    x_max: float | None = None,
    log_x: bool = False,
    log_y: bool = False,
    grid: bool = False,
    x_tick_rotation: float | None = None,
    show_n: bool = False,
    dpi: int = 300,
    formats: list[Format] | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> FigureResult:
    """Draw a publication-quality figure from a CSV/TSV/Excel table.

    Sized to a journal column, colour-blind-safe colours, 300 dpi PNG plus
    editable SVG and PDF. Returns a draft figure legend and a recipe file for
    ``restyle_figure``.

    Kinds and the columns they use:

    - ``box``, ``violin``, ``strip``, ``swarm``, ``bar``, ``point``: numeric ``y``
      by group ``x`` (optional ``hue``). Several ``y`` columns and no ``x`` puts
      the columns side by side (e.g. baseline vs follow-up; ``paired=True``
      joins each row's values with a line). ``subject`` marks long-format paired
      data. ``significance`` adds brackets with stars or p-values.
    - ``scatter``: numeric ``y`` against numeric ``x``; ``regression`` line,
      ``correlation`` shown on the plot.
    - ``line``: ``y`` over ``x`` (e.g. visit), mean ± error; with ``subject``,
      each subject's trajectory is drawn thinly underneath.
    - ``hist``, ``kde``, ``ecdf``, ``qq``: distribution of one ``y``, split by
      ``hue``.
    - ``heatmap``: correlation matrix of the ``y`` columns (default: all numeric).
    - ``bland_altman``: agreement of ``y = [method_a, method_b]``.

    Args:
        table_path: Absolute path to the table (.csv, .tsv, .xlsx, .xls).
        kind: Plot type (see above).
        y: Outcome column, or a list of columns.
        x: Group column (categorical kinds) or x variable (scatter, line).
        hue: Second grouping shown as colour.
        subject: Subject id column for paired / repeated measurements.
        paired: Several ``y`` columns are repeated measures of each row.
        where: Row filters, e.g. ``["sex == F", "age >= 40", "subtype in RRMS, SPMS"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        order: Order of the x groups.
        hue_order: Order of the hue groups.
        error: Error bars: ``sd``, ``sem``, ``ci95`` or ``none``.
        show_points: Overlay individual observations on box/violin/bar.
        regression: Regression line with 95 % band on scatter plots.
        correlation: ``auto``, ``pearson``, ``spearman``, ``kendall`` or ``none``.
        significance: Brackets: ``none``, ``stars`` or ``p``.
        comparisons: Group pairs to bracket, e.g. ``[["RRMS", "SPMS"]]`` (default all).
        control: Bracket every group against this one.
        test: Test behind the brackets: ``auto`` (from normality checks), ``ttest``,
            ``welch``, ``mannwhitney``, ``paired_ttest``, ``wilcoxon``.
        p_adjust: ``holm``, ``bonferroni``, ``fdr_bh`` or ``none``.
        bins: Histogram bins.
        stat: Histogram scale.
        width: ``single`` (89 mm), ``onehalf`` (120 mm), ``double`` (183 mm) or mm.
        height_mm: Height in mm.
        font: ``sans``, ``serif`` or a family name.
        font_size: Base font size in pt (journals: 7-9).
        palette: ``okabe_ito`` (default, colour-blind safe), a seaborn/matplotlib
            palette (``colorblind``, ``Set2``, ``viridis``, ``Greys``), one colour,
            or comma-separated colours (``"#1b9e77, #d95f02"``).
        colors: Colour per group, e.g. ``{"RRMS": "steelblue", "SPMS": "#d95f02"}``.
        title: Title (journals usually put it in the legend instead).
        x_label: X-axis label, units included (e.g. ``"Lesion volume (mL)"``).
        y_label: Y-axis label.
        legend: ``auto``, ``right``, ``top``, ``inside`` or ``none``.
        legend_title: Legend title.
        y_min: Lower y limit.
        y_max: Upper y limit.
        x_min: Lower x limit.
        x_max: Upper x limit.
        log_x: Log-scale x.
        log_y: Log-scale y.
        grid: Light horizontal grid.
        x_tick_rotation: Degrees to rotate x labels (default: only if they collide).
        show_n: Add "(n = …)" under each group label.
        dpi: PNG/TIFF resolution (300 for most journals, 600 for line art).
        formats: Files to write (default png, svg, pdf; tiff on request).
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output name the user asked for, without extension (default
            from the kind and columns, e.g. ``box_EDSS_by_subtype``).

    Returns:
        A :class:`FigureResult`.
    """
    style = Style(
        width=width,
        height_mm=height_mm,
        font=font,
        font_size=font_size,
        palette=palette,
        colors=dict(colors or {}),
        title=title,
        x_label=x_label,
        y_label=y_label,
        legend=legend,
        legend_title=legend_title,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        log_x=log_x,
        log_y=log_y,
        grid=grid,
        x_tick_rotation=x_tick_rotation,
        show_n=show_n,
        dpi=dpi,
        formats=list(formats or ["png", "svg", "pdf"]),
    )
    spec = PlotSpec(
        table_path=str(Path(table_path)),
        kind=kind,
        y=y,
        x=x,
        hue=hue,
        subject=subject,
        paired=paired,
        where=list(where or []),
        sheet=sheet,
        order=order,
        hue_order=hue_order,
        error=error,
        show_points=show_points,
        regression=regression,
        correlation=correlation,
        significance=significance,
        comparisons=comparisons,
        control=control,
        test=test,
        p_adjust=p_adjust,
        bins=bins,
        stat=stat,
        filename=filename,
        style=style,
    )
    return _result(_render(spec, output_dir), spec, tool="make_figure", sources=[Path(table_path)])


@refuses_overwriting_inputs("spec_path")
def restyle_figure(  # noqa: D417 - the other options are documented on make_figure
    spec_path: Path,
    order: list[str] | None = None,
    hue_order: list[str] | None = None,
    error: ErrorBar | None = None,
    show_points: bool | None = None,
    regression: bool | None = None,
    correlation: inference.CorrMethod | Literal["none"] | None = None,
    significance: Significance | None = None,
    comparisons: list[list[str]] | None = None,
    control: str | None = None,
    test: inference.PairTest | None = None,
    p_adjust: inference.PAdjust | None = None,
    bins: int | None = None,
    width: Width | float | None = None,
    height_mm: float | None = None,
    font: str | None = None,
    font_size: float | None = None,
    palette: str | None = None,
    colors: dict[str, str] | None = None,
    title: str | None = None,
    x_label: str | None = None,
    y_label: str | None = None,
    legend: Legend | None = None,
    legend_title: str | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    x_min: float | None = None,
    x_max: float | None = None,
    log_x: bool | None = None,
    log_y: bool | None = None,
    grid: bool | None = None,
    x_tick_rotation: float | None = None,
    show_n: bool | None = None,
    dpi: int | None = None,
    formats: list[Format] | None = None,
) -> FigureResult:
    """Change how a figure from ``make_figure`` looks, keeping its data and analysis.

    Give only what should change; everything else stays as it was. Every option
    means the same as in ``make_figure`` (``colors`` merges with earlier choices;
    an empty ``title`` removes it). Each call writes the next free version beside
    the original (``_v2``, ``_v3`` …, also when a version is restyled); no earlier
    version is ever overwritten.

    Args:
        spec_path: The ``.plot.json`` recipe returned by ``make_figure``.

    Returns:
        A :class:`FigureResult` for the new version.
    """
    changes: dict[str, object] = {
        "order": order,
        "hue_order": hue_order,
        "error": error,
        "show_points": show_points,
        "regression": regression,
        "correlation": correlation,
        "significance": significance,
        "comparisons": comparisons,
        "control": control,
        "test": test,
        "p_adjust": p_adjust,
        "bins": bins,
        "width": width,
        "height_mm": height_mm,
        "font": font,
        "font_size": font_size,
        "palette": palette,
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "legend": legend,
        "legend_title": legend_title,
        "y_min": y_min,
        "y_max": y_max,
        "x_min": x_min,
        "x_max": x_max,
        "log_x": log_x,
        "log_y": log_y,
        "grid": grid,
        "x_tick_rotation": x_tick_rotation,
        "show_n": show_n,
        "dpi": dpi,
        "formats": list(formats) if formats else None,
    }
    if colors:
        current = PlotSpec.from_json(Path(spec_path).read_text()).style.colors
        changes["colors"] = {**current, **colors}
    new_spec, rendered = restyle(spec_path, changes)
    return _result(
        rendered,
        new_spec,
        tool="restyle_figure",
        sources=[Path(spec_path), Path(new_spec.table_path)],
    )
