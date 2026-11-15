"""Figure style for publication: journal sizes, fonts, colour-blind-safe colours.

Defaults follow common journal requirements: figures are sized to a real column
width (single 89 mm, 1.5 column 120 mm, double 183 mm), text is 7-9 pt in a sans
serif face, lines are thin, the top and right spines are removed, and colours
come from the Okabe-Ito palette, which stays distinguishable with the common
forms of colour blindness and in greyscale print. Vector outputs keep text as
text (SVG) or embed TrueType fonts (PDF), so a journal or an illustrator can
edit them.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import colors as mcolors
from matplotlib import font_manager
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from medmcp_stats.engine.data import writable_output

# PDF/SVG font subsetting logs every pruned table at INFO: noise on stderr.
logging.getLogger("fontTools").setLevel(logging.WARNING)

WIDTHS_MM: dict[str, float] = {"single": 89.0, "onehalf": 120.0, "double": 183.0}
_DEFAULT_ASPECT: dict[str, float] = {"single": 0.8, "onehalf": 0.65, "double": 0.5}

# Okabe & Ito (2008), ordered so the first few are the most distinct on white;
# yellow is late because it is faint on a white background.
OKABE_ITO: list[str] = [
    "#0072B2",  # blue
    "#E69F00",  # orange
    "#009E73",  # bluish green
    "#D55E00",  # vermillion
    "#56B4E9",  # sky blue
    "#CC79A7",  # reddish purple
    "#F0E442",  # yellow
    "#000000",  # black
]
_PALETTE_ALIASES = {"okabe_ito", "okabe-ito", "okabeito", "default", "colorblind_safe"}

FONT_STACKS: dict[str, list[str]] = {
    "sans": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "serif": ["Times New Roman", "Times", "Liberation Serif", "DejaVu Serif"],
}

FORMATS = ("png", "svg", "pdf", "tiff")
INK = "#222222"


@dataclass
class Style:
    """Everything about how a figure looks, separate from what it shows.

    Attributes:
        width: ``"single"``, ``"onehalf"``, ``"double"`` or a width in mm.
        height_mm: Height in mm (default: from the width).
        font: ``"sans"``, ``"serif"`` or a font family name.
        font_size: Base font size in points (tick labels are 1 pt smaller).
        palette: Palette name (``okabe_ito``, any seaborn/matplotlib palette such
            as ``colorblind``, ``Set2``, ``viridis``, ``Greys``), one colour, or a
            comma-separated list of colours.
        colors: Explicit colour per group label, overriding the palette.
        title: Figure title (journals usually want none; it goes in the caption).
        x_label: X-axis label (default: the column name).
        y_label: Y-axis label (default: the column name).
        legend: ``"auto"``, ``"right"``, ``"top"``, ``"inside"`` or ``"none"``.
        legend_title: Legend title (default: the grouping column).
        x_min: Lower x limit.
        x_max: Upper x limit.
        y_min: Lower y limit.
        y_max: Upper y limit.
        log_x: Logarithmic x axis.
        log_y: Logarithmic y axis.
        grid: Light horizontal grid lines.
        x_tick_rotation: Rotate x tick labels by this many degrees (default: auto).
        show_n: Add ``(n = …)`` under each group label.
        dpi: Resolution of raster outputs (PNG, TIFF).
        formats: Files to write; PNG is always written for the viewer.
    """

    width: str | float = "single"
    height_mm: float | None = None
    font: str = "sans"
    font_size: float = 8.0
    palette: str | None = None
    colors: dict[str, str] = field(default_factory=dict[str, str])
    title: str | None = None
    x_label: str | None = None
    y_label: str | None = None
    legend: str = "auto"
    legend_title: str | None = None
    x_min: float | None = None
    x_max: float | None = None
    y_min: float | None = None
    y_max: float | None = None
    log_x: bool = False
    log_y: bool = False
    grid: bool = False
    x_tick_rotation: float | None = None
    show_n: bool = False
    dpi: int = 300
    formats: list[str] = field(default_factory=lambda: ["png", "svg", "pdf"])

    def size_inches(self, aspect: float | None = None) -> tuple[float, float]:
        """Figure size in inches from the width preset and height."""
        if isinstance(self.width, str):
            if self.width not in WIDTHS_MM:
                raise ValueError(f"width must be one of {list(WIDTHS_MM)} or a number in mm")
            width_mm = WIDTHS_MM[self.width]
            ratio = _DEFAULT_ASPECT[self.width]
        else:
            width_mm = float(self.width)
            if not 20 <= width_mm <= 500:
                raise ValueError("width in mm must be between 20 and 500")
            ratio = 0.75
        if aspect is not None:
            ratio = aspect
        height_mm = self.height_mm if self.height_mm else width_mm * ratio
        return width_mm / 25.4, height_mm / 25.4

    def validate(self) -> None:
        """Raise ValueError for settings that cannot be honoured."""
        if self.legend not in ("auto", "right", "top", "inside", "none"):
            raise ValueError("legend must be auto, right, top, inside or none")
        if not 4 <= self.font_size <= 24:
            raise ValueError("font_size must be between 4 and 24 pt")
        if not 72 <= self.dpi <= 1200:
            raise ValueError("dpi must be between 72 and 1200")
        unknown = [f for f in self.formats if f not in FORMATS]
        if unknown:
            raise ValueError(f"unsupported formats {unknown}; choose from {list(FORMATS)}")
        bad = [f"{k}: {v}" for k, v in self.colors.items() if not mcolors.is_color_like(v)]
        if bad:
            raise ValueError(f"not valid colours: {bad}")
        self.size_inches()


def _installed() -> set[str]:
    return {f.name for f in font_manager.fontManager.ttflist}


def font_family(font: str) -> list[str]:
    """The installed part of the fallback list for a font setting.

    Only installed families are passed on, so matplotlib never logs a
    "font not found" line per text element.
    """
    stack = FONT_STACKS.get(font.lower(), [font, *FONT_STACKS["sans"]])
    installed = _installed()
    return [name for name in stack if name in installed] or ["DejaVu Sans"]


def resolved_font(font: str) -> str:
    """The family matplotlib will actually use for *font*."""
    return font_family(font)[0]


@contextmanager
def figure_context(style: Style) -> Iterator[None]:
    """Apply publication rcParams for the duration of one figure."""
    size = style.font_size
    rc: dict[str, Any] = {
        "font.family": font_family(style.font),
        "font.size": size,
        "axes.labelsize": size,
        "axes.titlesize": size + 1,
        "xtick.labelsize": size - 1,
        "ytick.labelsize": size - 1,
        "legend.fontsize": size - 1,
        "legend.title_fontsize": size - 1,
        "axes.linewidth": 0.8,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "lines.linewidth": 1.0,
        "patch.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": style.grid,
        "axes.grid.axis": "y",
        "grid.color": "#DDDDDD",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "figure.dpi": 100,
        "savefig.dpi": style.dpi,
        "svg.fonttype": "none",  # keep text editable in SVG
        "pdf.fonttype": 42,  # embed TrueType, not Type 3, in PDF
        "ps.fonttype": 42,
        "legend.frameon": False,
    }
    with sns.axes_style("ticks"), plt.rc_context(cast("Any", rc)):
        yield


def _palette_list(palette: str | None, n: int) -> list[str]:
    n = max(n, 1)
    if palette is None or palette.lower() in _PALETTE_ALIASES:
        if n <= len(OKABE_ITO):
            return OKABE_ITO[:n]
        return [mcolors.to_hex(c) for c in sns.color_palette("husl", n)]
    if "," in palette:
        items = [p.strip() for p in palette.split(",") if p.strip()]
        bad = [p for p in items if not mcolors.is_color_like(p)]
        if bad:
            raise ValueError(f"not valid colours: {bad}")
        return [mcolors.to_hex(items[i % len(items)]) for i in range(n)]
    if mcolors.is_color_like(palette) and palette not in plt.colormaps():
        return [mcolors.to_hex(palette)] * n
    try:
        if palette in ("Greys", "greys", "grey", "gray"):
            shades = sns.color_palette("Greys", n + 2)[2:] if n > 1 else [(0.5, 0.5, 0.5)]
            return [mcolors.to_hex(c) for c in shades]
        return [mcolors.to_hex(c) for c in sns.color_palette(palette, n)]
    except ValueError as exc:
        raise ValueError(
            f"unknown palette {palette!r}; use okabe_ito, a seaborn/matplotlib palette name "
            "(colorblind, Set2, viridis, Greys …), one colour, or a comma-separated list"
        ) from exc


def color_map(style: Style, levels: Sequence[str]) -> dict[str, str]:
    """Colour per level: the palette, then explicit ``colors`` on top.

    Raises:
        ValueError: If ``colors`` names a level that is not in the data.
    """
    base = _palette_list(style.palette, len(levels))
    mapping = {lvl: base[i] for i, lvl in enumerate(levels)}
    unknown = [k for k in style.colors if k not in mapping]
    if unknown and levels:
        raise ValueError(f"colors names groups not in the plot: {unknown}; groups: {list(levels)}")
    mapping.update({k: mcolors.to_hex(v) for k, v in style.colors.items() if k in mapping})
    return mapping


def single_color(style: Style) -> str:
    """The colour for a plot without groups."""
    if "all" in style.colors:
        return mcolors.to_hex(style.colors["all"])
    return _palette_list(style.palette, 1)[0]


def place_legend(ax: Axes, style: Style, title: str | None, n_entries: int) -> None:
    """Position (or remove) the legend according to ``style.legend``."""
    legend = ax.get_legend()
    if legend is None:
        return
    where = style.legend
    if where == "none":
        legend.remove()
        return
    if where == "auto":
        where = "inside" if n_entries <= 4 else "right"
    kwargs: dict[str, Any] = {"title": title, "frameon": False}
    if where == "right":
        sns.move_legend(ax, "center left", bbox_to_anchor=(1.0, 0.5), **kwargs)
    elif where == "top":
        sns.move_legend(
            ax, "lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(n_entries, 5), **kwargs
        )
    else:
        sns.move_legend(ax, "best", **kwargs)


def save(fig: Figure, stem: Path, style: Style) -> dict[str, str]:
    """Write the figure in each requested format; PNG is always included.

    Returns:
        Format -> absolute path.
    """
    formats = list(dict.fromkeys(["png", *style.formats]))
    paths: dict[str, str] = {}
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        kwargs: dict[str, Any] = {"format": fmt, "facecolor": "white"}
        if fmt in ("png", "tiff"):
            kwargs["dpi"] = style.dpi
        if fmt == "tiff":
            kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(writable_output(path), **kwargs)
        paths[fmt] = str(path)
    return paths


def is_color(value: str) -> bool:
    """Whether matplotlib understands *value* as a colour."""
    return bool(mcolors.is_color_like(value))


def colormap_name(palette: str | None, default: str) -> str:
    """A matplotlib colormap name for continuous colour (heatmaps).

    Raises:
        ValueError: If *palette* is not a known colormap.
    """
    if palette is None or palette.lower() in _PALETTE_ALIASES:
        return default
    if palette not in plt.colormaps():
        raise ValueError(
            f"heatmaps need a colormap name (e.g. RdBu_r, vlag, viridis); got {palette!r}"
        )
    return palette


def colors_for(mapping: Mapping[str, str], levels: Sequence[str]) -> list[str]:
    """Colours in level order."""
    return [mapping[lvl] for lvl in levels]
