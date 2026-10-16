"""Figures: every kind renders at journal size, with vector text and a caption."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from medmcp_stats.engine.plots import PlotSpec, render, restyle
from medmcp_stats.engine.style import Style

KINDS: list[tuple[str, dict[str, object]]] = [
    ("box", {"y": "lesion_volume_ml", "x": "subtype"}),
    ("violin", {"y": "EDSS", "x": "subtype", "hue": "sex"}),
    ("strip", {"y": ["nfl_baseline", "nfl_month12"], "paired": True}),
    ("swarm", {"y": "age", "x": "sex"}),
    ("bar", {"y": "age", "x": "subtype", "error": "sem"}),
    ("point", {"y": "EDSS", "x": "subtype", "hue": "sex", "error": "ci95"}),
    ("scatter", {"y": "EDSS", "x": "lesion_volume_ml", "correlation": "auto"}),
    ("line", {"y": "EDSS", "x": "subtype"}),
    ("hist", {"y": "lesion_volume_ml", "hue": "subtype"}),
    ("kde", {"y": "age", "hue": "sex"}),
    ("ecdf", {"y": "age"}),
    ("qq", {"y": "age"}),
    ("heatmap", {"y": ["age", "EDSS", "lesion_volume_ml"], "significance": "stars"}),
    ("bland_altman", {"y": ["nfl_baseline", "nfl_month12"]}),
]


@pytest.mark.parametrize(("kind", "options"), KINDS, ids=[k for k, _ in KINDS])
def test_every_kind_renders(
    ms_table: Path, out: Path, kind: str, options: dict[str, object]
) -> None:
    """PNG, SVG and PDF are written next to a reloadable spec, with a caption."""
    rendered = render(PlotSpec(str(ms_table), kind, **options), out)  # type: ignore[arg-type]
    for fmt in ("png", "svg", "pdf"):
        assert Path(rendered.files[fmt]).is_file()
    assert rendered.caption.endswith(".")
    assert "n = " in rendered.caption
    spec = PlotSpec.from_json(Path(rendered.spec_path).read_text())
    assert spec.kind == kind


def test_journal_size_and_editable_text(ms_table: Path, out: Path) -> None:
    """Single column at 300 dpi is 89 mm wide; SVG keeps text, PDF embeds TrueType."""
    rendered = render(PlotSpec(str(ms_table), "box", y="age", x="subtype"), out)
    with Image.open(rendered.files["png"]) as png:
        assert abs(png.width - 89 / 25.4 * 300) <= 1
    assert "<text" in Path(rendered.files["svg"]).read_text()
    pdf = Path(rendered.files["pdf"]).read_bytes()
    assert b"/FontFile2" in pdf  # TrueType embedded, not Type 3
    assert b"/Type3" not in pdf


def test_double_column_and_tiff(ms_table: Path, out: Path) -> None:
    """Width presets and TIFF output for journals that ask for it."""
    style = Style(width="double", dpi=600, formats=["tiff"])
    rendered = render(PlotSpec(str(ms_table), "box", y="age", x="subtype", style=style), out)
    with Image.open(rendered.files["tiff"]) as tiff:
        assert abs(tiff.width - 183 / 25.4 * 600) <= 1


def test_significance_brackets_report_their_test(ms_table: Path, out: Path) -> None:
    """Brackets come with the pairwise table and a caption naming test and correction."""
    rendered = render(
        PlotSpec(str(ms_table), "box", y="lesion_volume_ml", x="subtype", significance="stars"), out
    )
    assert rendered.statistics is not None
    assert len(rendered.statistics) == 3
    assert "Mann-Whitney" in rendered.caption
    assert "Holm-corrected for 3 comparisons" in rendered.caption


def test_brackets_against_control(ms_table: Path, out: Path) -> None:
    """A control group gives k-1 comparisons."""
    spec = PlotSpec(
        str(ms_table), "box", y="age", x="subtype", significance="p", control="RRMS", test="ttest"
    )
    rendered = render(spec, out)
    assert rendered.statistics is not None
    assert set(rendered.statistics["group_a"]) == {"RRMS"}


def test_brackets_refuse_hue(ms_table: Path, out: Path) -> None:
    """Brackets with a second grouping would be ambiguous."""
    spec = PlotSpec(str(ms_table), "box", y="age", x="subtype", hue="sex", significance="stars")
    with pytest.raises(ValueError, match="no hue"):
        render(spec, out)


def test_paired_brackets_use_paired_test(ms_table: Path, out: Path) -> None:
    """Wide paired columns are tested with a paired test."""
    spec = PlotSpec(
        str(ms_table), "strip", y=["nfl_baseline", "nfl_month12"], paired=True, significance="p"
    )
    rendered = render(spec, out)
    assert "paired t-test" in rendered.caption or "Wilcoxon" in rendered.caption
    assert rendered.n == 90


def test_filter_and_order(ms_table: Path, out: Path) -> None:
    """Row filters apply; group order is respected and validated."""
    spec = PlotSpec(
        str(ms_table), "box", y="age", x="subtype", where=["sex == F"], order=["SPMS", "RRMS"]
    )
    rendered = render(spec, out)
    assert list(rendered.group_sizes) == ["SPMS", "RRMS"]
    bad = PlotSpec(str(ms_table), "box", y="age", x="subtype", order=["CIS"])
    with pytest.raises(ValueError, match="not in the data"):
        render(bad, out)


def test_restyle_writes_new_versions(ms_table: Path, out: Path) -> None:
    """Restyling keeps the analysis, applies changes, and keeps old versions."""
    first = render(PlotSpec(str(ms_table), "box", y="age", x="subtype"), out)
    _, second = restyle(first.spec_path, {"palette": "Greys", "y_label": "Age (years)"})
    _, third = restyle(second.spec_path, {"colors": {"PPMS": "firebrick"}, "y_label": None})
    assert Path(first.files["png"]).is_file()
    assert second.files["png"].endswith("_v2.png")
    assert third.files["png"].endswith("_v3.png")
    saved = json.loads(Path(third.spec_path).read_text())
    assert saved["style"]["palette"] == "Greys"
    assert saved["style"]["y_label"] == "Age (years)"  # None means keep
    assert saved["style"]["colors"] == {"PPMS": "firebrick"}


def test_restyle_rejects_unknown_setting(ms_table: Path, out: Path) -> None:
    """A misspelt setting is an error, not silently ignored."""
    first = render(PlotSpec(str(ms_table), "box", y="age", x="subtype"), out)
    with pytest.raises(ValueError, match="unknown setting"):
        restyle(first.spec_path, {"colour": "red"})


@pytest.mark.parametrize(
    ("style", "message"),
    [
        (Style(colors={"CIS": "red"}), "not in the plot"),
        (Style(colors={"RRMS": "notacolour"}), "not valid colours"),
        (Style(palette="nonsense_palette"), "unknown palette"),
        (Style(width="quarter"), "width must be"),
        (Style(formats=["bmp"]), "unsupported formats"),
    ],
)
def test_bad_style(ms_table: Path, out: Path, style: Style, message: str) -> None:
    """Style mistakes fail with a message that says how to fix them."""
    with pytest.raises(ValueError, match=message):
        render(PlotSpec(str(ms_table), "box", y="age", x="subtype", style=style), out)


def test_filename_cannot_escape(ms_table: Path, out: Path) -> None:
    """A filename with path parts is reduced to a safe name inside the output dir."""
    spec = PlotSpec(str(ms_table), "box", y="age", x="subtype", filename="../../evil fig")
    rendered = render(spec, out)
    assert Path(rendered.files["png"]).parent == out
