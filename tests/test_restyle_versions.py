"""``restyle_figure`` writes the next free version and never overwrites an earlier one."""

from __future__ import annotations

from pathlib import Path

from medmcp_stats.tools.figures import FigureResult, make_figure, restyle_figure

_BASE = "box_EDSS_by_subtype"


def _figure(ms_table: Path, out: Path) -> FigureResult:
    return make_figure(ms_table, "box", y="EDSS", x="subtype", output_dir=out)


def _version(out: Path, n: int) -> dict[str, bytes]:
    """Every file of version *n* (figures in any format, recipe, statistics)."""
    stem = f"{_BASE}_v{n}"
    return {
        p.name: p.read_bytes()
        for p in out.iterdir()
        if p.name.startswith(f"{stem}.") or p.name == f"{stem}_statistics.csv"
    }


def test_three_restyles_give_v2_v3_v4_and_keep_the_earlier_ones(ms_table: Path, out: Path) -> None:
    """Restyling the same original three times: three versions, none overwritten."""
    spec = Path(_figure(ms_table, out)["spec_path"])

    second = restyle_figure(spec, palette="Greys")
    v2 = _version(out, 2)
    third = restyle_figure(spec, palette="Blues")
    v3 = _version(out, 3)
    fourth = restyle_figure(spec, palette="Reds")

    assert second["figure_path"].endswith(f"{_BASE}_v2.png")
    assert third["figure_path"].endswith(f"{_BASE}_v3.png")
    assert fourth["figure_path"].endswith(f"{_BASE}_v4.png")
    assert v2 and _version(out, 2) == v2
    assert v3 and _version(out, 3) == v3


def test_a_version_is_free_only_when_none_of_its_files_exist(ms_table: Path, out: Path) -> None:
    """Other formats count: a version with any file left is taken, whatever the format."""
    spec = Path(_figure(ms_table, out)["spec_path"])
    restyle_figure(spec, palette="Greys", formats=["png", "svg"])
    v2 = _version(out, 2)
    (out / f"{_BASE}_v3.pdf").write_bytes(b"%PDF- an earlier v3, pdf only")
    v3 = _version(out, 3)

    again = restyle_figure(spec, palette="Blues", formats=["pdf"])

    assert set(again["files"]) == {"png", "pdf"}
    assert all(Path(path).stem == f"{_BASE}_v4" for path in again["files"].values())
    assert _version(out, 2) == v2
    assert _version(out, 3) == v3


def test_restyling_a_version_gives_the_next_version_of_the_original(
    ms_table: Path, out: Path
) -> None:
    """``_v2`` restyled is ``_v3`` (not ``_v2_v2``), and again ``_v4``, never over ``_v3``."""
    spec = Path(_figure(ms_table, out)["spec_path"])
    v2_spec = Path(restyle_figure(spec, palette="Greys")["spec_path"])

    third = restyle_figure(v2_spec, title="third")
    v3 = _version(out, 3)
    fourth = restyle_figure(v2_spec, title="fourth")
    fifth = restyle_figure(Path(third["spec_path"]), title="fifth")

    assert third["figure_path"].endswith(f"{_BASE}_v3.png")
    assert fourth["figure_path"].endswith(f"{_BASE}_v4.png")
    assert fifth["figure_path"].endswith(f"{_BASE}_v5.png")
    assert _version(out, 3) == v3
    assert not list(out.glob("*_v2_v*"))
