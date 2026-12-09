"""Tool adapters: JSON-safe results with display rules.

Pattern for testing MCP tools: call the plain Python function directly.
No MCP server or subprocess needed — tools are just annotated functions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pandas as pd
import pingouin as pg
import pytest

from medmcp_stats.tools.analysis import (
    check_assumptions,
    compare_groups,
    contingency_test,
    correlate,
    describe_table,
)
from medmcp_stats.tools.figures import make_figure, restyle_figure


def _json_safe(result: object) -> None:
    """Results cross JSON-RPC: no NaN, no numpy types."""
    json.dumps(result, allow_nan=False)


def test_describe_table(ms_table: Path, out: Path) -> None:
    """Every column is summarised; ids are flagged, not listed."""
    result = describe_table(ms_table, output_dir=out)
    _json_safe(result)
    by_name = {c["column"]: c for c in result["columns"]}
    assert by_name["patient_id"]["type"] == "text / identifier-like"
    assert "P001" not in json.dumps(result)
    assert Path(result["summary_path"]).is_file()
    assert "DISPLAY RULES" in result["_render"]


def test_check_assumptions(ms_table: Path) -> None:
    """Normality per group and a recommended test."""
    result = check_assumptions(ms_table, "lesion_volume_ml", "subtype")
    _json_safe(result)
    assert set(result["groups"]) == {"RRMS", "SPMS", "PPMS"}
    assert result["recommended_test"] == "Kruskal-Wallis test"


def test_compare_groups_long_and_wide(ms_table: Path, out: Path) -> None:
    """Long and wide layouts both work and produce a manuscript sentence."""
    long = compare_groups(ms_table, "lesion_volume_ml", "subtype", output_dir=out)
    _json_safe(long)
    assert long["test"] == "Kruskal-Wallis test"
    assert len(long["posthoc"]) == 3
    assert long["report_sentence"].startswith(
        "lesion_volume_ml did not differ significantly between subtype groups"
    )
    assert Path(long["results_path"]).is_file()

    wide = compare_groups(ms_table, ["nfl_baseline", "nfl_month12"], paired=True, output_dir=out)
    _json_safe(wide)
    assert wide["paired"] is True
    assert wide["report_sentence"].startswith("nfl_baseline and nfl_month12 differed")


def test_compare_groups_with_filter(ms_table: Path, out: Path) -> None:
    """Filters narrow the rows before testing."""
    result = compare_groups(
        ms_table, "age", "subtype", where=["sex == F"], method="anova", output_dir=out
    )
    assert sum(g["n"] for g in result["groups"]) < 90  # type: ignore[misc]


def test_compare_groups_two_groups_gives_mean_difference(ms_table: Path, out: Path) -> None:
    """A t-test reports the mean difference its pingouin CI belongs to, with direction."""
    result = compare_groups(ms_table, "age", "sex", method="welch", output_dir=out)
    _json_safe(result)
    frame = pd.read_csv(ms_table)
    f, m = frame.loc[frame["sex"] == "F", "age"], frame.loc[frame["sex"] == "M", "age"]
    md = result["mean_difference"]
    assert md is not None and md["direction"] == "F minus M"
    assert md["estimate"] == pytest.approx(f.mean() - m.mean(), abs=1e-4)
    ref = pg.ttest(f, m, correction=cast("str", True))  # stubs type it as str
    ci = result["mean_difference_ci95"]
    assert ci is not None
    assert ci[0] == pytest.approx(float(ref["CI95"].iloc[0][0]), abs=1e-2)
    assert "mean difference" in result["report_sentence"]
    assert "negligible" in result["_render"] and "confounded" in result["_render"]
    mw = compare_groups(ms_table, "age", "sex", method="mannwhitney", output_dir=out)
    assert mw["mean_difference"] is None


def test_correlate(ms_table: Path) -> None:
    """Correlation with CI, auto method and a sentence."""
    result = correlate(ms_table, "lesion_volume_ml", "EDSS", covariates=["age"])
    _json_safe(result)
    assert result["method"] == "spearman"
    assert "controlling for age" in result["report_sentence"]


def test_contingency(ms_table: Path, out: Path) -> None:
    """Counts, test and odds ratio for a 2x2 table."""
    result = contingency_test(ms_table, "relapse", "sex", output_dir=out)
    _json_safe(result)
    assert result["odds_ratio"] is not None
    assert sum(sum(r.values()) for r in result["observed"].values()) == 90


def test_make_and_restyle_figure(ms_table: Path, out: Path) -> None:
    """A figure, then a restyled version beside it."""
    fig = make_figure(
        ms_table, "box", y="EDSS", x="subtype", significance="stars", y_label="EDSS", output_dir=out
    )
    _json_safe(fig)
    assert fig["figure_path"].endswith(".png")
    assert len(fig["statistics"]) == 3
    assert fig["statistics_path"] and Path(fig["statistics_path"]).is_file()
    again = restyle_figure(Path(fig["spec_path"]), palette="Greys", colors={"PPMS": "firebrick"})
    _json_safe(again)
    assert again["figure_path"].endswith("_v2.png")
