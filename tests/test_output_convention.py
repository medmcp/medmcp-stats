"""MedMCP's file convention: where each tool writes, what it calls it, and the sidecars.

Without ``output_dir`` every result goes to ``<workspace>/results/medmcp/stats/``;
a folder the user names is used as is; a ``filename`` the user names is the
file's name; every written table and figure gets a ``.json`` sidecar that says
what made it. The workspace is ``MEDMCP_WORKSPACE`` (a container finds its bind
mount instead).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medmcp_stats import _outputs
from medmcp_stats.engine.data import output_file
from medmcp_stats.tools.agreement import agreement
from medmcp_stats.tools.analysis import compare_groups, contingency_test, describe_table
from medmcp_stats.tools.diagnostic import diagnostic_performance
from medmcp_stats.tools.figures import make_figure, restyle_figure
from medmcp_stats.tools.frequencies import frequencies
from medmcp_stats.tools.icc import intraclass_correlation
from medmcp_stats.tools.impute import impute
from medmcp_stats.tools.power import power_analysis
from medmcp_stats.tools.regression import regress
from medmcp_stats.tools.reporting import adjust_pvalues, forest_plot
from medmcp_stats.tools.survival import survival_analysis
from medmcp_stats.tools.table_one import table_one


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A workspace with a data folder holding one clinical table."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    rng = np.random.default_rng(3)
    n = 60
    truth = rng.binomial(1, 0.4, n)
    frame = pd.DataFrame(
        {
            "patient_id": [f"P{i:03d}" for i in range(n)],
            "group": rng.choice(["A", "B"], n),
            "sex": rng.choice(["F", "M"], n),
            "age": rng.normal(45, 10, n).round(),
            "edss": rng.integers(0, 8, n).astype(float),
            "days": rng.integers(30, 900, n),
            "status": rng.binomial(1, 0.5, n),
            "truth": truth,
            "prob": (0.3 * truth + rng.uniform(0, 0.7, n)).round(3),
            "reader_a": rng.normal(10, 2, n).round(2),
        }
    )
    frame["reader_b"] = (frame["reader_a"] + rng.normal(0, 0.5, n)).round(2)
    frame.loc[[3, 7], "age"] = np.nan
    data = tmp_path / "study"
    data.mkdir()
    frame.to_csv(data / "clinical.csv", index=False)
    return tmp_path


def _table(ws: Path) -> Path:
    return ws / "study" / "clinical.csv"


def _results(ws: Path) -> Path:
    return ws / "results" / "medmcp" / "stats"


def _sidecar(path: str | Path) -> dict[str, object]:
    found = _outputs.sidecar_path(path)
    assert found.is_file(), f"no sidecar for {path}"
    return json.loads(found.read_text())


# Every writing tool, called without output_dir or filename -> the file names it writes.
Call = Callable[[Path], dict[str, object]]
DEFAULTS: list[tuple[str, Call, list[str]]] = [
    (
        "describe_table",
        lambda t: dict(describe_table(t)),
        ["clinical_describe.csv"],
    ),
    (
        "frequencies",
        lambda t: dict(frequencies(t, ["group"])),
        ["frequencies_group.csv"],
    ),
    ("table_one", lambda t: dict(table_one(t, groupby="group")), ["table1_by_group.csv"]),
    (
        "compare_groups",
        lambda t: dict(compare_groups(t, y="age", x="group")),
        ["compare_age_by_group.csv"],
    ),
    (
        "contingency_test",
        lambda t: dict(contingency_test(t, "group", "sex")),
        ["contingency_group_by_sex.csv"],
    ),
    (
        "regress",
        lambda t: dict(regress(t, outcome="edss", predictors=["age"])),
        ["regression_edss.csv"],
    ),
    (
        "make_figure",
        lambda t: dict(make_figure(t, "box", y="age", x="group")),
        ["box_age_by_group.png", "box_age_by_group.plot.json"],
    ),
    (
        "survival_analysis",
        lambda t: dict(
            survival_analysis(t, duration="days", event="status", groups="group", cox=True)
        ),
        ["km_days_by_group.png", "km_days_by_group_summary.csv", "km_days_by_group_cox.csv"],
    ),
    ("impute", lambda t: dict(impute(t)), ["clinical_imputed.csv"]),
    (
        "adjust_pvalues",
        lambda t: dict(adjust_pvalues(p_values=[0.01, 0.04, 0.2])),
        ["pvalues_fdr_bh.csv"],
    ),
    (
        "diagnostic_performance",
        lambda t: dict(
            diagnostic_performance(
                t, truth="truth", score="prob", score_is_probability=True, n_bootstrap=200
            )
        ),
        [
            "diagnostic_prob_vs_truth_roc.png",
            "diagnostic_prob_vs_truth_calibration.csv",
            "diagnostic_prob_vs_truth_decision_curve.pdf",
        ],
    ),
    (
        "agreement",
        lambda t: dict(agreement(t, "continuous", raters=["reader_a", "reader_b"])),
        [
            "agreement_reader_a_vs_reader_b_statistics.csv",
            "agreement_reader_a_vs_reader_b_bland_altman.png",
        ],
    ),
    (
        "intraclass_correlation",
        lambda t: dict(intraclass_correlation(t, raters=["reader_a", "reader_b"])),
        ["icc_reader_a_reader_b_statistics.csv"],
    ),
]


@pytest.mark.parametrize(("name", "call", "expected"), DEFAULTS, ids=[d[0] for d in DEFAULTS])
def test_default_place_names_and_sidecars(
    workspace: Path, name: str, call: Call, expected: list[str]
) -> None:
    """No output_dir: results/medmcp/stats/<name>; every file has a sidecar; paths returned."""
    result = call(_table(workspace))
    out = _results(workspace)
    names = sorted(p.name for p in out.iterdir())
    for file in expected:
        assert file in names, f"{name}: {file} not in {names}"
    # The recipe (.plot.json) is the figure's own settings file, covered by its sidecar.
    written = [p for p in out.iterdir() if p.suffix != ".json"]
    for path in written:
        record = _sidecar(path)
        generated = record["GeneratedBy"]
        assert isinstance(generated, list)
        assert generated[0]["Name"] == "medmcp-stats"
        assert generated[0]["Tool"] == name
        expected_sources = [] if name == "adjust_pvalues" else [str(_table(workspace))]
        assert record["Sources"] == expected_sources
        assert record["MedMCPConvention"] == _outputs.CONVENTION_VERSION
    sidecars = result["sidecar_paths"]
    assert isinstance(sidecars, list)
    assert {Path(str(s)) for s in sidecars} == {_outputs.sidecar_path(p) for p in written}
    # The data folder stays as it was.
    assert sorted(p.name for p in (workspace / "study").iterdir()) == ["clinical.csv"]


def test_named_output_dir_is_used_as_is(workspace: Path) -> None:
    """A folder the user names takes the files with the convention's names."""
    named = workspace / "paper" / "tables"
    res = regress(_table(workspace), outcome="edss", predictors=["age"], output_dir=named)
    assert res["coefficients_path"] == str(named / "regression_edss.csv")
    assert res["sidecar_paths"] == [str(named / "regression_edss.json")]
    assert not _results(workspace).exists()


def test_named_filename_is_the_files_name(workspace: Path) -> None:
    """A filename the user names is used (the tool's own extension is not doubled)."""
    res = regress(_table(workspace), outcome="edss", predictors=["age"], filename="cox_edss6.csv")
    assert res["coefficients_path"] == str(_results(workspace) / "cox_edss6.csv")
    res2 = table_one(_table(workspace), filename="baseline")
    assert res2["csv_path"] == str(_results(workspace) / "baseline.csv")
    assert res2["markdown_path"] == str(_results(workspace) / "baseline.md")
    assert res2["sidecar_paths"] == [str(_results(workspace) / "baseline.json")]


def test_sidecar_records_the_settings(workspace: Path) -> None:
    """Parameters hold what shaped the result; unset options are left out."""
    res = frequencies(_table(workspace), ["group"], top=1, where=["sex == F"])
    record = _sidecar(res["csv_path"])
    assert record["Parameters"] == {"columns": ["group"], "top": 1, "where": ["sex == F"]}


def test_figure_formats_share_one_sidecar_and_restyle_gets_its_own(workspace: Path) -> None:
    """PNG, SVG and PDF of a figure share ``<stem>.json``; a restyled version has its own."""
    fig = make_figure(_table(workspace), "box", y="age", x="group", formats=["png", "pdf"])
    out = _results(workspace)
    assert fig["sidecar_paths"] == [str(out / "box_age_by_group.json")]
    assert _sidecar(fig["files"]["pdf"])["Parameters"]["kind"] == "box"  # type: ignore[index]
    v2 = restyle_figure(Path(fig["spec_path"]), title="Age")
    assert v2["figure_path"] == str(out / "box_age_by_group_v2.png")
    record = _sidecar(v2["figure_path"])
    assert record["Sources"] == [fig["spec_path"], str(_table(workspace))]
    assert record["GeneratedBy"][0]["Tool"] == "restyle_figure"  # type: ignore[index]


def test_forest_plot_of_a_result_lies_beside_it_by_name(workspace: Path) -> None:
    """A figure drawn from one results table carries that table's stem."""
    reg = regress(_table(workspace), outcome="edss", predictors=["age", "sex"])
    res = forest_plot(Path(reg["coefficients_path"]))
    assert res["figure_path"] == str(_results(workspace) / "regression_edss_forest.png")
    assert _sidecar(res["figure_path"])["Sources"] == [reg["coefficients_path"]]


def test_power_curve_only_on_request(workspace: Path) -> None:
    """Without output_dir no file is written; with it, the curve and its sidecar."""
    res = power_analysis("two_sample_t", effect_size=0.5)
    assert res["figure_path"] is None and res["files"] == {} and res["sidecar_paths"] == []
    assert not (workspace / "results").exists()
    named = workspace / "planning"
    res = power_analysis("two_sample_t", effect_size=0.5, output_dir=named)
    assert res["figure_path"] == str(named / "power_two_sample_t.png")
    assert set(res["files"]) == {"png", "svg", "pdf"}
    assert _sidecar(res["figure_path"])["Parameters"]["effect_size"] == 0.5  # type: ignore[index]


def test_output_file_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only this stack's own extensions come off a filename; a source stem leads."""
    monkeypatch.setenv("MEDMCP_WORKSPACE", str(tmp_path))
    out = tmp_path / "results" / "medmcp" / "stats"
    assert output_file(None, "v1.2 final", "x", ".csv") == out / "v1_2_final.csv"
    assert output_file(None, "fig.plot.json", "x", "") == out / "fig"
    assert output_file(None, None, "imputed", ".csv", source="/d/ms.csv.gz") == (
        out / "ms_imputed.csv"
    )
    assert output_file(tmp_path / "mine", None, "x", ".csv") == tmp_path / "mine" / "x.csv"
