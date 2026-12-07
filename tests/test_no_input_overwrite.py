"""No tool writes a result over one of its own input files.

For each tool that writes files, :func:`_assert_never_overwrites_input` runs it
once to learn which files it writes, then puts the input table at each written
path that a table could have (``.csv`` ...) and runs the same call again with
that table and its folder as ``output_dir``: the call must refuse and leave the
table byte for byte as it was.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from medmcp_stats.engine.data import SUPPORTED_SUFFIXES, protect_inputs, writable_output
from medmcp_stats.tools.agreement import agreement
from medmcp_stats.tools.analysis import compare_groups, contingency_test, describe_table
from medmcp_stats.tools.diagnostic import diagnostic_performance
from medmcp_stats.tools.figures import make_figure, restyle_figure
from medmcp_stats.tools.frequencies import frequencies
from medmcp_stats.tools.icc import intraclass_correlation
from medmcp_stats.tools.impute import impute
from medmcp_stats.tools.regression import regress
from medmcp_stats.tools.reporting import adjust_pvalues, forest_plot
from medmcp_stats.tools.survival import survival_analysis
from medmcp_stats.tools.table_one import table_one
from medmcp_stats.tools.time_varying import cox_time_varying

REFUSAL = "input of this call|folder of the table"
Call = Callable[[Path, Path], object]


def _cohort() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 40
    score = rng.normal(0, 1, n)
    truth = (score + rng.normal(0, 1, n) > 0).astype(int)
    reader_a = rng.integers(1, 4, n)
    return pd.DataFrame(
        {
            "subject": [f"s{i:02d}" for i in range(n)],
            "group": ["A", "B"] * (n // 2),
            "sex": rng.choice(["F", "M"], n),
            "age": rng.integers(20, 80, n).astype(float),
            "score": score,
            "prob": 1 / (1 + np.exp(-score)),
            "truth": truth,
            "days": rng.integers(10, 500, n),
            "status": rng.integers(0, 2, n),
            "reader_a": reader_a,
            "reader_b": np.clip(reader_a + rng.integers(-1, 2, n), 1, 3),
            "rater_c": np.clip(reader_a + rng.integers(-1, 2, n), 1, 3),
        }
    )


def _intervals() -> pd.DataFrame:
    frame = _cohort()
    frame["t0"] = 0
    frame["t1"] = frame["days"]
    return frame


def _coefficients() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "term": ["Intercept", "age", "sex[T.M]"],
            "coef": [1.2, 0.03, -0.4],
            "p_value": [0.0001, 0.003, 0.046],
            "ci_low": [0.6, 0.01, -0.8],
            "ci_high": [1.8, 0.05, -0.01],
        }
    )


def _assert_never_overwrites_input(tmp_path: Path, frame: pd.DataFrame, call: Call) -> int:
    """Run *call* on every written path that could be its input; return how many refused."""
    probe = tmp_path / "probe"
    (probe / "data").mkdir(parents=True)
    table = probe / "data" / "input.csv"
    frame.to_csv(table, index=False)
    call(table, probe / "out")
    written = sorted(p for p in (probe / "out").rglob("*") if p.is_file())
    assert written, "the tool wrote nothing"
    refused = 0
    for number, target in enumerate(p for p in written if p.name.endswith(SUPPORTED_SUFFIXES)):
        case = tmp_path / f"case{number}"
        case.mkdir()
        source = case / target.name
        frame.to_csv(source, index=False)
        before = source.read_bytes()
        try:
            call(source, case)
        except ValueError as exc:
            assert re.search(REFUSAL, str(exc)), exc
            refused += 1
        assert source.read_bytes() == before
    return refused


# (tool, table, call, a written name can equal the input)
CASES: list[tuple[str, Callable[[], pd.DataFrame], Call, bool]] = [
    ("describe_table", _cohort, lambda t, o: describe_table(t, output_dir=o), False),
    (
        "frequencies",
        _cohort,
        lambda t, o: frequencies(t, ["group"], filename="r", output_dir=o),
        True,
    ),
    ("table_one", _cohort, lambda t, o: table_one(t, filename="r", output_dir=o), True),
    (
        "compare_groups",
        _cohort,
        lambda t, o: compare_groups(t, y="age", x="group", output_dir=o),
        True,
    ),
    (
        "contingency_test",
        _cohort,
        lambda t, o: contingency_test(t, "group", "sex", output_dir=o),
        True,
    ),
    (
        "regress",
        _cohort,
        lambda t, o: regress(t, outcome="age", predictors=["score"], filename="r", output_dir=o),
        True,
    ),
    (
        "survival_analysis",
        _cohort,
        lambda t, o: survival_analysis(
            t, duration="days", event="status", filename="r", output_dir=o
        ),
        True,
    ),
    (
        "cox_time_varying",
        _intervals,
        lambda t, o: cox_time_varying(
            t,
            subject="subject",
            event="status",
            start="t0",
            stop="t1",
            covariates=["age"],
            output_dir=o,
        ),
        True,
    ),
    ("impute", _cohort, lambda t, o: impute(t, method="median", filename="r", output_dir=o), True),
    (
        "adjust_pvalues",
        _coefficients,
        lambda t, o: adjust_pvalues(table_path=t, p_column="p_value", filename="r", output_dir=o),
        True,
    ),
    (
        "diagnostic_performance",
        _cohort,
        lambda t, o: diagnostic_performance(
            t,
            truth="truth",
            score="prob",
            score_is_probability=True,
            n_bootstrap=200,
            filename="r",
            output_dir=o,
        ),
        True,
    ),
    (
        "agreement",
        _cohort,
        lambda t, o: agreement(
            t,
            "ordinal",
            raters=["reader_a", "reader_b"],
            n_bootstrap=200,
            filename="r",
            output_dir=o,
        ),
        True,
    ),
    (
        "intraclass_correlation",
        _cohort,
        lambda t, o: intraclass_correlation(
            t, raters=["reader_a", "reader_b", "rater_c"], filename="r", output_dir=o
        ),
        True,
    ),
    # Figures only: no written name is one a table can have.
    (
        "make_figure",
        _cohort,
        lambda t, o: make_figure(t, "box", y="age", x="group", output_dir=o),
        False,
    ),
    ("forest_plot", _coefficients, lambda t, o: forest_plot(t, filename="r", output_dir=o), False),
]


@pytest.mark.parametrize(
    ("frame", "call", "collides"),
    [pytest.param(f, c, x, id=name) for name, f, c, x in CASES],
)
def test_tool_never_overwrites_its_input(
    tmp_path: Path, frame: Callable[[], pd.DataFrame], call: Call, collides: bool
) -> None:
    """Refused (input unchanged) wherever a written path is the input table."""
    refused = _assert_never_overwrites_input(tmp_path, frame(), call)
    assert (refused > 0) is collides


def test_restyle_figure_never_overwrites_its_recipe_or_table(tmp_path: Path) -> None:
    """restyle_figure writes <stem>_v2 beside the recipe; the recipe and table stay."""
    table = tmp_path / "input.csv"
    _cohort().to_csv(table, index=False)
    fig = make_figure(table, "box", y="age", x="group", output_dir=tmp_path)
    spec = Path(str(fig["spec_path"]))
    before = (spec.read_bytes(), table.read_bytes())
    again = restyle_figure(spec, palette="Greys")
    assert str(again["spec_path"]) != str(spec)
    assert (spec.read_bytes(), table.read_bytes()) == before


def test_writable_output_refuses_an_input_and_a_link_to_it(tmp_path: Path) -> None:
    """The guard compares final paths, through symlinks and hard links."""
    table = tmp_path / "data.csv"
    table.write_text("a\n1\n")
    link = tmp_path / "link.csv"
    link.symlink_to(table)
    hard = tmp_path / "hard.csv"
    os.link(table, hard)
    with protect_inputs(table):
        for path in (table, link, hard, tmp_path / "sub" / ".." / "data.csv"):
            with pytest.raises(ValueError, match="input of this call"):
                writable_output(path)
        assert writable_output(tmp_path / "other.csv") == tmp_path / "other.csv"
    assert writable_output(table) == table  # outside a call nothing is protected
