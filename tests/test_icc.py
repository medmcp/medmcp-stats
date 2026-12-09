"""Intraclass correlation, checked against pingouin.intraclass_corr and its docs example."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
import pytest

from medmcp_stats.engine.agreement import koo_li, recommend_icc
from medmcp_stats.tools.icc import intraclass_correlation

# pingouin's documented example (intraclass_corr docstring, read_dataset("icc")):
# 8 wines, 4 judges.
DOCS = {
    "ICC(1,1)": (0.728, 0.43, 0.93),
    "ICC(A,1)": (0.728, 0.43, 0.93),
    "ICC(C,1)": (0.729, 0.43, 0.93),
    "ICC(1,k)": (0.914, 0.75, 0.98),
    "ICC(A,k)": (0.914, 0.75, 0.98),
    "ICC(C,k)": (0.915, 0.75, 0.98),
}


def _wine(tmp_path: Path) -> Path:
    path = tmp_path / "icc.csv"
    pg.read_dataset("icc").to_csv(path, index=False)
    return path


def test_long_layout_matches_pingouin_docs(tmp_path: Path) -> None:
    """All six forms and CIs equal the values in pingouin's documentation."""
    res = intraclass_correlation(
        _wine(tmp_path),
        value="Scores",
        rater_column="Judge",
        subject="Wine",
        output_dir=tmp_path / "out",
    )
    assert res["n_subjects"] == 8 and len(res["raters"]) == 4
    by_form = {f["form"]: f for f in res["forms"]}
    for form, (icc, low, high) in DOCS.items():
        assert by_form[form]["icc"] == pytest.approx(icc, abs=5e-4)
        assert (by_form[form]["ci_low"], by_form[form]["ci_high"]) == (low, high)
    rec = res["recommended"]
    assert (rec["form"], rec["shrout_fleiss"]) == ("ICC(A,1)", "ICC(2,1)")
    assert rec["icc"] == pytest.approx(0.728, abs=5e-4)
    assert res["interpretation"]["band"] == "moderate"
    assert res["interpretation"]["ci_band"] == "poor to excellent"
    assert "Koo" in str(res["interpretation"]["source"])
    assert any("at least 30" in n for n in res["notes"])
    assert Path(res["statistics_path"]).is_file()


def test_wide_layout_equals_long_and_rater_bias_from_rm_anova(tmp_path: Path) -> None:
    """Wide input gives the same ICCs; the bias test equals pingouin.rm_anova."""
    data = pg.read_dataset("icc")
    wide = data.pivot(index="Wine", columns="Judge", values="Scores").reset_index()
    path = tmp_path / "wide.csv"
    wide.to_csv(path, index=False)
    res = intraclass_correlation(path, raters=["A", "B", "C", "D"], output_dir=tmp_path / "out")
    ref = pg.intraclass_corr(data=data, targets="Wine", raters="Judge", ratings="Scores")
    for form, icc in zip(ref["Type"], ref["ICC"], strict=True):
        got = next(f for f in res["forms"] if f["form"] == form)
        assert got["icc"] == pytest.approx(float(icc), abs=1e-6)
    aov = pg.rm_anova(data=data, dv="Scores", within="Judge", subject="Wine")
    assert res["rater_bias"]["F"] == pytest.approx(float(aov["F"].iloc[0]), abs=1e-3)
    assert res["rater_bias"]["df1"] == 3 and res["rater_bias"]["df2"] == 21


def test_designs_choose_forms() -> None:
    """Koo & Li: random raters -> A, fixed -> C, sessions -> A, different raters -> 1."""
    assert recommend_icc("random_raters", None, False).form == "ICC(A,1)"
    assert recommend_icc("fixed_raters", None, False).form == "ICC(C,1)"
    assert recommend_icc("fixed_raters", None, False).shrout_fleiss == "ICC(3,1)"
    assert recommend_icc("fixed_raters", "absolute", False).form == "ICC(A,1)"
    assert recommend_icc("repeated_sessions", None, True).form == "ICC(A,k)"
    assert recommend_icc("different_raters", None, False).form == "ICC(1,1)"
    with pytest.raises(ValueError, match="one-way"):
        recommend_icc("different_raters", "consistency", False)


def test_koo_li_bands() -> None:
    """The band boundaries of Koo & Li (2016)."""
    assert [koo_li(v) for v in (0.2, 0.5, 0.74, 0.75, 0.9, 0.91)] == [
        "poor",
        "moderate",
        "moderate",
        "good",
        "good",
        "excellent",
    ]


def test_missing_ratings_dropped_and_bias_noted(tmp_path: Path) -> None:
    """Subjects with a gap are left out; a rater offset is flagged as systematic bias."""
    rng = np.random.default_rng(0)
    truth = rng.normal(50, 10, 40)
    frame = pd.DataFrame(
        {
            "r1": truth + rng.normal(0, 2, 40),
            "r2": truth + rng.normal(0, 2, 40) + 5,  # offset
            "r3": truth + rng.normal(0, 2, 40),
        }
    )
    frame.loc[3, "r2"] = np.nan
    path = tmp_path / "vol.csv"
    frame.to_csv(path, index=False)
    res = intraclass_correlation(path, raters=["r1", "r2", "r3"], output_dir=tmp_path / "out")
    assert res["n_subjects"] == 39 and res["n_dropped"] == 1
    assert any("differ systematically" in n for n in res["notes"])
    by_form = {f["form"]: f["icc"] for f in res["forms"]}
    assert by_form["ICC(C,1)"] > by_form["ICC(A,1)"]  # type: ignore[operator]
    assert res["report_sentence"].startswith("Reliability of r1, r2, r3 on 39 subjects was ")
    assert "differed systematically" in res["report_sentence"]
    # Next to the table is allowed, as for every other stats tool.
    beside = intraclass_correlation(path, raters=["r1", "r2"], output_dir=tmp_path)
    assert Path(beside["statistics_path"]).parent == tmp_path
