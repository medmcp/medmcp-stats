"""Reference levels, variance inflation factors and the analysis table of a model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

from medmcp_stats.tools.regression import regress
from medmcp_stats.tools.survival import survival_analysis


def test_regress_reference_level_and_vif(ms_table: Path, out: Path) -> None:
    """The named reference level is used; VIFs equal statsmodels on the design."""
    res = regress(
        ms_table,
        outcome="EDSS",
        predictors=["subtype", "age", "lesion_volume_ml"],
        reference={"subtype": "RRMS"},
        vif=True,
        analysis_table=True,
        output_dir=out,
    )
    terms = [str(c["term"]) for c in res["coefficients"]]
    assert "subtype[T.PPMS]" in terms and "subtype[T.SPMS]" in terms
    assert "Reference level of subtype: RRMS." in res["notes"]
    frame = pd.read_csv(ms_table)
    frame["subtype"] = pd.Categorical(frame["subtype"], ["RRMS", "PPMS", "SPMS"])
    model = smf.ols("EDSS ~ subtype + age + lesion_volume_ml", data=frame).fit()
    coef = next(c for c in res["coefficients"] if c["term"] == "subtype[T.SPMS]")
    assert coef["coef"] == pytest.approx(model.params["subtype[T.SPMS]"], abs=1e-6)
    exog = model.model.exog
    expected = [variance_inflation_factor(exog, i) for i in range(1, exog.shape[1])]
    assert res["vif"] is not None
    assert [v["vif"] for v in res["vif"]] == pytest.approx(expected, abs=1e-3)
    assert any("not a generalized VIF" in n for n in res["notes"])
    table = pd.read_csv(str(res["analysis_table_path"]))
    assert len(table) == res["n"] and "patient_id" in table.columns


def test_regress_unknown_reference_level_is_refused(ms_table: Path, out: Path) -> None:
    """A reference level that is not in the data names the levels present."""
    with pytest.raises(ValueError, match="present"):
        regress(
            ms_table,
            outcome="EDSS",
            predictors=["subtype"],
            reference={"subtype": "CIS"},
            output_dir=out,
        )


def test_cox_reference_level_vif_and_analysis_table(ms_table: Path, out: Path) -> None:
    """Cox: the reference level is used, VIFs are given, the rows used are written."""
    frame = pd.read_csv(ms_table)
    rng = np.random.default_rng(3)
    frame["months"] = rng.exponential(30, len(frame)).round(1)
    path = ms_table.with_name("ms_surv.csv")
    frame.to_csv(path, index=False)
    res = survival_analysis(
        path,
        duration="months",
        event="relapse",
        event_values=["yes"],
        groups="subtype",
        covariates=["age", "lesion_volume_ml"],
        reference={"subtype": "RRMS"},
        vif=True,
        analysis_table=True,
        output_dir=out,
    )
    assert res["cox"] is not None
    names = {str(t["covariate"]) for t in res["cox"]["terms"]}  # type: ignore[index, union-attr]
    assert {"subtype: PPMS", "subtype: SPMS", "age", "lesion_volume_ml"} == names
    assert "Reference level of subtype: RRMS." in res["notes"]
    assert res["vif"] is not None and len(res["vif"]) == 4
    table = pd.read_csv(str(res["analysis_table_path"]))
    assert len(table) == res["cox"]["n"]
    assert {"patient_id", "analysis_time", "analysis_event"} <= set(table.columns)
    assert int(table["analysis_event"].sum()) == res["cox"]["events"]


def test_vif_needs_a_cox_model(ms_table: Path, out: Path) -> None:
    """A VIF without covariates or cox=True is refused rather than ignored."""
    with pytest.raises(ValueError, match="vif needs a Cox model"):
        survival_analysis(
            ms_table,
            duration="age",
            event="relapse",
            event_values=["yes"],
            vif=True,
            output_dir=out,
        )
