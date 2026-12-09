"""Tests for the regress tool (OLS, ordinal, logistic, mixedlm) on a table."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from medmcp_stats.tools.regression import regress


def _table(tmp_path: Path, *, longitudinal: bool = False) -> Path:
    rng = np.random.default_rng(5)
    n = 90
    vol = rng.gamma(2.0, 3.0, n)
    age = rng.integers(20, 60, n)
    sex = rng.choice(["F", "M"], n)
    # EDSS driven by volume + age so coefficients are recoverable.
    edss = np.clip(np.round(0.15 * vol + 0.03 * age + rng.normal(0, 1, n)), 0, 9)
    frame = pd.DataFrame(
        {
            "subject_id": range(1, n + 1),
            "Age": age,
            "Sex": sex,
            "EDSS": edss.astype(float),
            "lesion volume (mL)": vol,
        }
    )
    if longitudinal:
        frame["subject_id"] = rng.integers(1, 31, n)  # 30 patients, repeated rows
    frame.loc[0, "Sex"] = None  # one row with a missing predictor
    path = tmp_path / "c.csv"
    frame.to_csv(path, index=False)
    return path


def test_ols_matches_statsmodels_and_encodes_categorical(tmp_path: Path) -> None:
    """Coefficients equal statsmodels on the same rows; Sex is coded against F."""
    path = _table(tmp_path)
    result = regress(
        path,
        outcome="EDSS",
        predictors=["lesion volume (mL)", "Age", "Sex"],
        output_dir=tmp_path / "out",
    )
    assert result["model"].startswith("linear regression")
    assert result["n"] == 89
    frame = pd.read_csv(path).dropna().rename(columns={"lesion volume (mL)": "vol"})
    ref = smf.ols("EDSS ~ vol + Age + C(Sex)", data=frame).fit()
    by_term = {str(r["term"]): r for r in result["coefficients"]}
    assert set(by_term) == {"Intercept", "lesion volume (mL)", "Age", "Sex[T.M]"}
    vol = by_term["lesion volume (mL)"]
    assert float(cast("float", vol["coef"])) == pytest.approx(ref.params["vol"], abs=1e-6)
    assert float(cast("float", vol["p_value"])) == pytest.approx(ref.pvalues["vol"])
    assert result["fit"]["rsquared"] == pytest.approx(ref.rsquared, abs=1e-4)
    assert any("Reference level of Sex: F" in n for n in result["notes"])
    assert any("1 of 90 rows left out" in n for n in result["notes"])
    written = pd.read_csv(result["coefficients_path"])
    assert list(written.columns) == ["term", "coef", "std_err", "p_value", "ci_low", "ci_high"]


def test_ordinal_model_for_edss(tmp_path: Path) -> None:
    """Ordinal regression fits EDSS and reports predictor coefficients (no cut-points)."""
    result = regress(
        _table(tmp_path),
        outcome="EDSS",
        predictors=["lesion volume (mL)", "Age"],
        model="ordinal",
        output_dir=tmp_path / "out",
    )
    assert result["model"].startswith("ordinal")
    terms = {str(row["term"]) for row in result["coefficients"]}
    assert terms == {"lesion volume (mL)", "Age"}


def test_logistic_codes_the_positive_value(tmp_path: Path) -> None:
    """A two-valued text outcome is coded as asked, and the coding is reported."""
    result = regress(
        _table(tmp_path),
        outcome="Sex",
        predictors=["lesion volume (mL)", "Age"],
        model="logistic",
        positive="F",
        output_dir=tmp_path / "out",
    )
    assert result["n"] == 89
    assert any("Sex = F is coded 1" in n for n in result["notes"])


def test_logistic_rejects_more_than_two_values(tmp_path: Path) -> None:
    """A many-valued outcome is refused for logistic regression."""
    with pytest.raises(ValueError, match="two values"):
        regress(
            _table(tmp_path),
            outcome="EDSS",
            predictors=["Age"],
            model="logistic",
            output_dir=tmp_path / "out",
        )


def test_mixedlm_needs_and_uses_the_subject(tmp_path: Path) -> None:
    """Mixed-effects model fits with a subject grouping for repeated measures."""
    path = _table(tmp_path, longitudinal=True)
    with pytest.raises(ValueError, match="subject"):
        regress(
            path, outcome="EDSS", predictors=["Age"], model="mixedlm", output_dir=tmp_path / "out"
        )
    result = regress(
        path,
        outcome="EDSS",
        predictors=["lesion volume (mL)", "Age"],
        model="mixedlm",
        subject="subject_id",
        output_dir=tmp_path / "out",
    )
    terms = {str(row["term"]) for row in result["coefficients"]}
    assert "lesion volume (mL)" in terms
    assert not any(t.endswith("Var") for t in terms)
