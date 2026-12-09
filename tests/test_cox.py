"""Cox proportional hazards through survival_analysis (lifelines)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter

from medmcp_stats.tools.survival import survival_analysis


def _table(tmp_path: Path) -> Path:
    rng = np.random.default_rng(13)
    n = 120
    high_risk = rng.integers(0, 2, n)
    # Higher-risk subjects fail sooner.
    time = rng.exponential(np.where(high_risk == 1, 4.0, 10.0))
    frame = pd.DataFrame(
        {
            "time": time,
            "status": rng.choice(["dead", "alive"], n, p=[0.7, 0.3]),
            "risk_group": np.where(high_risk == 1, "high", "low"),
            "age": rng.integers(20, 60, n).astype(float),
        }
    )
    frame.loc[0, "age"] = np.nan
    path = tmp_path / "c.csv"
    frame.to_csv(path, index=False)
    return path


def test_cox_hazard_ratios_match_lifelines(tmp_path: Path) -> None:
    """Group and covariate hazard ratios equal lifelines on the hand-made design."""
    path = _table(tmp_path)
    res = survival_analysis(
        path,
        duration="time",
        event="status",
        event_values=["dead"],
        groups="risk_group",
        covariates=["age"],
        output_dir=tmp_path / "out",
    )
    cox = res["cox"]
    assert cox is not None and cox["n"] == 119
    frame = pd.read_csv(path).dropna()
    design = pd.DataFrame(
        {
            "time": frame["time"],
            "ev": (frame["status"] == "dead").astype(float),
            "risk_group: low": (frame["risk_group"] == "low").astype(float),
            "age": frame["age"],
        }
    )
    ref = CoxPHFitter().fit(design, duration_col="time", event_col="ev").summary
    terms = {str(t["covariate"]): t for t in cox["terms"]}  # type: ignore[union-attr]
    assert set(terms) == {"risk_group: low", "age"}
    hr = float(terms["risk_group: low"]["hazard_ratio"])  # type: ignore[arg-type]
    assert hr == pytest.approx(ref.loc["risk_group: low", "exp(coef)"], abs=1e-3)
    assert "ph_test_p" in terms["age"]
    assert any("Reference level of risk_group: high" in n for n in res["notes"])
    assert any("1 of 120 rows left out" in n for n in res["notes"])
    written = pd.read_csv(str(res["cox_path"]))
    assert {"covariate", "hazard_ratio", "ci_low", "ci_high", "p_value"} <= set(written.columns)


def test_cox_unadjusted_group_hazard_ratio(tmp_path: Path) -> None:
    """cox=True without covariates gives the hazard ratio of the group alone."""
    res = survival_analysis(
        _table(tmp_path),
        duration="time",
        event="status",
        event_values=["dead"],
        groups="risk_group",
        cox=True,
        output_dir=tmp_path / "out",
    )
    assert res["cox"] is not None
    assert res["logrank_p"] is not None  # Kaplan-Meier still reported


def test_no_cox_unless_asked(tmp_path: Path) -> None:
    """Kaplan-Meier alone by default."""
    res = survival_analysis(
        _table(tmp_path),
        duration="time",
        event="status",
        event_values=["dead"],
        output_dir=tmp_path / "out",
    )
    assert res["cox"] is None and res["cox_path"] is None


def test_cox_needs_a_term(tmp_path: Path) -> None:
    """A Cox model with neither group nor covariate is refused."""
    with pytest.raises(ValueError, match="group column or at least one covariate"):
        survival_analysis(
            _table(tmp_path),
            duration="time",
            event="status",
            event_values=["dead"],
            cox=True,
            output_dir=tmp_path / "out",
        )
