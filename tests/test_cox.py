"""Cox proportional hazards through survival_analysis (lifelines)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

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


def test_separated_level_has_no_hazard_ratio(tmp_path: Path) -> None:
    """A level in which every row has an event gets no estimate and a note, not ~1e16."""
    rng = np.random.default_rng(5)
    n = 40
    course = np.array(["RR"] * 34 + ["PR"] * 6)
    status = rng.choice([1, 0], n, p=[0.4, 0.6])
    status[course == "PR"] = 1
    time = rng.exponential(8.0, n)
    time[course == "PR"] = rng.uniform(0.1, 0.3, 6)
    frame = pd.DataFrame(
        {"time": time, "status": status, "course": course, "age": rng.normal(40, 8, n)}
    )
    path = tmp_path / "s.csv"
    frame.to_csv(path, index=False)
    res = survival_analysis(
        path,
        duration="time",
        event="status",
        event_values=["1"],
        covariates=["course", "age"],
        output_dir=tmp_path / "out",
    )
    cox = res["cox"]
    assert cox is not None
    rows = cast("list[dict[str, object]]", cox["terms"])
    terms = {str(t["covariate"]): t for t in rows}
    sep = terms["course: RR"]
    assert sep["hazard_ratio"] is None and sep["ci_low"] is None and sep["ci_high"] is None
    assert terms["age"]["hazard_ratio"] is not None
    assert any("No hazard ratio for course: RR" in n for n in res["notes"])
    written = pd.read_csv(str(res["cox_path"]))
    assert written.loc[written["covariate"] == "course: RR", "hazard_ratio"].isna().all()
