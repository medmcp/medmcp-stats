"""Cox model with time-varying covariates: start/stop tables and exposure periods."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from lifelines import CoxTimeVaryingFitter
from lifelines.datasets import load_stanford_heart_transplants

from medmcp_stats.tools.time_varying import cox_time_varying

# R 4.4.2, survival 3.8.3: coxph(Surv(start, stop, event) ~ age + year + surgery +
# transplant, data = <lifelines' Stanford table>, ties = "efron").
R_STANFORD = {
    "age": (0.027167, 1.027539, 1.000288, 1.055533),
    "year": (-0.146346, 0.863858, 0.752420, 0.991802),
    "surgery": (-0.637210, 0.528766, 0.257442, 1.086042),
    "transplant": (-0.010251, 0.989802, 0.535155, 1.830698),
}


def _stanford(tmp_path: Path) -> Path:
    path = tmp_path / "stanford.csv"
    load_stanford_heart_transplants().to_csv(path, index=False)
    return path


def test_start_stop_table_matches_lifelines_and_r(tmp_path: Path) -> None:
    """Hazard ratios on a start/stop table equal lifelines and R's coxph."""
    path = _stanford(tmp_path)
    res = cox_time_varying(
        path,
        output_dir=tmp_path / "out",
        subject="id",
        event="event",
        start="start",
        stop="stop",
        covariates=["age", "year", "surgery", "transplant"],
    )
    assert (res["subjects"], res["intervals"], res["events"]) == (103, 172, 75)
    ref = (
        CoxTimeVaryingFitter()
        .fit(pd.read_csv(path), event_col="event", start_col="start", stop_col="stop", id_col="id")
        .summary
    )
    terms = {str(t["covariate"]): t for t in res["terms"]}
    for name, (coef, hr, low, high) in R_STANFORD.items():
        row = terms[name]
        assert row["coef"] == pytest.approx(ref.loc[name, "coef"], abs=1e-4)
        assert row["coef"] == pytest.approx(coef, abs=1e-4)
        assert row["hazard_ratio"] == pytest.approx(hr, abs=1e-4)
        assert row["ci_low"] == pytest.approx(low, abs=1e-4)
        assert row["ci_high"] == pytest.approx(high, abs=1e-4)
    assert any("No proportional-hazards test" in n for n in res["notes"])
    written = pd.read_csv(res["cox_path"])
    assert {"covariate", "hazard_ratio", "ci_low", "ci_high", "p_value"} <= set(written.columns)


def _periods(tmp_path: Path) -> tuple[Path, Path]:
    subjects = pd.DataFrame(
        {
            "pid": ["a", "b", "c", "d", "e", "f"],
            "years": [10.0, 8.0, 6.0, 5.0, 9.0, 7.0],
            "progressed": ["yes", "no", "yes", "no", "yes", "no"],
            "age": [30.0, 41.0, 52.0, 38.0, 45.0, 29.0],
        }
    )
    periods = pd.DataFrame(
        {
            "pid": ["a", "a", "b", "c", "d", "zz"],
            "het_from": [2.0, 3.0, 0.0, 7.0, 1.0, 1.0],
            # a: 2-5 and 3-open overlap -> exposed from 2 on; b: 0-4; c starts
            # after follow-up; d: 1-open; zz is not a subject.
            "het_to": [5.0, None, 4.0, None, None, 2.0],
        }
    )
    s, p = tmp_path / "subjects.csv", tmp_path / "het.csv"
    subjects.to_csv(s, index=False)
    periods.to_csv(p, index=False)
    return s, p


def test_periods_build_the_intervals(tmp_path: Path) -> None:
    """Overlaps merge, open periods run to the end, late periods change nothing."""
    s, p = _periods(tmp_path)
    res = cox_time_varying(
        s,
        output_dir=tmp_path / "out",
        subject="pid",
        event="progressed",
        event_values=["yes"],
        duration="years",
        periods_path=p,
        period_start="het_from",
        period_stop="het_to",
        exposure="HET",
        covariates=["age"],
    )
    table = pd.read_csv(res["intervals_path"])
    got = {
        pid: list(rows[["start", "stop", "HET", "event"]].itertuples(index=False, name=None))
        for pid, rows in table.groupby("pid")
    }
    assert got["a"] == [(0, 2, 0, 0), (2, 10, 1, 1)]
    assert got["b"] == [(0, 4, 1, 0), (4, 8, 0, 0)]
    assert got["c"] == [(0, 6, 0, 1)]
    assert got["d"] == [(0, 1, 0, 0), (1, 5, 1, 0)]
    assert got["e"] == [(0, 9, 0, 1)]
    assert res["subjects"] == 6 and res["events"] == 3
    notes = " ".join(res["notes"])
    assert "1 exposure periods belong to 1 subjects not in" in notes
    assert "1 overlapping or touching exposure periods merged" in notes
    assert "1 exposure periods start at or after the end of follow-up" in notes
    assert {str(t["covariate"]) for t in res["terms"]} == {"age", "HET"}


def test_exposure_that_never_changes_is_named(tmp_path: Path) -> None:
    """Periods covering the whole follow-up give no split; the notes say it equals a fixed covariate."""
    s, _ = _periods(tmp_path)
    p = tmp_path / "whole.csv"
    pd.DataFrame({"pid": ["a", "c", "e"], "het_from": [0.0, -2.0, 0.0]}).to_csv(p, index=False)
    res = cox_time_varying(
        s,
        output_dir=tmp_path / "out",
        subject="pid",
        event="progressed",
        event_values=["yes"],
        duration="years",
        periods_path=p,
        period_start="het_from",
        exposure="HET",
        covariates=["age"],
    )
    assert res["intervals"] == res["subjects"] == 6
    assert any("equals a Cox model with HET as a fixed covariate" in n for n in res["notes"])


def test_one_row_per_subject_with_periods(tmp_path: Path) -> None:
    """A subject twice in the per-subject table is refused."""
    s, p = _periods(tmp_path)
    frame = pd.read_csv(s)
    pd.concat([frame, frame.iloc[[0]]]).to_csv(s, index=False)
    with pytest.raises(ValueError, match="one row per subject"):
        cox_time_varying(
            s,
            output_dir=tmp_path / "out",
            subject="pid",
            event="progressed",
            event_values=["yes"],
            duration="years",
            periods_path=p,
            period_start="het_from",
            covariates=["age"],
        )


def test_dates_are_refused_with_the_way_to_times(tmp_path: Path) -> None:
    """Period starts given as dates point to transform_table."""
    s, p = _periods(tmp_path)
    periods = pd.read_csv(p)
    periods["het_from"] = "2020-01-01"
    periods.to_csv(p, index=False)
    with pytest.raises(ValueError, match="days_between"):
        cox_time_varying(
            s,
            output_dir=tmp_path / "out",
            subject="pid",
            event="progressed",
            event_values=["yes"],
            duration="years",
            periods_path=p,
            period_start="het_from",
        )


def test_one_layout_at_a_time(tmp_path: Path) -> None:
    """start/stop and duration/periods cannot be mixed."""
    with pytest.raises(ValueError, match="either start and stop"):
        cox_time_varying(
            _stanford(tmp_path),
            output_dir=tmp_path / "out",
            subject="id",
            event="event",
            start="start",
            stop="stop",
            duration="stop",
            covariates=["age"],
        )


def test_intervals_must_have_length(tmp_path: Path) -> None:
    """An interval with stop <= start is refused, not fitted."""
    path = _stanford(tmp_path)
    frame = pd.read_csv(path)
    frame.loc[0, "stop"] = frame.loc[0, "start"]
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="stop <= start"):
        cox_time_varying(
            path,
            output_dir=tmp_path / "out",
            subject="id",
            event="event",
            start="start",
            stop="stop",
            covariates=["age"],
        )
