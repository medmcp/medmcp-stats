"""Kaplan-Meier from a table: text events, a censoring-time column, the curve."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from lifelines import KaplanMeierFitter

from medmcp_stats.tools.survival import survival_analysis


def _table(tmp_path: Path) -> Path:
    rows = [
        ("A", 100, "Deceased", None),
        ("A", 200, "Deceased", None),
        ("A", None, "Alive", 400),
        ("A", 300, "Deceased", None),
        ("B", 50, "Deceased", None),
        ("B", 80, "Deceased", None),
        ("B", None, "Lost to Follow-up", 60),
        ("B", 120, "Deceased", None),
        ("B", "Not Available", "Not Available", "Not Available"),
    ]
    path = tmp_path / "surv.csv"
    pd.DataFrame(rows, columns=pd.Index(["grp", "days", "status", "censor"])).to_csv(
        path, index=False
    )
    return path


def test_text_event_and_censor_column_match_lifelines(tmp_path: Path) -> None:
    """Medians equal lifelines fitted on the hand-made 0/1 data; rows are accounted for."""
    res = survival_analysis(
        _table(tmp_path),
        duration="days",
        event="status",
        event_values=["Deceased"],
        censor_duration="censor",
        groups="grp",
        output_dir=tmp_path / "out",
    )
    assert res["n"] == 8 and res["events"] == 6
    ref = KaplanMeierFitter().fit([100, 200, 400, 300], [1, 1, 0, 1])
    a = next(r for r in res["summary"] if r["group"] == "A")
    assert a["median"] == pytest.approx(float(ref.median_survival_time_))
    assert res["logrank_p"] is not None
    assert Path(res["figure_path"]).is_file()
    assert Path(res["files"]["pdf"]).is_file()
    joined = " ".join(res["notes"])
    assert "Alive" in joined and "Lost to Follow-up" in joined
    assert "1 of 9 rows left out" in joined


def test_text_event_without_event_values_asks_for_them(tmp_path: Path) -> None:
    """A text event column is never guessed."""
    with pytest.raises(ValueError, match="event_values"):
        survival_analysis(
            _table(tmp_path), duration="days", event="status", output_dir=tmp_path / "out"
        )


def test_censored_rows_without_time_name_the_censor_column(tmp_path: Path) -> None:
    """Without censor_duration the censored rows drop out; the note names the column."""
    res = survival_analysis(
        _table(tmp_path),
        duration="days",
        event="status",
        event_values=["Deceased"],
        groups="grp",
        output_dir=tmp_path / "out",
    )
    assert res["n"] == 6
    warning = next(n for n in res["notes"] if n.startswith("WARNING"))
    assert "3 censored rows" in warning
    assert "censor" in warning.split("probably in", 1)[1]


def test_no_warning_when_the_censor_column_is_used(tmp_path: Path) -> None:
    """With censor_duration given there is nothing to warn about."""
    res = survival_analysis(
        _table(tmp_path),
        duration="days",
        event="status",
        event_values=["Deceased"],
        censor_duration="censor",
        output_dir=tmp_path / "out",
    )
    assert not any(n.startswith("WARNING") for n in res["notes"])


def test_numeric_codes_with_gaps_match_event_values(tmp_path: Path) -> None:
    """Float-stored codes (2.0) still match event_values=['2'] and name groups 1, 2.

    A status or group column with a missing cell is stored as floats; seen on
    survival::pbc (trt missing for non-randomised patients).
    """
    path = tmp_path / "pbc.csv"
    path.write_text(
        "time,status,trt\n100,2,1\n200,1,1\n300,2,2\n400,2,2\n500,1,\n150,,1\n250,2,2\n"
    )
    res = survival_analysis(
        path,
        duration="time",
        event="status",
        event_values=["2"],
        groups="trt",
        output_dir=tmp_path / "out",
    )
    assert res["events"] == 4
    assert [s["group"] for s in res["summary"]] == ["1", "2"]
