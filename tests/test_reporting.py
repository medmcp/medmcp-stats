"""Multiple-testing correction and forest plots, checked against statsmodels / lifelines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lifelines import CoxPHFitter
from statsmodels.stats.multitest import multipletests

from medmcp_stats.tools.reporting import adjust_pvalues, forest_plot

P = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]


def _regression_csv(tmp_path: Path) -> Path:
    """Coefficients in the layout the cohort stack's regression writes."""
    frame = pd.DataFrame(
        {
            "term": ["Intercept", "age", "sex[T.M]", "lesion_volume"],
            "coef": [1.2, 0.03, -0.4, 0.25],
            "std_err": [0.3, 0.01, 0.2, 0.05],
            "p_value": [0.0001, 0.003, 0.046, "<0.001"],
            "ci_low": [0.6, 0.01, -0.8, 0.15],
            "ci_high": [1.8, 0.05, -0.01, 0.35],
        }
    )
    path = tmp_path / "regression_EDSS.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("method", ["fdr_bh", "bonferroni", "holm", "fdr_by"])
def test_adjusted_p_equal_statsmodels(tmp_path: Path, method: str) -> None:
    """Every adjusted p-value and decision equals multipletests on the same list."""
    res = adjust_pvalues(p_values=P, method=method, output_dir=tmp_path)  # type: ignore[arg-type]
    reject, p_adj, _, _ = multipletests(P, alpha=0.05, method=method)
    got = [float(t["p_adjusted"]) for t in res["tests"]]  # type: ignore[arg-type]
    assert got == pytest.approx(list(p_adj), abs=1e-6)
    assert res["n_significant_adjusted"] == int(reject.sum())
    assert res["n_significant_raw"] == 5
    written = pd.read_csv(res["results_path"])
    assert written["p_adjusted"].to_numpy() == pytest.approx(p_adj)


def test_table_family_excludes_rows_by_where(tmp_path: Path) -> None:
    """A table column works; where removes rows from the family; bounds are refused."""
    path = tmp_path / "p.csv"
    pd.DataFrame({"outcome": list("ABCDEFGHIJ"), "p": P}).to_csv(path, index=False)
    res = adjust_pvalues(
        table_path=path,
        p_column="p",
        label_column="outcome",
        where=["outcome != A"],
        output_dir=tmp_path,
    )
    assert res["n_tests"] == 9
    assert multipletests(P[1:], method="fdr_bh")[1][0] == pytest.approx(
        res["tests"][0]["p_adjusted"], abs=1e-6
    )
    with pytest.raises(ValueError, match=r"<0\.001"):
        adjust_pvalues(
            table_path=_regression_csv(tmp_path), p_column="p_value", output_dir=tmp_path
        )


def test_forest_plot_from_regression_csv(tmp_path: Path) -> None:
    """Coefficients are drawn as given, with a null line at 0 and no intercept."""
    res = forest_plot(_regression_csv(tmp_path), output_dir=tmp_path / "out")
    assert res["scale"] == "difference"
    assert res["columns"]["estimate"] == "coef"
    assert [r["label"] for r in res["rows"]] == ["age", "sex[T.M]", "lesion_volume"]
    assert res["rows"][2]["ci_high"] == pytest.approx(0.35)
    assert Path(res["figure_path"]).is_file() and Path(res["files"]["svg"]).is_file()
    assert any("intercept" in n.lower() for n in res["notes"])


def test_forest_plot_from_cox_summary_uses_ratio_scale(tmp_path: Path) -> None:
    """A lifelines Cox summary is found by its column names and drawn on a log axis."""
    rng = np.random.default_rng(3)
    n = 120
    df = pd.DataFrame({"age": rng.normal(60, 8, n), "treated": rng.integers(0, 2, n)})
    df["T"] = rng.exponential(10 * np.exp(-0.03 * (df["age"] - 60) + 0.5 * df["treated"]))
    df["E"] = rng.integers(0, 2, n)
    cph = CoxPHFitter().fit(df, "T", "E")
    path = tmp_path / "cox.csv"
    cph.summary.reset_index().to_csv(path, index=False)
    res = forest_plot(path, p_column="p", output_dir=tmp_path / "out")
    assert res["scale"] == "ratio"
    assert res["columns"]["estimate"] == "exp(coef)"
    got = {r["label"]: r["estimate"] for r in res["rows"]}
    for cov in ("age", "treated"):
        assert got[cov] == pytest.approx(float(cph.hazard_ratios_[cov]), abs=1e-4)


def test_forest_plot_flags_mismatched_columns(tmp_path: Path) -> None:
    """An estimate outside its interval (log coef vs exponentiated CI) is flagged."""
    path = tmp_path / "mixed.csv"
    pd.DataFrame({"term": ["x"], "coef": [-0.2], "ci_low": [0.7], "ci_high": [0.95]}).to_csv(
        path, index=False
    )
    res = forest_plot(path, output_dir=tmp_path / "out")
    assert any(n.startswith("WARNING") for n in res["notes"])
    with pytest.raises(ValueError, match="positive"):
        forest_plot(path, scale="ratio", output_dir=tmp_path / "out")
