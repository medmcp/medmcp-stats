"""Agreement statistics, checked against scikit-learn, statsmodels, scipy and pingouin."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import pytest
from scipy.stats import bootstrap, ttest_1samp
from sklearn.metrics import cohen_kappa_score
from statsmodels.graphics.agreement import mean_diff_plot
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
from statsmodels.stats.inter_rater import cohens_kappa as _ck
from statsmodels.stats.proportion import proportion_confint

from medmcp_stats.tools.agreement import agreement

cohens_kappa: Any = _ck  # results typed loosely in the stubs


def _grades(n: int = 150, seed: int = 3) -> pd.DataFrame:
    """Three readers grading 1-4 with mostly one-grade disagreements; some gaps."""
    rng = np.random.default_rng(seed)
    truth = rng.integers(1, 5, n)
    out: dict[str, Any] = {"case": [f"C{i:03d}" for i in range(n)]}
    for r in ("reader_a", "reader_b", "reader_c"):
        noise = rng.choice([-1, 0, 0, 0, 1], n)
        out[r] = np.clip(truth + noise, 1, 4).astype(float)
    frame = pd.DataFrame(out)
    frame.loc[[5, 17], "reader_b"] = np.nan
    return frame


def _write(frame: pd.DataFrame, tmp_path: Path, name: str = "ratings.csv") -> Path:
    path = tmp_path / name
    frame.to_csv(path, index=False)
    return path


def test_ordinal_two_raters_match_sklearn_and_statsmodels(tmp_path: Path) -> None:
    """All three kappas equal scikit-learn; CI and p equal statsmodels on the crosstab."""
    frame = _grades()
    res = agreement(
        _write(frame, tmp_path),
        "ordinal",
        raters=["reader_a", "reader_b"],
        output_dir=tmp_path / "out",
    )
    used = frame.dropna(subset=["reader_a", "reader_b"])
    a, b = used["reader_a"].astype(int), used["reader_b"].astype(int)
    assert res["n_subjects"] == len(used) and res["n_dropped"] == 2
    table = pd.crosstab(a, b).to_numpy()
    by_w = {s["weighting"]: s for s in res["statistics"]}
    assert res["primary"]["weighting"] == "quadratic"
    for w in ("unweighted", "linear", "quadratic"):
        sk = cohen_kappa_score(a, b, weights=None if w == "unweighted" else w)
        sm = cohens_kappa(table, wt=None if w == "unweighted" else w)
        assert by_w[w]["estimate"] == pytest.approx(sk, abs=1e-4)
        assert by_w[w]["ci_low"] == pytest.approx(sm.kappa_low, abs=1e-4)
        assert by_w[w]["ci_high"] == pytest.approx(sm.kappa_upp, abs=1e-4)
        assert by_w[w]["p_value"] == pytest.approx(sm.pvalue_two_sided, abs=1e-6)
    agreed = int((a == b).sum())
    pa = res["percent_agreement"]
    assert pa is not None and (pa["agreed"], pa["of"]) == (agreed, len(used))
    low, high = proportion_confint(agreed, len(used), method="wilson")
    assert pa["ci_low"] == pytest.approx(100 * low, abs=0.1)
    assert pa["ci_high"] == pytest.approx(100 * high, abs=0.1)
    assert res["crosstab"] is not None and len(res["crosstab"]) == 4
    assert res["interpretation"] is not None
    assert "Landis" in str(res["interpretation"]["source"])
    assert Path(res["statistics_path"]).is_file()


def test_nominal_text_labels_and_long_layout(tmp_path: Path) -> None:
    """Long and wide layouts give the same unweighted kappa as scikit-learn."""
    rng = np.random.default_rng(1)
    kinds = np.array(["cyst", "metastasis", "haemangioma"])
    r1 = rng.choice(kinds, 80)
    r2 = np.where(rng.uniform(size=80) < 0.75, r1, rng.choice(kinds, 80))
    wide = pd.DataFrame({"id": range(80), "r1": r1, "r2": r2})
    long = wide.melt(id_vars=["id"], var_name="reader", value_name="label")
    res_w = agreement(
        _write(wide, tmp_path, "w.csv"), "nominal", raters=["r1", "r2"], output_dir=tmp_path / "o"
    )
    res_l = agreement(
        _write(long, tmp_path, "l.csv"),
        "nominal",
        value="label",
        rater_column="reader",
        subject="id",
        output_dir=tmp_path / "o",
    )
    expected = cohen_kappa_score(r1, r2)
    assert res_w["primary"]["estimate"] == pytest.approx(expected, abs=1e-4)
    assert res_l["primary"]["estimate"] == pytest.approx(expected, abs=1e-4)
    assert len(res_w["statistics"]) == 1 and res_w["primary"]["weighting"] == "unweighted"


def test_ordinal_text_needs_order_and_order_sets_weights(tmp_path: Path) -> None:
    """Text grades are never ordered alphabetically; the given order drives the weights."""
    levels = ["none", "mild", "moderate", "severe"]
    rng = np.random.default_rng(5)
    t = rng.integers(0, 4, 100)
    a = np.clip(t + rng.choice([-1, 0, 0, 1], 100), 0, 3)
    b = np.clip(t + rng.choice([-1, 0, 0, 1], 100), 0, 3)
    frame = pd.DataFrame({"a": np.array(levels)[a], "b": np.array(levels)[b]})
    path = _write(frame, tmp_path)
    with pytest.raises(ValueError, match="order"):
        agreement(path, "ordinal", raters=["a", "b"], output_dir=tmp_path / "o")
    res = agreement(
        path,
        "ordinal",
        raters=["a", "b"],
        order=levels,
        weighting="linear",
        output_dir=tmp_path / "o",
    )
    assert res["primary"]["weighting"] == "linear"
    assert res["primary"]["estimate"] == pytest.approx(
        cohen_kappa_score(a, b, weights="linear"), abs=1e-4
    )


def test_three_raters_fleiss_and_bootstrap(tmp_path: Path) -> None:
    """Fleiss' kappa equals statsmodels; its CI equals scipy's BCa bootstrap, same seed."""
    frame = _grades()
    res = agreement(
        _write(frame, tmp_path),
        "nominal",
        raters=["reader_a", "reader_b", "reader_c"],
        n_bootstrap=300,
        seed=11,
        output_dir=tmp_path / "out",
    )
    used = frame.dropna()
    codes = used[["reader_a", "reader_b", "reader_c"]].to_numpy(dtype=int) - 1
    counts, _ = aggregate_raters(codes, n_cat=4)
    assert res["primary"]["statistic"] == "Fleiss' kappa"
    assert res["primary"]["estimate"] == pytest.approx(fleiss_kappa(counts), abs=1e-4)

    def stat(i: np.ndarray) -> float:
        return float(fleiss_kappa(counts[i.astype(int)]))

    boot = bootstrap(
        (np.arange(len(counts)),),
        stat,
        n_resamples=300,
        vectorized=False,
        method="BCa",
        rng=np.random.default_rng(11),
    )
    assert res["primary"]["ci_low"] == pytest.approx(boot.confidence_interval.low, abs=1e-4)
    assert res["primary"]["ci_high"] == pytest.approx(boot.confidence_interval.high, abs=1e-4)
    assert res["crosstab"] is None
    agreed = int((codes == codes[:, :1]).all(axis=1).sum())
    assert res["percent_agreement"] is not None
    assert res["percent_agreement"]["agreed"] == agreed


def _pingouin_numbers(x: Any, y: Any) -> list[float]:
    fig, ax = plt.subplots()
    pg.plot_blandaltman(x, y, ax=ax)
    ys = [float(line.get_ydata()[0]) for line in ax.get_lines()]  # type: ignore[index]
    plt.close(fig)
    return ys


def test_bland_altman_matches_pingouin_scipy_statsmodels(tmp_path: Path) -> None:
    """Bias and limits equal pingouin; the bias CI equals scipy's one-sample t interval."""
    rng = np.random.default_rng(2)
    ref = rng.uniform(2, 40, 60)
    new = ref + 0.8 + rng.normal(0, 1.5, 60)
    frame = pd.DataFrame({"manual_ml": ref, "auto_ml": new})
    frame.loc[3, "auto_ml"] = np.nan
    res = agreement(
        _write(frame, tmp_path),
        "continuous",
        raters=["auto_ml", "manual_ml"],
        output_dir=tmp_path / "out",
    )
    used = frame.dropna()
    x, y = used["auto_ml"], used["manual_ml"]
    _, bias, upper, lower = _pingouin_numbers(x, y)
    ba = res["bland_altman"]
    assert ba is not None and res["n_subjects"] == 59 and res["n_dropped"] == 1
    assert ba["bias"] == pytest.approx(bias, abs=1e-4)
    assert ba["loa_upper"] == pytest.approx(upper, abs=1e-4)
    assert ba["loa_lower"] == pytest.approx(lower, abs=1e-4)
    ci = ttest_1samp(x - y, 0).confidence_interval()
    assert ba["bias_ci"] == pytest.approx([ci.low, ci.high], abs=1e-4)
    fig = mean_diff_plot(x.to_numpy(), y.to_numpy())
    assert float(fig.axes[0].get_lines()[0].get_ydata()[0]) == pytest.approx(bias, abs=1e-9)  # type: ignore[index]
    plt.close(fig)
    assert Path(res["figures"]["bland_altman"]).is_file()
    assert res["interpretation"] is None and res["percent_agreement"] is None


def test_continuous_rejects_three_methods_and_points_to_icc(tmp_path: Path) -> None:
    """More than two continuous raters is refused and pointed to intraclass_correlation."""
    frame = pd.DataFrame({"a": [1.0, 2, 3, 4], "b": [1.1, 2, 3, 4], "c": [1, 2.2, 3, 4]})
    with pytest.raises(ValueError, match="intraclass_correlation"):
        agreement(
            _write(frame, tmp_path), "continuous", raters=["a", "b", "c"], output_dir=tmp_path / "o"
        )
    res = agreement(
        _write(frame, tmp_path), "continuous", raters=["a", "b"], output_dir=tmp_path / "o"
    )
    assert "intraclass_correlation" in res["not_offered"] and "Lin" in res["not_offered"]
    assert "Landis" in res["_render"] and "convention" in res["_render"]


def test_where_filters_rows(tmp_path: Path) -> None:
    """Rows outside the filter are not rated."""
    frame = _grades()
    frame["site"] = np.where(np.arange(len(frame)) < 50, "A", "B")
    res = agreement(
        _write(frame, tmp_path),
        "ordinal",
        raters=["reader_a", "reader_c"],
        where=["site == A"],
        output_dir=tmp_path / "o",
    )
    sub = frame[frame["site"] == "A"]
    assert res["n_subjects"] == 50
    assert res["primary"]["estimate"] == pytest.approx(
        cohen_kappa_score(sub["reader_a"], sub["reader_c"], weights="quadratic"), abs=1e-4
    )


def test_make_figure_bland_altman_equals_agreement(ms_table: Path, tmp_path: Path) -> None:
    """make_figure's bias and limits are the agreement tool's numbers on the same data."""
    from medmcp_stats.engine.plots import PlotSpec, render

    rendered = render(
        PlotSpec(str(ms_table), "bland_altman", y=["nfl_baseline", "nfl_month12"]),
        tmp_path / "fig",
    )
    note = next(n for n in rendered.notes if n.startswith("Bland-Altman: "))
    shown = {
        k: float(v)
        for k, v in (kv.split(" = ") for kv in note.removeprefix("Bland-Altman: ").split(", "))
    }
    res = agreement(
        ms_table, "continuous", raters=["nfl_baseline", "nfl_month12"], output_dir=tmp_path / "agr"
    )
    ba = res["bland_altman"]
    assert ba is not None
    assert shown["bias"] == pytest.approx(ba["bias"], rel=1e-3)
    assert shown["loa_lower"] == pytest.approx(ba["loa_lower"], rel=1e-3)
    assert shown["loa_upper"] == pytest.approx(ba["loa_upper"], rel=1e-3)
    assert set(shown) == {"bias", "sd_difference", "loa_lower", "loa_upper"}
