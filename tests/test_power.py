"""Sample size and power, checked against statsmodels and pingouin called directly."""

from __future__ import annotations

import math
from pathlib import Path

import pingouin as pg
import pytest
from statsmodels.stats.power import FTestAnovaPower, NormalIndPower, TTestIndPower, TTestPower
from statsmodels.stats.proportion import proportion_effectsize

from medmcp_stats.tools.power import power_analysis


def test_two_sample_n_matches_statsmodels(tmp_path: Path) -> None:
    """Cohen's d = 0.5, power 0.8: n per group is the solver's n rounded up (64, as in G*Power)."""
    res = power_analysis("two_sample_t", effect_size=0.5, output_dir=tmp_path)
    exact = TTestIndPower().solve_power(0.5, alpha=0.05, power=0.8)
    assert res["n_exact"] == pytest.approx(exact, abs=0.01)
    assert res["n_per_group"] == [math.ceil(exact)] * 2 == [64, 64]
    assert res["n_total"] == 128
    assert res["power"] == pytest.approx(TTestIndPower().power(0.5, nobs1=64, alpha=0.05), abs=1e-4)
    assert res["figure_path"] is not None and Path(res["figure_path"]).is_file()
    assert "64 per group" in res["report_sentence"]


def test_unequal_allocation_follows_ratio() -> None:
    """With ratio = 2, group 2 is twice group 1, both from TTestIndPower."""
    res = power_analysis("two_sample_t", effect_size=0.5, ratio=2)
    exact = TTestIndPower().solve_power(0.5, alpha=0.05, power=0.8, ratio=2)
    assert res["n_per_group"] == [math.ceil(exact), math.ceil(math.ceil(exact) * 2)]


def test_power_for_given_n_paired() -> None:
    """With n given, the power equals TTestPower for that many pairs."""
    res = power_analysis("paired_t", effect_size=0.4, n=30, sided="one-sided")
    ref = TTestPower().power(0.4, nobs=30, alpha=0.05, alternative="larger")
    assert res["solved_for"] == "power"
    assert res["power"] == pytest.approx(ref, abs=1e-4)


def test_anova_total_n() -> None:
    """ANOVA: statsmodels solves the total n; per group is rounded up."""
    res = power_analysis("anova", effect_size=0.25, k_groups=3)
    exact = FTestAnovaPower().solve_power(0.25, alpha=0.05, power=0.8, k_groups=3)
    per = math.ceil(exact / 3)
    assert res["n_per_group"] == [per] * 3
    assert res["power"] == pytest.approx(
        FTestAnovaPower().power(0.25, nobs=per * 3, alpha=0.05, k_groups=3), abs=1e-4
    )


def test_two_proportions() -> None:
    """30% vs 15%: Cohen's h from proportion_effectsize, n from NormalIndPower."""
    res = power_analysis("two_proportions", proportions=[0.30, 0.15], power=0.9)
    h = proportion_effectsize(0.30, 0.15)
    exact = NormalIndPower().solve_power(h, alpha=0.05, power=0.9)
    assert res["effect_size"]["value"] == pytest.approx(h, abs=1e-4)
    assert res["n_per_group"] == [math.ceil(exact)] * 2


def test_correlation_uses_pingouin() -> None:
    """For r = 0.3, n comes from pingouin.power_corr, rounded up."""
    res = power_analysis("correlation", effect_size=0.3)
    assert res["n_total"] == math.ceil(float(pg.power_corr(r=0.3, power=0.8)))  # type: ignore[arg-type]


def test_render_refuses_post_hoc_power() -> None:
    """Every result carries the warning against observed power."""
    res = power_analysis("two_sample_t", effect_size=0.5)
    assert "post-hoc" in res["_render"]
    with pytest.raises(ValueError, match="directly"):
        power_analysis("two_sample_t")
    with pytest.raises(ValueError, match="either power"):
        power_analysis("two_sample_t", effect_size=0.5, power=0.8, n=20)
