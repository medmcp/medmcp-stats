"""Statistical tests: results match independent scipy/statsmodels references."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from medmcp_stats.engine import inference
from tests.conftest import normal_groups, skewed_groups


def p_of(result: Any) -> float:
    """The p-value of a scipy/statsmodels result (their stubs omit the attribute)."""
    return float(result.pvalue)


def stat_of(result: Any) -> float:
    """The statistic of a scipy result."""
    return float(result.statistic)


def _gd(frame: pd.DataFrame, subject: str | None = None) -> inference.GroupData:
    return inference.group_data(frame, value="value", group="group", subject=subject)


def _paired(n: int = 30, shift: float = 0.5, seed: int = 0, skewed: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    before = rng.normal(10, 2, n)
    noise = rng.exponential(1.5, n) * 2 if skewed else rng.normal(0, 1, n)
    after = before + shift + noise - (3.0 if skewed else 0.0)
    return pd.DataFrame(
        {
            "subject": np.tile(np.arange(n), 2),
            "group": np.repeat(["pre", "post"], n),
            "value": np.concatenate([before, after]),
        }
    )


class TestAgainstReferences:
    """Each test reproduces scipy/statsmodels to numerical precision."""

    def test_student_t(self) -> None:
        """Student's t-test equals scipy's equal-variance ttest_ind."""
        frame = normal_groups((20, 25), (0, 0.8), (1, 1))
        res = inference.compare(_gd(frame), method="ttest")
        a, b = _gd(frame).arrays()
        ref = stats.ttest_ind(a, b)
        assert res.statistic == pytest.approx(stat_of(ref))
        assert res.p_value == pytest.approx(p_of(ref))
        assert res.dof == "43"

    def test_welch_t(self) -> None:
        """Welch's t-test equals scipy's unequal-variance ttest_ind."""
        frame = normal_groups((15, 40), (0, 0.6), (1, 3))
        res = inference.compare(_gd(frame), method="welch")
        a, b = _gd(frame).arrays()
        ref = stats.ttest_ind(a, b, equal_var=False)
        assert res.p_value == pytest.approx(p_of(ref))

    def test_mann_whitney(self) -> None:
        """Mann-Whitney U equals scipy's two-sided test."""
        frame = skewed_groups((20, 22), (0, 0.9))
        res = inference.compare(_gd(frame), method="mannwhitney")
        a, b = _gd(frame).arrays()
        ref = stats.mannwhitneyu(a, b, alternative="two-sided")
        assert res.statistic == pytest.approx(stat_of(ref))
        assert res.p_value == pytest.approx(p_of(ref))

    def test_paired_t_and_wilcoxon(self) -> None:
        """Paired tests align subjects and equal ttest_rel / wilcoxon."""
        frame = _paired().sample(frac=1, random_state=3)  # shuffled rows
        gd = _gd(frame, subject="subject")
        assert gd.order == ["post", "pre"]
        post, pre = gd.arrays()
        t = inference.compare(gd, method="paired_ttest")
        assert t.p_value == pytest.approx(p_of(stats.ttest_rel(post, pre)))
        w = inference.compare(gd, method="wilcoxon")
        assert w.p_value == pytest.approx(p_of(stats.wilcoxon(post, pre)))

    def test_anova_kruskal_welch_anova(self) -> None:
        """Omnibus tests equal f_oneway, kruskal and statsmodels' Welch ANOVA."""
        frame = normal_groups((15, 18, 20), (0, 0.5, 1.0), (1, 1, 2.5))
        gd = _gd(frame)
        arrays = gd.arrays()
        anova = inference.compare(gd, method="anova", posthoc="none")
        assert anova.p_value == pytest.approx(p_of(stats.f_oneway(*arrays)))
        kw = inference.compare(gd, method="kruskal", posthoc="none")
        assert kw.p_value == pytest.approx(p_of(stats.kruskal(*arrays)))
        welch = inference.compare(gd, method="welch_anova", posthoc="none")
        ref = anova_oneway(arrays, use_var="unequal")
        assert welch.p_value == pytest.approx(p_of(ref), rel=1e-6)

    def test_friedman(self) -> None:
        """Friedman equals scipy's friedmanchisquare on aligned subjects."""
        rng = np.random.default_rng(4)
        n = 25
        base = rng.normal(0, 1, n)
        frame = pd.DataFrame(
            {
                "subject": np.tile(np.arange(n), 3),
                "group": np.repeat(["t0", "t1", "t2"], n),
                "value": np.concatenate([base, base + 0.4, base + rng.normal(0.8, 1, n)]),
            }
        )
        gd = _gd(frame, subject="subject")
        res = inference.compare(gd, method="friedman", posthoc="none")
        assert res.p_value == pytest.approx(p_of(stats.friedmanchisquare(*gd.arrays())))

    def test_tukey_matches_scipy(self) -> None:
        """Tukey HSD p-values equal scipy.stats.tukey_hsd."""
        frame = normal_groups((15, 18, 20), (0, 0.6, 1.2), (1, 1, 1))
        gd = _gd(frame)
        res = inference.compare(gd, method="anova", posthoc="tukey")
        ref = cast("Any", stats.tukey_hsd(*gd.arrays())).pvalue
        assert res.posthoc is not None
        for row in res.posthoc.to_dict("records"):
            i, j = gd.order.index(str(row["group_a"])), gd.order.index(str(row["group_b"]))
            assert row["p_adjusted"] == pytest.approx(ref[i, j], abs=1e-3)

    def test_pairwise_holm(self) -> None:
        """Bracket p-values are Holm-adjusted over the selected pairs only."""
        frame = normal_groups((20, 20, 20), (0, 0.5, 1.0), (1, 1, 1))
        gd = _gd(frame)
        pairs = [("A", "B"), ("A", "C")]
        table, used = inference.pairwise(gd, pairs, test="ttest", p_adjust="holm")
        assert used == "ttest"
        arrays = dict(zip(gd.order, gd.arrays(), strict=True))
        raw = [p_of(stats.ttest_ind(arrays[a], arrays[b])) for a, b in pairs]
        assert table["p_value"].tolist() == pytest.approx(raw)
        assert table["p_adjusted"].tolist() == pytest.approx(multipletests(raw, method="holm")[1])

    def test_correlations(self) -> None:
        """Pearson and Spearman equal scipy; partial correlation runs with covariates."""
        rng = np.random.default_rng(5)
        x = rng.normal(0, 1, 60)
        frame = pd.DataFrame(
            {"x": x, "y": 0.5 * x + rng.normal(0, 1, 60), "age": rng.normal(50, 9, 60)}
        )
        pearson = inference.correlate(frame, "x", "y", method="pearson")
        ref = stats.pearsonr(frame["x"], frame["y"])
        assert pearson.r == pytest.approx(stat_of(ref))
        assert pearson.p_value == pytest.approx(p_of(ref))
        assert pearson.ci95[0] < pearson.r < pearson.ci95[1]
        spearman = inference.correlate(frame, "x", "y", method="spearman")
        assert spearman.r == pytest.approx(stat_of(stats.spearmanr(frame["x"], frame["y"])))
        partial = inference.correlate(frame, "x", "y", method="pearson", covariates=["age"])
        assert partial.covariates == ["age"]
        assert partial.n == 60

    def test_chi_square_and_fisher(self) -> None:
        """Chi-square equals scipy (Yates on 2x2); Fisher is used for sparse 2x2 tables."""
        big = pd.DataFrame(
            {"a": ["x"] * 40 + ["y"] * 40, "b": ["p"] * 25 + ["q"] * 15 + ["p"] * 12 + ["q"] * 28}
        )
        res = inference.contingency(big, "a", "b")
        ref = stats.chi2_contingency(pd.crosstab(big["a"], big["b"]))
        assert res.method == "chi2"
        assert res.p_value == pytest.approx(p_of(ref))
        assert res.odds_ratio == pytest.approx((25 * 28) / (15 * 12))
        small = pd.DataFrame(
            {"a": ["x"] * 6 + ["y"] * 6, "b": ["p"] * 5 + ["q"] + ["p"] + ["q"] * 5}
        )
        fisher = inference.contingency(small, "a", "b")
        assert fisher.method == "fisher"
        assert fisher.p_value == pytest.approx(p_of(stats.fisher_exact([[5, 1], [1, 5]])))


class TestAutomaticChoice:
    """``auto`` picks the test the assumption checks point to, and says why."""

    def test_normal_equal_variance_gives_t_test(self) -> None:
        """Two normal groups with similar spread: Student's t-test."""
        res = inference.compare(_gd(normal_groups((30, 30), (0, 0.5), (1, 1))))
        assert res.method == "ttest"
        assert "automatically" in res.reason

    def test_unequal_variance_gives_welch(self) -> None:
        """Normal but very different spread: Welch's t-test."""
        res = inference.compare(_gd(normal_groups((30, 30), (0, 0.5), (1, 4), seed=2)))
        assert res.method == "welch"

    def test_skewed_gives_mann_whitney(self) -> None:
        """Skewed groups: Mann-Whitney U, naming the failing groups."""
        res = inference.compare(_gd(skewed_groups((30, 30), (0, 0.5))))
        assert res.method == "mannwhitney"
        assert "normality rejected" in res.reason

    def test_three_normal_groups_get_anova_and_tukey(self) -> None:
        """Three normal groups: ANOVA with Tukey post-hoc."""
        res = inference.compare(_gd(normal_groups((25, 25, 25), (0, 0.5, 1), (1, 1, 1))))
        assert res.method == "anova"
        assert res.posthoc_name == "Tukey HSD"
        assert res.posthoc is not None and len(res.posthoc) == 3

    def test_three_skewed_groups_get_kruskal_and_dunn(self) -> None:
        """Three skewed groups: Kruskal-Wallis with Dunn's test, Holm-corrected."""
        res = inference.compare(_gd(skewed_groups((25, 25, 25), (0, 0.5, 1))))
        assert res.method == "kruskal"
        assert res.posthoc_name == "Dunn's test"
        assert res.posthoc is not None
        assert (res.posthoc["p_adjusted"] >= res.posthoc["p_value"] - 1e-12).all()

    def test_paired_skewed_differences_get_wilcoxon(self) -> None:
        """Skewed paired differences: Wilcoxon signed-rank."""
        res = inference.compare(_gd(_paired(skewed=True, n=40), subject="subject"))
        assert res.method == "wilcoxon"

    def test_ordinal_correlation_is_spearman(self) -> None:
        """A score with few distinct values (EDSS-like) gets Spearman."""
        rng = np.random.default_rng(6)
        frame = pd.DataFrame(
            {"edss": rng.integers(0, 7, 50).astype(float), "v": rng.normal(0, 1, 50)}
        )
        res = inference.correlate(frame, "edss", "v")
        assert res.method == "spearman"
        assert "ordinal" in res.reason


class TestGuards:
    """Mismatched requests fail clearly; questionable ones get an advisory."""

    def test_paired_test_on_independent_data(self) -> None:
        """A paired test needs subjects."""
        with pytest.raises(ValueError, match="paired test"):
            inference.compare(_gd(normal_groups((10, 10), (0, 1), (1, 1))), method="wilcoxon")

    def test_two_group_test_on_three_groups(self) -> None:
        """A two-group test refuses three groups."""
        frame = normal_groups((10, 10, 10), (0, 1, 2), (1, 1, 1))
        with pytest.raises(ValueError, match="exactly 2 groups"):
            inference.compare(_gd(frame), method="ttest")

    def test_parametric_on_skewed_data_is_honoured_with_advisory(self) -> None:
        """The user's choice runs; the advisory names the better-suited test."""
        res = inference.compare(_gd(skewed_groups((30, 30), (0, 0.5))), method="ttest")
        assert res.method == "ttest"
        assert any("Mann-Whitney" in a for a in res.advisory)

    def test_incomplete_subjects_are_dropped_and_reported(self) -> None:
        """Paired analysis keeps only subjects measured in every group."""
        frame = _paired(n=20).iloc[:-3]  # three subjects lack a "post" value
        gd = _gd(frame, subject="subject")
        assert gd.dropped == 3
        res = inference.compare(gd, method="paired_ttest")
        assert any("3 subjects" in a for a in res.advisory)

    def test_repeated_subject_in_group_is_rejected(self) -> None:
        """Two values for one subject in one group is an error, not a silent average."""
        frame = pd.DataFrame(
            {"subject": [1, 1, 2, 2], "group": ["a", "a", "b", "b"], "value": [1.0, 2, 3, 4]}
        )
        with pytest.raises(ValueError, match="repeated entries"):
            _gd(frame, subject="subject")

    def test_too_few_groups(self) -> None:
        """One group cannot be compared."""
        with pytest.raises(ValueError, match="at least 2 groups"):
            _gd(pd.DataFrame({"group": ["a"] * 5, "value": np.arange(5.0)}))


def test_describe_flags_identifiers_without_listing_them() -> None:
    """Identifier-like columns are summarised as a count, never listed."""
    frame = pd.DataFrame(
        {"id": [f"P{i}" for i in range(30)], "sex": ["F", "M"] * 15, "age": np.arange(30.0)}
    )
    table = inference.describe_table(frame).set_index("column")
    assert table.loc["id", "type"] == "text / identifier-like"
    assert "P1" not in str(table.loc["id", "levels"])
    assert table.loc["sex", "levels"] == "F: 15; M: 15"
    assert table.loc["age", "median"] == pytest.approx(14.5)


def test_describe_reports_missing_percentage_and_skewness() -> None:
    """Missing share per column and scipy's bias-corrected skewness for numbers."""
    from scipy import stats as sps

    values = np.exp(np.random.default_rng(0).normal(0, 1, 40))
    frame = pd.DataFrame({"volume": values, "few": [1.0, np.nan] + [2.0] * 38})
    table = inference.describe_table(frame).set_index("column")
    assert table.loc["volume", "skewness"] == pytest.approx(sps.skew(values, bias=False))
    assert table.loc["few", "missing_pct"] == pytest.approx(2.5)
