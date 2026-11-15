"""Statistical tests: group comparisons, assumptions, correlation, contingency.

The test is always named in the result together with the reason it was chosen.
``method="auto"`` picks one from the assumption checks and says why; any explicit
method is honoured as given, with a non-binding advisory when the checks argue
against it. The person running the analysis chooses — the tool informs.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from typing import Literal, cast

import numpy as np
import pandas as pd
import pingouin as pg
import scikit_posthocs as sp
from scipy import stats
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.multitest import multipletests

from medmcp_stats.engine.data import (
    as_category,
    check_order,
    looks_like_id,
    natural_order,
    numeric,
)

CompareMethod = Literal[
    "auto",
    "ttest",
    "welch",
    "mannwhitney",
    "paired_ttest",
    "wilcoxon",
    "anova",
    "welch_anova",
    "kruskal",
    "rm_anova",
    "friedman",
]
PosthocMethod = Literal["auto", "tukey", "games_howell", "dunn", "pairwise", "none"]
PAdjust = Literal["holm", "bonferroni", "fdr_bh", "none"]
PairTest = Literal["auto", "ttest", "welch", "mannwhitney", "paired_ttest", "wilcoxon"]
CorrMethod = Literal["auto", "pearson", "spearman", "kendall"]
ContingencyMethod = Literal["auto", "chi2", "fisher"]

TEST_NAMES: dict[str, str] = {
    "ttest": "Student's t-test",
    "welch": "Welch's t-test",
    "mannwhitney": "Mann-Whitney U test",
    "paired_ttest": "paired t-test",
    "wilcoxon": "Wilcoxon signed-rank test",
    "anova": "one-way ANOVA",
    "welch_anova": "Welch's ANOVA",
    "kruskal": "Kruskal-Wallis test",
    "rm_anova": "repeated-measures ANOVA",
    "friedman": "Friedman test",
}
POSTHOC_NAMES: dict[str, str] = {
    "tukey": "Tukey HSD",
    "games_howell": "Games-Howell",
    "dunn": "Dunn's test",
    "pairwise": "pairwise tests",
}
ADJUST_NAMES: dict[str, str] = {
    "holm": "Holm",
    "bonferroni": "Bonferroni",
    "fdr_bh": "Benjamini-Hochberg FDR",
    "none": "no",
}
_PG_ADJUST = {"holm": "holm", "bonferroni": "bonf", "fdr_bh": "fdr_bh", "none": "none"}
_SM_ADJUST = {"holm": "holm", "bonferroni": "bonferroni", "fdr_bh": "fdr_bh"}

_PAIRED = {"paired_ttest", "wilcoxon", "rm_anova", "friedman"}
_TWO_GROUP = {"ttest", "welch", "mannwhitney", "paired_ttest", "wilcoxon"}
_PARAMETRIC = {"ttest", "welch", "paired_ttest", "anova", "welch_anova", "rm_anova"}

# Above this, Shapiro-Wilk flags deviations too small to matter for a t-test or
# ANOVA; the skew is used instead.
_LARGE_N = 50
_MAX_ABS_SKEW = 1.0
_MIN_N_SKEW = 8
ALPHA = 0.05


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class GroupData:
    """Numeric values split by group, ready for testing.

    Attributes:
        frame: Long data with columns ``group``, ``value`` and (paired) ``subject``.
        order: Group labels in display order.
        paired: Whether observations are matched by subject across groups.
        dropped: Rows (or, paired, subjects) left out for missing values.
    """

    frame: pd.DataFrame
    order: list[str]
    paired: bool
    dropped: int

    def arrays(self) -> list[np.ndarray]:
        """Values per group, in ``order`` (paired: aligned by subject)."""
        if self.paired:
            wide = self.wide()
            return [wide[g].to_numpy(dtype=float) for g in self.order]
        return [
            self.frame.loc[self.frame["group"] == g, "value"].to_numpy(dtype=float)
            for g in self.order
        ]

    def wide(self) -> pd.DataFrame:
        """Paired data as one row per subject, one column per group."""
        wide = self.frame.pivot(index="subject", columns="group", values="value")
        return cast("pd.DataFrame", wide[self.order])


def group_data(
    frame: pd.DataFrame,
    *,
    value: str,
    group: str,
    subject: str | None = None,
    order: Sequence[str] | None = None,
) -> GroupData:
    """Collect *value* by *group*; with *subject*, keep only complete subjects.

    Raises:
        ValueError: If fewer than two groups have data, or a subject appears twice
            in one group.
    """
    data = pd.DataFrame(
        {"group": as_category(cast("pd.Series", frame[group])), "value": numeric(frame, value)}
    )
    if subject is not None:
        data["subject"] = frame[subject].astype(str).to_numpy()
    before = len(data)
    data = data.dropna(subset=["group", "value"])
    present = natural_order(data["group"].unique().tolist())
    levels = check_order(order, present, "group")
    data = data.loc[data["group"].isin(levels)]
    dropped = before - len(data)
    if subject is not None:
        if data.duplicated(subset=["subject", "group"]).any():
            raise ValueError(
                f"subject column {subject!r} has repeated entries within a group; "
                "paired tests need one value per subject per group"
            )
        counts = cast("pd.Series", data.groupby("subject")["group"].nunique())
        complete = counts.loc[counts == len(levels)].index
        incomplete = int((counts < len(levels)).sum())
        data = data.loc[data["subject"].isin(list(complete))]
        dropped = incomplete
    if len(levels) < 2 or data["group"].nunique() < 2:
        raise ValueError(f"need at least 2 groups with data, got {data['group'].nunique()}")
    return GroupData(data.reset_index(drop=True), levels, subject is not None, dropped)


def describe_groups(data: GroupData) -> pd.DataFrame:
    """Per-group n, mean, SD, SEM, median, IQR, min and max."""
    rows: list[dict[str, object]] = []
    for label, values in zip(data.order, data.arrays(), strict=True):
        n = int(values.size)
        rows.append(
            {
                "group": label,
                "n": n,
                "mean": float(np.mean(values)) if n else math.nan,
                "sd": float(np.std(values, ddof=1)) if n > 1 else math.nan,
                "sem": float(stats.sem(values)) if n > 1 else math.nan,
                "median": float(np.median(values)) if n else math.nan,
                "q1": float(np.percentile(values, 25)) if n else math.nan,
                "q3": float(np.percentile(values, 75)) if n else math.nan,
                "min": float(np.min(values)) if n else math.nan,
                "max": float(np.max(values)) if n else math.nan,
            }
        )
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- assumptions


@dataclass
class Assumptions:
    """Normality and equal-variance checks for a group comparison.

    Attributes:
        normality: Per group (paired, two groups: the differences): ``n``,
            ``test``, ``statistic``, ``p_value``, ``skew`` and ``normal`` (True,
            False, or None when the group is too small to test).
        variance_test: ``"Levene (median-centred)"`` or None when not applicable.
        variance_statistic: Levene's W.
        variance_p: Levene's p-value.
        equal_variance: Whether variances look equal (None when not tested).
        parametric_ok: Whether a parametric test looks appropriate.
        recommended: The method ``auto`` would run.
        reason: One sentence on why.
        notes: Extra caveats (small groups, large samples).
    """

    normality: pd.DataFrame
    variance_test: str | None
    variance_statistic: float | None
    variance_p: float | None
    equal_variance: bool | None
    parametric_ok: bool
    recommended: str
    reason: str
    notes: list[str] = field(default_factory=list)


def _normality_row(label: str, values: np.ndarray) -> dict[str, object]:
    n = int(values.size)
    skew = float(stats.skew(values, bias=False)) if n > 2 else math.nan
    if n < 3 or np.ptp(values) == 0:
        return {
            "group": label,
            "n": n,
            "test": "",
            "statistic": math.nan,
            "p_value": math.nan,
            "skew": skew,
            "normal": None,
        }
    if n > 5000:
        statistic, p = cast("tuple[float, float]", stats.normaltest(values))
        test = "D'Agostino-Pearson"
    else:
        statistic, p = cast("tuple[float, float]", stats.shapiro(values))
        test = "Shapiro-Wilk"
    normal = bool(p > ALPHA)
    if not normal and n >= _LARGE_N and abs(skew) < _MAX_ABS_SKEW:
        normal = True  # large sample, mild skew: the test is robust here
    return {
        "group": label,
        "n": n,
        "test": test,
        "statistic": float(statistic),
        "p_value": float(p),
        "skew": skew,
        "normal": normal,
    }


def check_assumptions(data: GroupData) -> Assumptions:
    """Check normality (per group, or of paired differences) and equal variances."""
    arrays = data.arrays()
    k = len(arrays)
    notes: list[str] = []
    if data.paired and k == 2:
        rows = [_normality_row(f"{data.order[1]} - {data.order[0]}", arrays[1] - arrays[0])]
    else:
        rows = [_normality_row(g, a) for g, a in zip(data.order, arrays, strict=True)]
    normality = pd.DataFrame(rows)

    untestable = [str(r["group"]) for r in rows if r["normal"] is None]
    normal_flags = [r["normal"] for r in rows if r["normal"] is not None]
    if untestable:
        notes.append(
            f"normality could not be tested for {', '.join(untestable)} "
            "(fewer than 3 values or no variation)"
        )
    if any(int(cast("int", r["n"])) < 10 for r in rows):
        notes.append(
            "groups under 10 give normality tests little power; a non-parametric test is "
            "the safer default unless the variable is known to be normally distributed"
        )
    if any(int(cast("int", r["n"])) >= _LARGE_N for r in rows):
        notes.append(
            f"with n >= {_LARGE_N}, mild skew (|skew| < {_MAX_ABS_SKEW:g}) is accepted as "
            "approximately normal even when Shapiro-Wilk rejects"
        )
    parametric_ok = bool(normal_flags) and all(normal_flags) and not untestable

    variance_test: str | None = None
    w_stat: float | None = None
    w_p: float | None = None
    equal: bool | None = None
    if not data.paired and all(a.size >= 2 for a in arrays):
        lev = cast("tuple[float, float]", stats.levene(*arrays, center="median"))
        variance_test = "Levene (median-centred)"
        w_stat, w_p = float(lev[0]), float(lev[1])
        if math.isnan(w_p):
            w_stat = w_p = None
        else:
            equal = bool(w_p > ALPHA)

    failing = [str(r["group"]) for r in rows if r["normal"] is False]
    why_not = (
        f"normality rejected for {', '.join(failing)}" if failing else "normality not testable"
    )
    if data.paired:
        if k == 2:
            recommended = "paired_ttest" if parametric_ok else "wilcoxon"
            reason = (
                "the paired differences look normally distributed"
                if parametric_ok
                else f"{why_not} in the paired differences"
            )
        else:
            recommended = "rm_anova" if parametric_ok else "friedman"
            reason = "all groups look normally distributed" if parametric_ok else why_not
    elif k == 2:
        if parametric_ok:
            recommended = "welch" if equal is False else "ttest"
            reason = "both groups look normally distributed" + (
                ", but their variances differ" if equal is False else " with similar variances"
            )
        else:
            recommended, reason = "mannwhitney", why_not
    elif parametric_ok:
        recommended = "welch_anova" if equal is False else "anova"
        reason = "all groups look normally distributed" + (
            ", but their variances differ" if equal is False else " with similar variances"
        )
    else:
        recommended, reason = "kruskal", why_not
    return Assumptions(
        normality, variance_test, w_stat, w_p, equal, parametric_ok, recommended, reason, notes
    )


# --------------------------------------------------------------------- comparison


@dataclass
class Comparison:
    """Result of comparing a numeric variable across groups.

    Attributes:
        method: Method key actually run (see ``TEST_NAMES``).
        test_name: Human-readable test name.
        statistic_name: e.g. ``t``, ``U``, ``F``, ``H``.
        statistic: The test statistic.
        dof: Degrees of freedom as text (``"18"``, ``"2, 27"``), or "".
        p_value: The omnibus p-value (Greenhouse-Geisser corrected for a
            repeated-measures ANOVA when sphericity is violated).
        effect_name: Name of the effect size.
        effect_size: The effect size value, or None when no library provides one.
        mean_difference: Mean of the first group minus mean of the second (t-tests
            only; numpy means).
        mean_difference_ci: 95 % CI of the mean difference (t-tests only).
        groups: Per-group descriptives.
        posthoc: Pairwise comparisons (more than two groups), or None.
        posthoc_name: Name of the post-hoc procedure, or "".
        p_adjust: Multiple-comparison correction used for the post-hoc p-values.
        paired: Whether the comparison was paired.
        dropped: Rows or subjects left out for missing values.
        assumptions: The assumption checks.
        reason: Why this method was used.
        advisory: Non-binding notes about the choice.
    """

    method: str
    test_name: str
    statistic_name: str
    statistic: float
    dof: str
    p_value: float
    effect_name: str
    effect_size: float | None
    mean_difference_ci: tuple[float, float] | None
    mean_difference: float | None
    groups: pd.DataFrame
    posthoc: pd.DataFrame | None
    posthoc_name: str
    p_adjust: str
    paired: bool
    dropped: int
    assumptions: Assumptions
    reason: str
    advisory: list[str]


def _fmt_dof(*values: float) -> str:
    return ", ".join(f"{v:.0f}" if float(v).is_integer() else f"{v:.2f}" for v in values)


def _two_sample(method: str, a: np.ndarray, b: np.ndarray) -> dict[str, object]:
    """Run one two-group test; returns statistic, dof, p, effect, CI."""
    if method in ("ttest", "welch", "paired_ttest"):
        # pingouin types correction as str but takes a bool (or "auto").
        welch = cast("str", method == "welch")
        res = pg.ttest(a, b, paired=method == "paired_ttest", correction=welch)
        ci = cast("np.ndarray", res["CI95"].iloc[0])
        return {
            "statistic_name": "t",
            "statistic": float(res["T"].iloc[0]),
            "dof": _fmt_dof(float(res["dof"].iloc[0])),
            "p": float(res["p_val"].iloc[0]),
            "effect_name": "Cohen's d",
            "effect": float(res["cohen_d"].iloc[0]),
            "ci": (float(ci[0]), float(ci[1])),
            # The estimate pingouin's CI is built around (first minus second; for
            # paired data the mean of the differences, which is the same number).
            "diff": float(np.mean(a) - np.mean(b)),
        }
    if method == "mannwhitney":
        res = pg.mwu(a, b)
        return {
            "statistic_name": "U",
            "statistic": float(res["U_val"].iloc[0]),
            "dof": "",
            "p": float(res["p_val"].iloc[0]),
            "effect_name": "rank-biserial r",
            "effect": float(res["RBC"].iloc[0]),
            "ci": None,
        }
    if method == "wilcoxon":
        res = pg.wilcoxon(a, b)
        return {
            "statistic_name": "W",
            "statistic": float(res["W_val"].iloc[0]),
            "dof": "",
            "p": float(res["p_val"].iloc[0]),
            "effect_name": "rank-biserial r",
            "effect": float(res["RBC"].iloc[0]),
            "ci": None,
        }
    raise ValueError(f"not a two-group test: {method}")


def _omnibus(method: str, data: GroupData) -> dict[str, object]:
    long = data.frame
    if method in ("anova", "welch_anova"):
        fn = pg.anova if method == "anova" else pg.welch_anova
        res = fn(data=long, dv="value", between="group")
        return {
            "statistic_name": "F",
            "statistic": float(res["F"].iloc[0]),
            "dof": _fmt_dof(float(res["ddof1"].iloc[0]), float(res["ddof2"].iloc[0])),
            "p": float(res["p_unc"].iloc[0]),
            "effect_name": "eta squared",
            "effect": float(res["np2"].iloc[0]),
            "ci": None,
            "note": "",
        }
    if method == "kruskal":
        res = pg.kruskal(data=long, dv="value", between="group")
        return {
            "statistic_name": "H",
            "statistic": float(res["H"].iloc[0]),
            "dof": _fmt_dof(float(res["ddof1"].iloc[0])),
            "p": float(res["p_unc"].iloc[0]),
            # No established library returns an effect size for Kruskal-Wallis
            # (pingouin.kruskal gives H and p only); none is computed by hand.
            "effect_name": "",
            "effect": None,
            "ci": None,
            "note": "no effect size: none of the statistics libraries used here provides one "
            "for Kruskal-Wallis",
        }
    if method == "rm_anova":
        res = pg.rm_anova(
            data=long, dv="value", within="group", subject="subject", correction=cast("str", True)
        )
        p = float(res["p_unc"].iloc[0])
        note = ""
        if "sphericity" in res.columns and not bool(res["sphericity"].iloc[0]):
            p = float(res["p_GG_corr"].iloc[0])
            note = "sphericity violated (Mauchly); p is Greenhouse-Geisser corrected"
        return {
            "statistic_name": "F",
            "statistic": float(res["F"].iloc[0]),
            "dof": _fmt_dof(float(res["ddof1"].iloc[0]), float(res["ddof2"].iloc[0])),
            "p": p,
            "effect_name": "generalised eta squared",
            "effect": float(res["ng2"].iloc[0]),
            "ci": None,
            "note": note,
        }
    if method == "friedman":
        res = pg.friedman(data=long, dv="value", within="group", subject="subject")
        return {
            "statistic_name": "Q",
            "statistic": float(res["Q"].iloc[0]),
            "dof": _fmt_dof(float(res["ddof1"].iloc[0])),
            "p": float(res["p_unc"].iloc[0]),
            "effect_name": "Kendall's W",
            "effect": float(res["W"].iloc[0]),
            "ci": None,
            "note": "",
        }
    raise ValueError(f"not a multi-group test: {method}")


def _posthoc(method: str, omnibus: str, data: GroupData, p_adjust: PAdjust) -> pd.DataFrame:
    long = data.frame
    if method == "tukey":
        res = pg.pairwise_tukey(data=long, dv="value", between="group")
        out = pd.DataFrame(
            {
                "group_a": res["A"],
                "group_b": res["B"],
                "difference": res["diff"],
                "statistic": res["T"],
                "p_value": math.nan,
                "p_adjusted": res["p_tukey"],
                "hedges_g": res["hedges"],
            }
        )
    elif method == "games_howell":
        res = pg.pairwise_gameshowell(data=long, dv="value", between="group")
        out = pd.DataFrame(
            {
                "group_a": res["A"],
                "group_b": res["B"],
                "difference": res["diff"],
                "statistic": res["T"],
                "p_value": math.nan,
                "p_adjusted": res["pval"],
                "hedges_g": res["hedges"],
            }
        )
    elif method == "dunn":
        if data.paired:
            raise ValueError("Dunn's test is for independent groups; use 'pairwise' for paired")
        adj = None if p_adjust == "none" else _SM_ADJUST[p_adjust]
        raw = sp.posthoc_dunn(long, val_col="value", group_col="group")
        corrected = sp.posthoc_dunn(long, val_col="value", group_col="group", p_adjust=adj)
        rows = [
            {
                "group_a": a,
                "group_b": b,
                "difference": math.nan,
                "statistic": math.nan,
                "p_value": float(raw.loc[a, b]),
                "p_adjusted": float(corrected.loc[a, b]),
                "hedges_g": math.nan,
            }
            for a, b in combinations(data.order, 2)
        ]
        out = pd.DataFrame(rows)
    elif method == "pairwise":
        parametric = omnibus in _PARAMETRIC
        padjust = _PG_ADJUST[p_adjust]
        if data.paired:
            res = pg.pairwise_tests(
                data=long,
                dv="value",
                within="group",
                subject="subject",
                parametric=parametric,
                padjust=padjust,
            )
        else:
            res = pg.pairwise_tests(
                data=long, dv="value", between="group", parametric=parametric, padjust=padjust
            )
        stat_col = next(c for c in ("T", "U_val", "W_val") if c in res.columns)
        p_corr = res["p_corr"] if "p_corr" in res.columns else res["p_unc"]
        out = pd.DataFrame(
            {
                "group_a": res["A"],
                "group_b": res["B"],
                "difference": math.nan,
                "statistic": res[stat_col],
                "p_value": res["p_unc"],
                "p_adjusted": p_corr,
                "hedges_g": res["hedges"],
            }
        )
    else:
        raise ValueError(f"unknown post-hoc method {method!r}")
    return out.reset_index(drop=True)


_AUTO_POSTHOC = {
    "anova": "tukey",
    "welch_anova": "games_howell",
    "kruskal": "dunn",
    "rm_anova": "pairwise",
    "friedman": "pairwise",
}


def compare(
    data: GroupData,
    *,
    method: CompareMethod = "auto",
    posthoc: PosthocMethod = "auto",
    p_adjust: PAdjust = "holm",
) -> Comparison:
    """Compare groups with the chosen (or recommended) test.

    Raises:
        ValueError: If the method does not fit the data (paired vs independent,
            two groups vs more).
    """
    checks = check_assumptions(data)
    k = len(data.order)
    advisory: list[str] = []
    if method == "auto":
        chosen = checks.recommended
        reason = f"chosen automatically: {checks.reason}"
    else:
        chosen = method
        reason = "chosen by the user"
        if chosen in _PAIRED and not data.paired:
            raise ValueError(f"{chosen} is a paired test; give the subject column (or paired=True)")
        if chosen not in _PAIRED and data.paired:
            raise ValueError(f"{chosen} is for independent groups, but the data are paired")
        if chosen in _TWO_GROUP and k != 2:
            raise ValueError(f"{chosen} compares exactly 2 groups; there are {k}")
        if chosen not in _TWO_GROUP and k == 2:
            advisory.append(f"{TEST_NAMES[chosen]} with 2 groups; a two-group test is equivalent")
        if chosen in _PARAMETRIC and not checks.parametric_ok:
            advisory.append(
                f"{TEST_NAMES[chosen]} assumes normally distributed data, but {checks.reason}; "
                f"the assumption checks suggest {TEST_NAMES[checks.recommended]}"
            )
        if chosen == "ttest" and checks.equal_variance is False:
            advisory.append(
                "variances differ (Levene); Welch's t-test does not assume equal variances"
            )
        if chosen == "anova" and checks.equal_variance is False:
            advisory.append(
                "variances differ (Levene); Welch's ANOVA does not assume equal variances"
            )

    if data.dropped:
        what = (
            "subjects without a value in every group" if data.paired else "rows with missing values"
        )
        advisory.append(f"{data.dropped} {what} were left out")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if chosen in _TWO_GROUP:
            a, b = data.arrays()
            res = _two_sample(chosen, a, b)
        else:
            res = _omnibus(chosen, data)
            if res.get("note"):
                advisory.append(str(res["note"]))

        table: pd.DataFrame | None = None
        posthoc_used = ""
        if k > 2 and posthoc != "none":
            posthoc_used = _AUTO_POSTHOC[chosen] if posthoc == "auto" else posthoc
            table = _posthoc(posthoc_used, chosen, data, p_adjust)

    ci = cast("tuple[float, float] | None", res["ci"])
    return Comparison(
        method=chosen,
        test_name=TEST_NAMES[chosen],
        statistic_name=str(res["statistic_name"]),
        statistic=float(cast("float", res["statistic"])),
        dof=str(res["dof"]),
        p_value=float(cast("float", res["p"])),
        effect_name=str(res["effect_name"]),
        effect_size=None if res["effect"] is None else float(cast("float", res["effect"])),
        mean_difference_ci=ci,
        mean_difference=cast("float | None", res.get("diff")),
        groups=describe_groups(data),
        posthoc=table,
        posthoc_name=POSTHOC_NAMES.get(posthoc_used, ""),
        p_adjust=p_adjust if posthoc_used not in ("tukey", "games_howell") else "built in",
        paired=data.paired,
        dropped=data.dropped,
        assumptions=checks,
        reason=reason,
        advisory=advisory,
    )


def pairwise(
    data: GroupData,
    pairs: Sequence[tuple[str, str]],
    *,
    test: PairTest = "auto",
    p_adjust: PAdjust = "holm",
) -> tuple[pd.DataFrame, str]:
    """Two-group tests for selected pairs, corrected over those pairs.

    Used for significance brackets on a figure.

    Returns:
        ``(table, method)`` where the table has ``group_a``, ``group_b``,
        ``p_value`` and ``p_adjusted``.
    """
    if test == "auto":
        if data.paired:
            test = "paired_ttest" if check_assumptions(data).parametric_ok else "wilcoxon"
        else:
            test = "welch" if check_assumptions(data).parametric_ok else "mannwhitney"
    if (test in _PAIRED) != data.paired:
        kind = "paired" if test in _PAIRED else "independent"
        raise ValueError(f"{TEST_NAMES[test]} is {kind}, which does not match the data")
    by_group = dict(zip(data.order, data.arrays(), strict=True))
    rows: list[dict[str, object]] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for a, b in pairs:
            for label in (a, b):
                if label not in by_group:
                    raise ValueError(f"group {label!r} is not in the data: {data.order}")
            res = _two_sample(test, by_group[a], by_group[b])
            rows.append({"group_a": a, "group_b": b, "p_value": float(cast("float", res["p"]))})
    table = pd.DataFrame(rows)
    if p_adjust == "none" or len(table) < 2:
        table["p_adjusted"] = table["p_value"]
    else:
        table["p_adjusted"] = multipletests(table["p_value"], method=_SM_ADJUST[p_adjust])[1]
    return table, test


# -------------------------------------------------------------------- correlation


@dataclass
class Correlation:
    """A (partial) correlation between two numeric variables.

    Attributes:
        method: ``pearson``, ``spearman`` or ``kendall``.
        n: Complete observations used.
        r: The correlation coefficient.
        ci95: Its 95 % confidence interval.
        p_value: Two-sided p-value.
        covariates: Variables partialled out.
        reason: Why this method was used.
        advisory: Non-binding notes.
    """

    method: str
    n: int
    r: float
    ci95: tuple[float, float]
    p_value: float
    covariates: list[str]
    reason: str
    advisory: list[str]


def _looks_normal(values: np.ndarray) -> bool:
    if values.size < 3 or np.ptp(values) == 0:
        return False
    row = _normality_row("", values)
    return bool(row["normal"])


def correlate(
    frame: pd.DataFrame,
    x: str,
    y: str,
    *,
    method: CorrMethod = "auto",
    covariates: Sequence[str] = (),
) -> Correlation:
    """Correlate *x* and *y*, optionally partialling out *covariates*.

    Raises:
        ValueError: If fewer than 3 complete observations remain.
    """
    cols = [x, y, *covariates]
    data = pd.DataFrame({c: numeric(frame, c) for c in cols}).dropna()
    if len(data) < 3:
        raise ValueError(f"need at least 3 complete observations, got {len(data)}")
    advisory: list[str] = []
    xv, yv = data[x].to_numpy(dtype=float), data[y].to_numpy(dtype=float)
    ordinal = [c for c in (x, y) if data[c].nunique() <= 10]
    if method == "auto":
        if ordinal:
            chosen, reason = "spearman", f"{', '.join(ordinal)} has few distinct values (ordinal)"
        elif _looks_normal(xv) and _looks_normal(yv):
            chosen, reason = "pearson", "both variables look normally distributed"
        else:
            chosen, reason = "spearman", "at least one variable is not normally distributed"
        reason = f"chosen automatically: {reason}"
    else:
        chosen, reason = method, "chosen by the user"
        if chosen == "pearson" and ordinal:
            advisory.append(
                f"{', '.join(ordinal)} has few distinct values; Spearman suits ordinal data better"
            )
    if chosen == "kendall" and covariates:
        raise ValueError("partial correlation supports pearson or spearman, not kendall")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if covariates:
            res = pg.partial_corr(data=data, x=x, y=y, covar=list(covariates), method=chosen)
        else:
            res = pg.corr(xv, yv, method=chosen)
    res = cast("pd.DataFrame", res)
    ci = cast("np.ndarray", res["CI95"].iloc[0])
    dropped = len(frame) - len(data)
    if dropped:
        advisory.append(f"{dropped} rows with missing values were left out")
    return Correlation(
        chosen,
        int(res["n"].iloc[0]),
        float(res["r"].iloc[0]),
        (float(ci[0]), float(ci[1])),
        float(res["p_val"].iloc[0]),
        list(covariates),
        reason,
        advisory,
    )


# -------------------------------------------------------------------- contingency


@dataclass
class Contingency:
    """Association between two categorical variables.

    Attributes:
        method: ``chi2`` or ``fisher``.
        test_name: Human-readable name.
        observed: The contingency table.
        expected: Expected counts under independence.
        statistic: Chi-square statistic (None for Fisher).
        dof: Degrees of freedom (None for Fisher).
        p_value: The p-value.
        cramers_v: Cramér's V.
        odds_ratio: Odds ratio (2x2 only).
        odds_ratio_ci: Its 95 % CI (2x2 only).
        reason: Why this method was used.
        advisory: Non-binding notes.
    """

    method: str
    test_name: str
    observed: pd.DataFrame
    expected: pd.DataFrame
    statistic: float | None
    dof: int | None
    p_value: float
    cramers_v: float
    odds_ratio: float | None
    odds_ratio_ci: tuple[float, float] | None
    reason: str
    advisory: list[str]


def contingency(
    frame: pd.DataFrame, rows: str, columns: str, *, method: ContingencyMethod = "auto"
) -> Contingency:
    """Chi-square or Fisher's exact test of independence.

    Raises:
        ValueError: If either variable has fewer than 2 levels, or Fisher's test
            is requested for a table larger than 2x2.
    """
    a = as_category(cast("pd.Series", frame[rows]))
    b = as_category(cast("pd.Series", frame[columns]))
    data = pd.DataFrame({rows: a, columns: b}).dropna()
    table = pd.crosstab(data[rows], data[columns])
    table = table.loc[natural_order(table.index.tolist()), natural_order(table.columns.tolist())]
    if table.shape[0] < 2 or table.shape[1] < 2:
        raise ValueError(f"need at least 2 levels in each variable; table is {table.shape}")
    chi2, p_chi2, dof, expected_arr = cast(
        "tuple[float, float, int, np.ndarray]", stats.chi2_contingency(table)
    )
    expected = pd.DataFrame(expected_arr, index=table.index, columns=table.columns)
    is_2x2 = table.shape == (2, 2)
    low = int((expected_arr < 5).sum())
    advisory: list[str] = []
    if method == "auto":
        if is_2x2 and low:
            chosen, reason = "fisher", f"{low} expected count(s) below 5 in a 2x2 table"
        else:
            chosen, reason = (
                "chi2",
                "expected counts are large enough"
                if not low
                else (f"{low} expected count(s) below 5; Fisher's exact test needs a 2x2 table"),
            )
        reason = f"chosen automatically: {reason}"
    else:
        chosen, reason = method, "chosen by the user"
    if chosen == "fisher" and not is_2x2:
        raise ValueError("Fisher's exact test here needs a 2x2 table; use chi2 or merge levels")
    if chosen == "chi2" and low:
        advisory.append(
            f"{low} expected count(s) below 5: the chi-square approximation may be unreliable"
            + ("; Fisher's exact test is exact" if is_2x2 else "; consider merging sparse levels")
        )
    n = int(table.to_numpy().sum())
    r, c = table.shape
    v = math.sqrt((chi2 / n) / max(1, min(r - 1, c - 1))) if n else math.nan
    odds: float | None = None
    odds_ci: tuple[float, float] | None = None
    if is_2x2:
        t22 = Table2x2(table.to_numpy(), shift_zeros=True)
        odds = float(cast("float", t22.oddsratio))
        lo, hi = t22.oddsratio_confint()
        odds_ci = (float(lo), float(hi))
    if chosen == "fisher":
        _, p = cast("tuple[float, float]", stats.fisher_exact(table.to_numpy()))
        return Contingency(
            "fisher",
            "Fisher's exact test",
            table,
            expected,
            None,
            None,
            float(p),
            v,
            odds,
            odds_ci,
            reason,
            advisory,
        )
    test_name = "chi-square test" + (" (Yates continuity correction)" if is_2x2 else "")
    return Contingency(
        "chi2",
        test_name,
        table,
        expected,
        float(chi2),
        int(dof),
        float(p_chi2),
        v,
        odds,
        odds_ci,
        reason,
        advisory,
    )


# ----------------------------------------------------------------------- describe


def describe_table(frame: pd.DataFrame, max_levels: int = 12) -> pd.DataFrame:
    """One row per column: type, missing values, and a summary.

    Numeric columns get mean, SD, median, IQR, range and the sample skewness
    (scipy ``skew`` with ``bias=False``, from 8 values on). Categorical columns with
    at most *max_levels* levels list their counts; columns with more distinct text
    values are reported as identifier-like, without listing values. Numeric id
    columns (``Pat-Nr``, ``rownames``) are named as identifiers, and a numeric
    column with text next to its numbers (``<5``) lists that text instead of a
    mean that would leave it out.
    """
    rows: list[dict[str, object]] = []
    for col in frame.columns:
        series = cast("pd.Series", frame[col])
        n_missing = int(series.isna().sum())
        values = cast("pd.Series", pd.to_numeric(series, errors="coerce"))
        is_numeric = values.notna().sum() > 0 and values.notna().sum() >= 0.9 * series.notna().sum()
        row: dict[str, object] = {
            "column": str(col),
            "n": int(series.notna().sum()),
            "missing": n_missing,
            "missing_pct": 100 * n_missing / len(series) if len(series) else 0.0,
            "unique": int(series.nunique(dropna=True)),
        }
        text_values = cast("pd.Series", series[values.isna() & series.notna()])
        if series.notna().sum() == 0:
            row.update({"type": "empty (no values)", "levels": ""})
        elif is_numeric and looks_like_id(frame, str(col)):
            row.update({"type": "identifier (numeric codes)", "levels": ""})
        elif is_numeric and len(text_values):
            # '<5' or '>90' next to numbers: a mean of the rest would be wrong.
            shown = "; ".join(
                f"{k}: {int(n)}" for k, n in text_values.value_counts().head(5).items()
            )
            row.update({"type": "numbers with text values", "levels": shown})
        elif is_numeric:
            v = values.dropna()
            row.update(
                {
                    "type": "numeric",
                    "mean": float(cast("float", v.mean())),
                    "sd": float(cast("float", v.std())),
                    "median": float(cast("float", v.median())),
                    "q1": float(v.quantile(0.25)),
                    "q3": float(v.quantile(0.75)),
                    "min": float(cast("float", v.min())),
                    "max": float(cast("float", v.max())),
                    "skewness": (
                        float(stats.skew(v.to_numpy(dtype=float), bias=False))
                        if len(v) >= _MIN_N_SKEW
                        else None
                    ),
                    "levels": "",
                }
            )
            if row["unique"] == 2:
                row["type"] = "binary (numeric)"
            elif int(cast("int", row["unique"])) <= 10:
                row["type"] = "numeric (few values, possibly ordinal)"
        else:
            unique = int(cast("int", row["unique"]))
            if unique <= max_levels:
                counts = as_category(series).value_counts()
                levels = "; ".join(f"{k}: {int(cnt)}" for k, cnt in counts.items())
                row.update({"type": "categorical", "levels": levels})
            else:
                row.update(
                    {"type": "text / identifier-like", "levels": f"{unique} distinct values"}
                )
        rows.append(row)
    return pd.DataFrame(rows)


def describe_by_group(
    parts: Sequence[tuple[str, pd.DataFrame]], max_levels: int = 12
) -> pd.DataFrame:
    """:func:`describe_table` for each ``(group label, rows)``, stacked.

    A ``group`` column comes first: per group n, missing values and the same
    summaries (pandas).
    """
    tables: list[pd.DataFrame] = []
    for label, part in parts:
        table = describe_table(part, max_levels) if len(part) else pd.DataFrame()
        table.insert(0, "group", label)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)
