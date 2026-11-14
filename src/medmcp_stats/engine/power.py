"""Sample size and power for planning a study.

Every number comes from a library: ``statsmodels.stats.power`` (``TTestIndPower``,
``TTestPower``, ``FTestAnovaPower``, ``NormalIndPower``) with
``statsmodels.stats.proportion.proportion_effectsize`` for two proportions, and
``pingouin.power_corr`` for a correlation. The engine only picks the solver, rounds
the solved sample size up to whole participants, and asks the same solver for the
power actually reached with that whole number.

Not offered: corrections for dropout or clustering, non-inferiority margins,
survival (log-rank) sample sizes and the Wilcoxon / Mann-Whitney case; none of
the libraries above provides them with this interface, and they are not coded by
hand here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pingouin as pg
from statsmodels.stats.power import FTestAnovaPower, NormalIndPower, TTestIndPower, TTestPower
from statsmodels.stats.proportion import proportion_effectsize

from medmcp_stats.engine.reporting import save_tight
from medmcp_stats.engine.style import INK, OKABE_ITO, Style, figure_context

Design = Literal["two_sample_t", "paired_t", "anova", "two_proportions", "correlation"]
Sided = Literal["two-sided", "one-sided"]

DESIGN_NAMES: dict[str, str] = {
    "two_sample_t": "two-sample t-test",
    "paired_t": "paired t-test",
    "anova": "one-way ANOVA",
    "two_proportions": "comparison of two proportions (normal approximation, arcsine "
    "effect size h)",
    "correlation": "test of a Pearson correlation",
}
EFFECT_NAMES: dict[str, str] = {
    "two_sample_t": "Cohen's d",
    "paired_t": "Cohen's d_z (mean difference / SD of the differences)",
    "anova": "Cohen's f",
    "two_proportions": "Cohen's h",
    "correlation": "Pearson r",
}
# statsmodels' stubs type ``ratio`` as int and the solver result as a union.
_TTestIndPower: Any = TTestIndPower()
_TTestPower: Any = TTestPower()
_FTestAnovaPower: Any = FTestAnovaPower()
_NormalIndPower: Any = NormalIndPower()
_power_corr: Any = pg.power_corr

LIBRARY: dict[str, str] = {
    "two_sample_t": "statsmodels TTestIndPower",
    "paired_t": "statsmodels TTestPower",
    "anova": "statsmodels FTestAnovaPower",
    "two_proportions": "statsmodels NormalIndPower with proportion_effectsize",
    "correlation": "pingouin power_corr",
}


@dataclass
class PowerResult:
    """A solved sample size or power, with what it rests on."""

    design: str
    solved_for: Literal["n", "power"]
    effect_size: float
    alpha: float
    sided: str
    power: float  # reached with the whole-number sample size
    n_per_group: list[int]
    n_total: int
    n_exact: float | None  # the solver's fractional n before rounding up
    notes: list[str] = field(default_factory=lambda: [])


def effect_size_for(
    design: Design,
    *,
    effect_size: float | None,
    mean_difference: float | None,
    sd: float | None,
    proportions: list[float] | None,
) -> tuple[float, list[str]]:
    """The standardised effect size the solver needs, and how it was obtained."""
    notes: list[str] = []
    if design == "two_proportions":
        if proportions is None or len(proportions) != 2:
            raise ValueError("two_proportions needs proportions=[p1, p2], e.g. [0.30, 0.15]")
        p1, p2 = proportions
        if not (0 < p1 < 1 and 0 < p2 < 1) or p1 == p2:
            raise ValueError("proportions must be two different values between 0 and 1")
        h = float(proportion_effectsize(p1, p2))
        notes.append(f"Cohen's h = {h:.3f} for {p1} vs {p2} (statsmodels proportion_effectsize).")
        return abs(h), notes
    if mean_difference is not None or sd is not None:
        if design not in ("two_sample_t", "paired_t"):
            raise ValueError("mean_difference and sd apply to the t-test designs only")
        if mean_difference is None or sd is None or sd <= 0:
            raise ValueError("give both mean_difference and a positive sd")
        if effect_size is not None:
            raise ValueError("give either effect_size or mean_difference with sd")
        # The design parameter itself: d is defined as the difference in SD units.
        d = abs(mean_difference) / sd
        what = "SD of the paired differences" if design == "paired_t" else "common SD"
        notes.append(f"{EFFECT_NAMES[design]} = {mean_difference} / {sd} ({what}) = {d:.3f}.")
        return d, notes
    if effect_size is None:
        raise ValueError(f"give the expected effect size ({EFFECT_NAMES[design]})")
    if design == "correlation" and not 0 < abs(effect_size) < 1:
        raise ValueError("a correlation effect size must lie strictly between -1 and 1")
    if effect_size == 0:
        raise ValueError("an effect size of 0 cannot be detected; give the smallest relevant one")
    return abs(effect_size), notes


def _power_at(
    design: Design, es: float, n1: float, alpha: float, sided: Sided, ratio: float, k: int
) -> float:
    """Power for group-1 size ``n1`` (pairs, total n for ANOVA, n for correlation)."""
    alt = "two-sided" if sided == "two-sided" else "larger"
    if design == "two_sample_t":
        return float(_TTestIndPower.power(es, nobs1=n1, alpha=alpha, ratio=ratio, alternative=alt))
    if design == "paired_t":
        return float(_TTestPower.power(es, nobs=n1, alpha=alpha, alternative=alt))
    if design == "anova":
        return float(_FTestAnovaPower.power(es, nobs=n1, alpha=alpha, k_groups=k))
    if design == "two_proportions":
        return float(_NormalIndPower.power(es, nobs1=n1, alpha=alpha, ratio=ratio, alternative=alt))
    return float(
        _power_corr(
            r=es,
            n=n1,
            alpha=alpha,
            alternative="two-sided" if sided == "two-sided" else "greater",
        )
    )


def _solve_n(
    design: Design, es: float, power: float, alpha: float, sided: Sided, ratio: float, k: int
) -> float:
    alt = "two-sided" if sided == "two-sided" else "larger"
    if design == "two_sample_t":
        return float(
            _TTestIndPower.solve_power(
                es, nobs1=None, alpha=alpha, power=power, ratio=ratio, alternative=alt
            )
        )
    if design == "paired_t":
        return float(
            _TTestPower.solve_power(es, nobs=None, alpha=alpha, power=power, alternative=alt)
        )
    if design == "anova":
        return float(
            _FTestAnovaPower.solve_power(es, nobs=None, alpha=alpha, power=power, k_groups=k)
        )
    if design == "two_proportions":
        return float(
            _NormalIndPower.solve_power(
                es, nobs1=None, alpha=alpha, power=power, ratio=ratio, alternative=alt
            )
        )
    return float(
        _power_corr(
            r=es,
            power=power,
            alpha=alpha,
            alternative="two-sided" if sided == "two-sided" else "greater",
        )
    )


def _groups(design: Design, n1: int, ratio: float, k: int) -> tuple[list[int], int]:
    """Per-group sizes and total for ``n1`` (group 1, pairs, per group, or participants)."""
    if design in ("two_sample_t", "two_proportions"):
        sizes = [n1, math.ceil(n1 * ratio - 1e-9)]
    elif design == "anova":
        sizes = [n1] * k
    else:
        sizes = [n1]  # pairs, or participants for a correlation
    return sizes, sum(sizes)


def _solver_n(design: Design, n1: float, k: int) -> float:
    """The ``nobs`` the solver expects: total n for ANOVA, else ``n1``."""
    return n1 * k if design == "anova" else n1


def solve(
    design: Design,
    *,
    effect_size: float,
    alpha: float = 0.05,
    power: float | None = None,
    n: int | None = None,
    sided: Sided = "two-sided",
    ratio: float = 1.0,
    k_groups: int = 2,
) -> PowerResult:
    """Solve for the sample size (``power`` given) or the power (``n`` given).

    ``n`` is the size of the first group for two groups, the number of pairs for a
    paired design, the per-group size for ANOVA and the number of participants for
    a correlation.
    """
    if (power is None) == (n is None):
        raise ValueError("give either power (to solve for n) or n (to solve for power)")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between 0 and 1")
    if ratio <= 0:
        raise ValueError("ratio (group 2 size / group 1 size) must be positive")
    if design == "anova" and k_groups < 2:
        raise ValueError("ANOVA needs k_groups >= 2")
    notes: list[str] = []
    if design == "anova" and sided == "one-sided":
        notes.append("The F-test has no direction; the ANOVA calculation is two-sided.")
        sided = "two-sided"
    exact: float | None = None
    if power is not None:
        if not 0 < power < 1:
            raise ValueError("power must lie between 0 and 1, e.g. 0.8")
        exact = _solve_n(design, effect_size, power, alpha, sided, ratio, k_groups)
        per_unit = exact / k_groups if design == "anova" else exact
        n1 = math.ceil(per_unit - 1e-9)
        solved_for: Literal["n", "power"] = "n"
    else:
        assert n is not None
        if n < 2:
            raise ValueError("n must be at least 2")
        n1 = n
        solved_for = "power"
    sizes, total = _groups(design, n1, ratio, k_groups)
    reached = _power_at(
        design, effect_size, _solver_n(design, n1, k_groups), alpha, sided, ratio, k_groups
    )
    return PowerResult(
        design=design,
        solved_for=solved_for,
        effect_size=effect_size,
        alpha=alpha,
        sided=sided,
        power=reached,
        n_per_group=sizes,
        n_total=total,
        n_exact=exact,
        notes=notes,
    )


def plot_power_curve(
    res: PowerResult, stem: Path, *, ratio: float = 1.0, k_groups: int = 2
) -> dict[str, str]:
    """Power against total sample size, each point from the same library solver."""
    design = cast("Design", res.design)
    sided = cast("Sided", res.sided)
    top = max(int(res.n_per_group[0] * 2.2), 10)
    grid = sorted({int(v) for v in np.linspace(3 if design == "correlation" else 2, top, 60)})
    xs: list[float] = []
    ys: list[float] = []
    for n1 in grid:
        solver_n = _solver_n(design, n1, k_groups)
        if design == "anova" and solver_n <= k_groups:
            continue
        ys.append(_power_at(design, res.effect_size, solver_n, res.alpha, sided, ratio, k_groups))
        xs.append(_groups(design, n1, ratio, k_groups)[1])
    style = Style(width="single")
    with figure_context(style):
        fig, ax = plt.subplots(figsize=style.size_inches())
        ax.plot(xs, ys, color=OKABE_ITO[0], linewidth=1.4)
        ax.axhline(res.power, color=INK, linewidth=0.7, linestyle=":")
        ax.axvline(res.n_total, color=INK, linewidth=0.7, linestyle="--")
        ax.plot([res.n_total], [res.power], "o", color=OKABE_ITO[3], markersize=4)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Number of pairs" if design == "paired_t" else "Total sample size")
        ax.set_ylabel("Power")
        ax.set_title(
            f"{EFFECT_NAMES[design].split(' (')[0]} = {res.effect_size:.2f}, α = {res.alpha}"
        )
        fig.tight_layout()
        files = save_tight(fig, stem, style)
        plt.close(fig)
    return files
