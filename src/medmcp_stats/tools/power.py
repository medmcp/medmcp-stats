"""Tool: sample size or power when planning a study."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

from medmcp_stats.engine.data import output_file
from medmcp_stats.engine.power import (
    DESIGN_NAMES,
    EFFECT_NAMES,
    LIBRARY,
    Design,
    Sided,
    effect_size_for,
    plot_power_curve,
    solve,
)
from medmcp_stats.tools._common import num, sidecars

POST_HOC = (
    "Power is for planning. Never compute 'observed' or post-hoc power from the "
    "effect a finished study found in its own data: it is a re-expression of that "
    "study's p-value and adds nothing. If the effect size came from the data being "
    "analysed, say so and offer the confidence interval of the effect instead."
)


class PowerAnalysisResult(TypedDict):
    """A sample size or power, with every input it rests on.

    Attributes:
        design: The planned test.
        solved_for: ``n`` (sample size from the target power) or ``power``.
        effect_size: The standardised effect size used, with its name.
        alpha: Significance level.
        sided: ``two-sided`` or ``one-sided``.
        power: Power reached with the whole-number sample size.
        n_per_group: Participants per group (pairs for a paired design).
        n_total: Total participants (pairs for a paired design).
        n_exact: The solver's fractional sample size before rounding up.
        library: The library function that computed the numbers.
        report_sentence: A sample-size sentence for a protocol or methods section.
        figure_path: Power curve (PNG) when output_dir was given.
        files: The power curve as PNG, SVG and PDF (empty without output_dir).
        sidecar_paths: The ``.json`` sidecar of the power curve (empty without
            output_dir).
        notes: How the effect size was obtained and other caveats.
        _render: Mandatory display instructions for this result.
    """

    design: str
    solved_for: str
    effect_size: dict[str, object]
    alpha: float
    sided: str
    power: float | None
    n_per_group: list[int]
    n_total: int
    n_exact: float | None
    library: str
    report_sentence: str
    figure_path: str | None
    files: dict[str, str]
    sidecar_paths: list[str]
    notes: list[str]
    _render: str


def power_analysis(
    design: Design,
    effect_size: float | None = None,
    proportions: list[float] | None = None,
    power: float | None = None,
    n: int | None = None,
    alpha: float = 0.05,
    sided: Sided = "two-sided",
    ratio: float = 1.0,
    k_groups: int = 2,
    output_dir: Path | None = None,
) -> PowerAnalysisResult:
    """Sample size for a planned study, or the power of a planned sample size.

    Use this when planning: "how many patients do I need", "what power do 40 per
    group give". Designs: ``two_sample_t`` (two independent groups, mean of a
    numeric outcome), ``paired_t`` (same patients twice), ``anova`` (k groups),
    ``two_proportions`` (e.g. response rate 30% vs 15%), ``correlation``.

    The effect must come from outside the study being planned (prior literature, a
    pilot, the minimal clinically important difference). Give Cohen's d directly as
    ``effect_size`` (d_z for paired, f for ANOVA, r for correlation), taken from a
    pilot study or the literature; the tool does not convert a mean difference and
    SD into d. For two proportions give ``proportions=[p1, p2]``. Leave ``n``
    empty to get the sample size for ``power`` (default 0.8); give ``n`` (group 1,
    pairs, per group for ANOVA, or participants) instead to get the power.

    Do NOT use this for "observed" or post-hoc power of a finished study from the
    effect it found: that is a restatement of its p-value. Refuse and offer the
    effect's confidence interval instead.

    Computed by statsmodels (TTestIndPower, TTestPower, FTestAnovaPower,
    NormalIndPower with proportion_effectsize) and pingouin (power_corr). Not
    available: dropout or cluster inflation, non-inferiority, survival / log-rank
    and rank-test (Mann-Whitney) sample sizes, since no maintained library here
    provides them.

    Args:
        design: ``two_sample_t``, ``paired_t``, ``anova``, ``two_proportions`` or
            ``correlation``.
        effect_size: Standardised effect given directly (Cohen's d, d_z, f or r).
        proportions: Expected proportions in the two groups, e.g. ``[0.30, 0.15]``.
        power: Target power to solve for n (default 0.8 when ``n`` is empty).
        n: Planned size: group 1, pairs, per group (ANOVA) or participants.
        alpha: Significance level (default 0.05).
        sided: ``two-sided`` (default) or ``one-sided``.
        ratio: Size of group 2 relative to group 1 (two-group designs).
        k_groups: Number of groups (ANOVA).
        output_dir: A folder for a power curve, used as is (``power_<design>``
            with a ``.json`` sidecar); leave empty for none. The convention's
            folder is ``<workspace>/results/medmcp/stats/``.

    Returns:
        A :class:`PowerAnalysisResult`.
    """
    if n is None and power is None:
        power = 0.8
    es, notes = effect_size_for(
        design,
        effect_size=effect_size,
        proportions=proportions,
    )
    res = solve(
        design,
        effect_size=es,
        alpha=alpha,
        power=power,
        n=n,
        sided=sided,
        ratio=ratio,
        k_groups=k_groups,
    )
    notes = notes + res.notes
    unit = "pairs" if design == "paired_t" else "participants"
    if len(res.n_per_group) > 1:
        sizes = (
            f"{res.n_per_group[0]} per group"
            if len(set(res.n_per_group)) == 1
            else " and ".join(str(v) for v in res.n_per_group) + " in the two groups"
        )
        n_text = f"{sizes} ({res.n_total} in total)"
    else:
        n_text = f"{res.n_total} {unit}"
    effect_name = EFFECT_NAMES[design].split(" (")[0]
    groups_text = f" with {k_groups} groups" if design == "anova" else ""
    sentence = (
        f"A sample size of {n_text} gives {res.power:.0%} power to detect "
        f"{effect_name} = {es:.2f} with a {res.sided} {DESIGN_NAMES[design]}{groups_text} "
        f"at α = {alpha} (computed with {LIBRARY[design]})."
    )
    figure: str | None = None
    files: dict[str, str] = {}
    sidecar_paths: list[str] = []
    # The curve is drawn only on request: no output_dir, no file (as before the
    # file convention; the default place would otherwise write on every call).
    if output_dir is not None:
        stem = output_file(output_dir, None, f"power_{design}", "")
        files = plot_power_curve(res, stem, ratio=ratio, k_groups=k_groups)
        figure = files["png"]
        sidecar_paths = sidecars(
            [figure],
            tool="power_analysis",
            sources=[],
            parameters={
                "design": design,
                "effect_size": es,
                "proportions": proportions,
                "power": power,
                "n": n,
                "alpha": alpha,
                "sided": sided,
                "ratio": ratio,
                "k_groups": k_groups if design == "anova" else None,
            },
        )
    return PowerAnalysisResult(
        design=DESIGN_NAMES[design],
        solved_for=res.solved_for,
        effect_size={"name": EFFECT_NAMES[design], "value": num(es, 4)},
        alpha=alpha,
        sided=res.sided,
        power=num(res.power, 4),
        n_per_group=res.n_per_group,
        n_total=res.n_total,
        n_exact=num(res.n_exact, 2),
        library=LIBRARY[design],
        report_sentence=sentence,
        figure_path=figure,
        files=files,
        sidecar_paths=sidecar_paths,
        notes=notes,
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            + (
                f"Give the sample size first: {n_text}, rounded up to whole {unit}; "
                f"then the power it reaches ({res.power:.1%}). "
                if res.solved_for == "n"
                else f"Give the power first ({res.power:.1%}) for {n_text}. "
            )
            + "List every input: design, effect size with its name, alpha, sidedness, "
            "allocation ratio. Relay every note. Say where the effect size should come "
            "from (literature, pilot, minimal clinically important difference), and "
            "that the numbers do not allow for dropout. Offer the report_sentence as a "
            "draft. If figure_path is set, give it.\n" + POST_HOC + "\n"
            "NEXT ACTION: offer the calculation for a different effect size or power."
        ),
    )
