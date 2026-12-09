"""Tool: agreement between raters or methods (kappa, Bland-Altman)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypedDict, cast

import pandas as pd

from medmcp_stats.engine.agreement import (
    LANDIS_KOCH,
    LANDIS_KOCH_SOURCE,
    KappaRow,
    Weighting,
    bland_altman,
    category_order,
    cohen,
    crosstab,
    fleiss,
    landis_koch,
    percent_agreement,
    ratings_table,
)
from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    num,
    p_text,
    questions,
    records,
    sidecars,
    table_notes,
    write_csv,
)

NOT_OFFERED = (
    "The intraclass correlation (ICC) is the separate tool intraclass_correlation. "
    "Not offered because no maintained library in this stack provides it: Lin's "
    "concordance correlation "
    "coefficient, Krippendorff's alpha, Gwet's AC1, a weighted (ordinal) kappa for "
    "three or more raters, an analytic CI for Fleiss' kappa (a bootstrap CI is given), "
    "and the within-subject coefficient of variation / repeatability coefficient."
)


class AgreementResult(TypedDict):
    """Agreement between two or more raters, or two measurement methods.

    Attributes:
        scale: nominal, ordinal or continuous.
        raters: The rater (or method) columns, in order.
        n_subjects: Subjects rated by every rater (rows used).
        n_dropped: Subjects left out because a rating was missing.
        primary: The headline statistic (kappa with its weighting, CI and p; or
            the Bland-Altman bias), named and with its method.
        statistics: Every statistic computed (for ordinal ratings unweighted,
            linear and quadratic kappa), each with its method.
        percent_agreement: Subjects with identical ratings from all raters as a
            count (agreed / of), percentage and Wilson 95% CI (categorical only).
        crosstab: Rater 1 (rows) against rater 2 (columns), two raters only.
        bland_altman: Bias and 95% limits of agreement with their 95% CIs and the
            Shapiro-Wilk p of the differences (continuous only).
        interpretation: Landis & Koch band of the primary kappa, the band table
            and its source (categorical only).
        figures: Figure name -> PNG path.
        files: Every written file.
        statistics_path: The statistics as CSV.
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        caption: Draft legend or methods sentence.
        report_sentence: A results sentence for a manuscript.
        notes: How ratings were coded, rows left out, and caveats.
        not_offered: What this tool does not compute, and why.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    scale: str
    raters: list[str]
    n_subjects: int
    n_dropped: int
    primary: dict[str, object]
    statistics: list[dict[str, object]]
    percent_agreement: dict[str, object] | None
    crosstab: list[dict[str, object]] | None
    bland_altman: dict[str, object] | None
    interpretation: dict[str, object] | None
    figures: dict[str, str]
    files: dict[str, str]
    statistics_path: str
    sidecar_paths: list[str]
    caption: str
    report_sentence: str
    notes: list[str]
    not_offered: str
    table_notes: list[str]
    questions: list[str]
    _render: str


def _kappa_dict(row: KappaRow) -> dict[str, object]:
    return {
        "statistic": row.statistic,
        "weighting": row.weighting,
        "estimate": num(row.estimate, 4),
        "ci_low": num(row.ci_low, 4),
        "ci_high": num(row.ci_high, 4),
        "se": num(row.se, 4),
        "p_value": num(row.p_value, 6),
        "p_text": p_text(row.p_value) if row.p_value is not None else None,
        "method": row.method,
    }


def _ci_text(low: float | None, high: float | None) -> str:
    return f" (95% CI {low:.2f} to {high:.2f})" if low is not None and high is not None else ""


@refuses_overwriting_inputs("table_path")
def agreement(
    table_path: Path,
    scale: Literal["nominal", "ordinal", "continuous"],
    raters: list[str] | None = None,
    value: str | None = None,
    rater_column: str | None = None,
    subject: str | None = None,
    order: list[str] | None = None,
    weighting: Literal["linear", "quadratic"] = "quadratic",
    percentage: bool = False,
    n_bootstrap: int = 2000,
    seed: int = 42,
    where: list[str] | None = None,
    sheet: str | None = None,
    title: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> AgreementResult:
    """Inter- or intra-rater agreement, or agreement of two measurement methods.

    Use this for "how well do the readers agree", "inter-observer agreement of the
    grading", "kappa between radiologists", "does the new method agree with the
    reference volume", "Bland-Altman of reader 1 vs reader 2". Intra-rater
    (repeatability) agreement is the same call with the two reading sessions as
    the two raters.

    Layout: wide, one row per subject with one column per rater (pass
    ``raters=["reader_1", "reader_2"]``), or long, one row per rating (pass
    ``value``, ``rater_column`` and ``subject``). Subjects missing any rater's
    rating are left out and counted. ``where`` filters rows first.

    ``scale`` decides the statistic:

    - ``nominal`` (unordered categories, e.g. lesion type): Cohen's kappa
      (unweighted) for two raters, Fleiss' kappa for three or more.
    - ``ordinal`` (ordered grades, e.g. Pfirrmann, Fazekas, Likert): for two raters
      weighted Cohen's kappa with the pre-specified ``weighting`` (quadratic by
      default; linear on request) as the primary statistic, and the unweighted and
      other weighted kappa alongside. Weights use the category positions in
      ``order`` (equal spacing); text grades need ``order`` (lowest first). Three or
      more raters get Fleiss' kappa, which ignores the order.
    - ``continuous`` (volumes, diameters): Bland-Altman bias and 95% limits of
      agreement with their 95% CIs, and the plot. Two methods only. Set
      ``percentage=True`` when the differences grow with the size of the
      measurement (differences as % of the pair mean).

    Every number comes from a library: scikit-learn ``cohen_kappa_score``;
    statsmodels ``cohens_kappa`` (SE, asymptotic CI, z-test of kappa = 0),
    ``fleiss_kappa`` + ``aggregate_raters`` and Wilson intervals; scipy
    ``bootstrap`` (BCa CI of Fleiss' kappa) and ``shapiro``; pingouin
    ``plot_blandaltman`` (bias, limits and their CIs). For an ICC (reliability of
    continuous ratings, any number of raters) use ``intraclass_correlation``. Lin's concordance
    correlation coefficient, Krippendorff's alpha, Gwet's AC1, weighted
    multi-rater kappa and the within-subject CV are not offered: no maintained
    library in this stack provides them.

    Args:
        table_path: Absolute path to the table.
        scale: ``nominal``, ``ordinal`` or ``continuous``.
        raters: Rater (or method/session) columns, wide layout.
        value: Rating column, long layout.
        rater_column: Column naming the rater, long layout.
        subject: Subject (patient, case) id column, long layout.
        order: Category order, lowest first (needed for ordinal text grades).
        weighting: Primary weighting for ordinal two-rater kappa.
        percentage: Bland-Altman differences as % of the pair mean.
        n_bootstrap: Bootstrap resamples for the Fleiss' kappa CI (default 2000).
        seed: Seed of the bootstrap (reported).
        where: Row filters, e.g. ``["cohort == test"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        title: Figure title.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``agreement_<rater>_vs_<rater>``); each table and figure adds its part
            (``_statistics.csv``, ``_bland_altman`` …).

    Returns:
        An :class:`AgreementResult`.
    """
    if n_bootstrap < 200:
        raise ValueError("n_bootstrap must be at least 200 for a stable interval")
    if percentage and scale != "continuous":
        raise ValueError("percentage applies to continuous measurements (Bland-Altman)")
    frame = load(table_path, sheet, where)
    data = ratings_table(
        frame, raters=raters, value=value, rater_column=rater_column, subject=subject
    )
    notes = list(data.notes)
    wide = data.wide
    names = data.raters
    k = len(names)
    stem = output_file(output_dir, filename, f"agreement_{'_vs_'.join(names[:3])}", "")
    files: dict[str, str] = {}
    figures: dict[str, str] = {}
    pct_out: dict[str, object] | None = None
    xt_out: list[dict[str, object]] | None = None
    ba_out: dict[str, object] | None = None
    interp: dict[str, object] | None = None

    if scale == "continuous":
        if k != 2:
            raise ValueError(
                f"Bland-Altman compares two methods; got {k} ({names}). Choose two, or for "
                "reliability among several raters on a continuous scale use "
                "intraclass_correlation."
            )
        a = cast("pd.Series", pd.to_numeric(wide[names[0]], errors="coerce")).rename(names[0])
        b = cast("pd.Series", pd.to_numeric(wide[names[1]], errors="coerce")).rename(names[1])
        bad = int((a.isna() | b.isna()).sum())
        if bad:
            notes.append(f"{bad} subjects left out: a rating is not a number.")
            keep = a.notna() & b.notna()
            a, b = a[keep], b[keep]
        n = len(a)
        if n < 3:
            raise ValueError("Bland-Altman needs at least 3 subjects with both measurements")
        ba = bland_altman(
            cast("pd.Series", a),
            cast("pd.Series", b),
            stem.with_name(f"{stem.name}_bland_altman"),
            percentage=percentage,
            title=title,
        )
        figures["bland_altman"] = ba.files["png"]
        files.update({f"bland_altman_{fmt}": p for fmt, p in ba.files.items()})
        unit = " %" if percentage else ""
        diff_name = f"{names[0]} − {names[1]}" + (" (% of pair mean)" if percentage else "")
        ba_out = {
            "difference": diff_name,
            "bias": num(ba.bias, 4),
            "bias_ci": [num(ba.bias_ci[0], 4), num(ba.bias_ci[1], 4)],
            "loa_lower": num(ba.loa_lower, 4),
            "loa_lower_ci": [num(ba.loa_lower_ci[0], 4), num(ba.loa_lower_ci[1], 4)],
            "loa_upper": num(ba.loa_upper, 4),
            "loa_upper_ci": [num(ba.loa_upper_ci[0], 4), num(ba.loa_upper_ci[1], 4)],
            "shapiro_p_differences": num(ba.shapiro_p, 4),
            "method": (
                "pingouin.plot_blandaltman: bias = mean difference, limits = bias ± 1.96 SD "
                "of the differences, 95% CIs from the t distribution (Bland & Altman 1986)"
            ),
        }
        if ba.shapiro_p is not None and ba.shapiro_p < 0.05:
            notes.append(
                "The differences are not normally distributed (Shapiro-Wilk "
                f"{p_text(ba.shapiro_p)}); "
                "the 95% limits of agreement may not hold 95% of differences. Consider "
                "percentage=True if the spread grows with the mean."
            )
        primary: dict[str, object] = {
            "statistic": "Bland-Altman bias",
            "estimate": ba_out["bias"],
            "ci_low": ba_out["bias_ci"][0],  # type: ignore[index]
            "ci_high": ba_out["bias_ci"][1],  # type: ignore[index]
            "method": ba_out["method"],
        }
        stats_frame = pd.DataFrame(
            [
                ("bias", ba.bias, *ba.bias_ci),
                ("lower limit of agreement", ba.loa_lower, *ba.loa_lower_ci),
                ("upper limit of agreement", ba.loa_upper, *ba.loa_upper_ci),
            ],
            columns=pd.Index(["statistic", "estimate", "ci_low", "ci_high"]),
        )
        stats_frame["difference"] = diff_name
        stats_frame["n"] = n
        statistics = records(stats_frame, 4)
        caption = (
            f"Bland-Altman plot of {names[0]} against {names[1]} (n = {n}): "
            f"{'percentage ' if percentage else ''}difference versus mean of each pair. "
            f"Solid line: bias {ba.bias:.3g}{unit} (95% CI {ba.bias_ci[0]:.3g} to "
            f"{ba.bias_ci[1]:.3g}); dashed lines: 95% limits of agreement "
            f"{ba.loa_lower:.3g} to {ba.loa_upper:.3g}{unit}; shaded bands: their 95% CIs."
        )
        n_subjects = n
        sentence = (
            f"The mean difference {diff_name} was {ba.bias:.3g}{unit} (95% CI "
            f"{ba.bias_ci[0]:.3g} to {ba.bias_ci[1]:.3g}), with 95% limits of agreement "
            f"from {ba.loa_lower:.3g} to {ba.loa_upper:.3g}{unit} (Bland-Altman, n = {n})."
        )
    else:
        order_used = category_order(wide, scale, order)
        notes.append(f"Categories in order: {order_used}.")
        if k == 2:
            weightings: list[Weighting] = (
                [weighting, "unweighted", "linear" if weighting == "quadratic" else "quadratic"]
                if scale == "ordinal"
                else ["unweighted"]
            )
            rows = cohen(wide, order_used, weightings)
            table = crosstab(wide, order_used)
            xt = table.copy()
            xt.index.name = f"{names[0]} \\ {names[1]}"
            xt = xt.reset_index()
            xt_out = records(xt, 0)
            files["crosstab_csv"] = write_csv(xt, stem.with_name(f"{stem.name}_crosstab.csv"))
            if scale == "ordinal" and len(order_used) == 2:
                notes.append("Two categories: weighted and unweighted kappa coincide.")
        else:
            rows = [fleiss(wide, order_used, n_resamples=n_bootstrap, seed=seed)]
            if rows[0].ci_low is None:
                notes.append(
                    "The bootstrap CI of Fleiss' kappa could not be computed (degenerate "
                    "resamples); the sample is too small or nearly all ratings are equal."
                )
            if scale == "ordinal":
                notes.append(
                    "Fleiss' kappa treats the grades as unordered: a one-grade disagreement "
                    "counts like a large one. A weighted multi-rater statistic is not offered."
                )
        head = rows[0]
        if any(r.ci_high is not None and r.ci_high > 1 for r in rows):
            notes.append(
                "An asymptotic CI reaches above 1, the maximum of kappa: with this few "
                "subjects or this high an agreement the normal approximation is poor. "
                "The interval is reported as statsmodels gives it."
            )
        primary = _kappa_dict(head)
        statistics = [_kappa_dict(r) for r in rows]
        stats_frame = pd.DataFrame(statistics)
        pa = percent_agreement(wide, order_used)
        pct_out = {
            "agreed": pa.agreed,
            "of": pa.of,
            "percent": num(100 * pa.agreed / pa.of, 1),
            "ci_low": num(100 * pa.ci_low, 1),
            "ci_high": num(100 * pa.ci_high, 1),
            "method": "all raters identical; Wilson 95% CI (statsmodels proportion_confint)",
        }
        band = landis_koch(head.estimate)
        interp = {
            "band": band,
            "bands": LANDIS_KOCH,
            "source": LANDIS_KOCH_SOURCE,
            "note": (
                "Landis and Koch called their divisions arbitrary: the bands are a "
                "convention, not a test. Report the number and CI; the band is only a "
                "label next to them."
            ),
        }
        if head.ci_low is not None and head.ci_high is not None:
            lo_band, hi_band = landis_koch(head.ci_low), landis_koch(head.ci_high)
            if lo_band != hi_band:
                interp["ci_spans"] = f"{lo_band} to {hi_band}"
        n_subjects = len(wide)
        weight_text = "" if head.weighting == "unweighted" else f" {head.weighting}-weighted"
        caption = (
            f"Inter-rater agreement of {', '.join(names)} on {n_subjects} subjects:"
            f"{weight_text} {head.statistic} {head.estimate:.2f}"
            f"{_ci_text(head.ci_low, head.ci_high)}; complete agreement in "
            f"{pa.agreed}/{pa.of} ({100 * pa.agreed / pa.of:.1f}%)."
        )
        p_part = f", {p_text(head.p_value)}" if head.p_value is not None else ""
        sentence = (
            f"Agreement between {', '.join(names)} was{weight_text} {head.statistic} = "
            f"{head.estimate:.2f}{_ci_text(head.ci_low, head.ci_high)}{p_part} on "
            f"{n_subjects} subjects ('{band}' by Landis & Koch, 1977); all raters agreed "
            f"in {pa.agreed}/{pa.of} ({100 * pa.agreed / pa.of:.1f}%)."
        )

    stats_frame.insert(0, "raters", " vs ".join(names))
    statistics_path = write_csv(stats_frame, stem.with_name(f"{stem.name}_statistics.csv"))
    files["statistics_csv"] = statistics_path
    sidecar_paths = sidecars(
        files.values(),
        tool="agreement",
        sources=[table_path],
        parameters={
            "scale": scale,
            "raters": names,
            "value": value,
            "rater_column": rater_column,
            "subject": subject,
            "order": order,
            "weighting": weighting if scale == "ordinal" else None,
            "percentage": percentage if scale == "continuous" else None,
            "n_bootstrap": n_bootstrap if scale != "continuous" and k > 2 else None,
            "seed": seed if scale != "continuous" and k > 2 else None,
            "where": where,
            "sheet": sheet,
            "title": title,
        },
    )
    return AgreementResult(
        scale=scale,
        raters=names,
        n_subjects=n_subjects,
        n_dropped=data.n_dropped,
        primary=primary,
        statistics=statistics,
        percent_agreement=pct_out,
        crosstab=xt_out,
        bland_altman=ba_out,
        interpretation=interp,
        figures=figures,
        files=files,
        statistics_path=statistics_path,
        sidecar_paths=sidecar_paths,
        caption=caption,
        report_sentence=sentence,
        notes=notes,
        not_offered=NOT_OFFERED,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give the raters compared, n subjects and how many were left out for a "
            "missing rating. Always name the statistic and its weighting (e.g. "
            "'quadratic-weighted Cohen's kappa 0.71, 95% CI 0.62 to 0.80'); give the "
            "CI and how it was obtained (asymptotic for Cohen's kappa; BCa bootstrap "
            "with resamples and seed for Fleiss' kappa). Lead with the primary "
            "statistic; the other weightings are secondary and must never be chosen "
            "after seeing which is highest. If you give the p-value, say it tests "
            "agreement against chance (kappa = 0), which is rarely in doubt and says "
            "nothing about adequate agreement. Give percent agreement as the count "
            "(e.g. 41/50, 82.0%) with its CI and say it ignores chance agreement. "
            "Never call agreement good, poor, substantial or similar without the "
            "number next to it; if you use a band, name it as Landis & Koch (1977), "
            "say the bands are a convention, and mention when the CI spans several "
            "bands (interpretation.ci_spans). For Bland-Altman give the bias with its "
            "CI and the 95% limits of agreement with their CIs, in the measurement's "
            "unit (or % with percentage), and say whether the limits are clinically "
            "acceptable is a clinical judgement the user must make against a "
            "pre-specified threshold; do not judge it yourself. Give each path in "
            "figures. Relay every note. If asked for an ICC, call intraclass_correlation; "
            "for Lin's CCC or Krippendorff's alpha relay not_offered instead of "
            "computing it. Quote "
            "the caption and the report_sentence as drafts.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer agreement in a subgroup (where), or the other "
            "reader pair."
        ),
    )
