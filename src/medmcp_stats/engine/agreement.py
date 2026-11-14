"""Agreement between raters or methods: kappa statistics and Bland-Altman.

Every number comes from a library call:

- Cohen's kappa (two raters; unweighted, linear or quadratic weights):
  ``sklearn.metrics.cohen_kappa_score``. Its standard error, 95% CI and the
  z-test of kappa = 0 come from ``statsmodels.stats.inter_rater.cohens_kappa`` on
  the same contingency table; the two libraries' kappas are checked to agree.
- Fleiss' kappa (three or more raters, nominal): ``statsmodels.stats.inter_rater.
  fleiss_kappa`` on the counts from ``aggregate_raters``. statsmodels gives no
  interval, so the 95% CI is a BCa bootstrap over subjects
  (``scipy.stats.bootstrap``, seed reported).
- Percent agreement: rows on which all raters give the same rating, counted, with
  a Wilson 95% CI (``statsmodels.stats.proportion.proportion_confint``).
- Bland-Altman (two continuous methods): ``pingouin.plot_blandaltman`` draws the
  plot and computes the bias, the 95% limits of agreement and their CIs (Bland &
  Altman 1986); the numbers are read from the lines and bands it draws, since it
  returns only the axes. Normality of the differences: ``scipy.stats.shapiro``.

- Intraclass correlation (continuous ratings, two or more raters): all six forms
  with their 95% CIs from ``pingouin.intraclass_corr``; whether the raters differ
  systematically from ``pingouin.rm_anova``. The form recommended for the design
  follows Koo & Li (2016) and McGraw & Wong (1996); the Koo & Li bands are fixed
  labels, not a computation.

Not offered: Lin's concordance correlation coefficient, Krippendorff's alpha,
Gwet's AC1, a weighted (ordinal) multi-rater kappa and the within-subject
coefficient of variation: none is available from a maintained library in this
stack.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
from matplotlib.axes import Axes
from matplotlib.patches import Rectangle
from scipy.stats import bootstrap, shapiro
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import aggregate_raters, cohens_kappa, fleiss_kappa
from statsmodels.stats.proportion import proportion_confint

from medmcp_stats.engine.data import as_category, natural_order, resolve_column
from medmcp_stats.engine.reporting import save_tight
from medmcp_stats.engine.style import INK, OKABE_ITO, Style, figure_context

Scale = Literal["nominal", "ordinal", "continuous"]
Weighting = Literal["unweighted", "linear", "quadratic"]

# Typed loosely in their stubs.
_bootstrap: Any = bootstrap
_proportion_confint: Any = proportion_confint
_cohens_kappa: Any = cohens_kappa

LANDIS_KOCH_SOURCE = (
    "Landis JR, Koch GG. The measurement of observer agreement for categorical data. "
    "Biometrics 1977;33:159-174"
)
LANDIS_KOCH = (
    "<0 poor, 0.00-0.20 slight, 0.21-0.40 fair, 0.41-0.60 moderate, "
    "0.61-0.80 substantial, 0.81-1.00 almost perfect"
)


def landis_koch(kappa: float) -> str:
    """The Landis & Koch (1977) label of a kappa (a convention, not a test)."""
    if kappa < 0:
        return "poor"
    for upper, label in (
        (0.20, "slight"),
        (0.40, "fair"),
        (0.60, "moderate"),
        (0.80, "substantial"),
    ):
        if kappa <= upper:
            return label
    return "almost perfect"


# --------------------------------------------------------------------- data


@dataclass
class Ratings:
    """One row per subject, one column per rater, complete rows only."""

    wide: pd.DataFrame
    raters: list[str]
    n_dropped: int
    n_before: int
    notes: list[str] = field(default_factory=lambda: [])


def ratings_table(
    frame: pd.DataFrame,
    *,
    raters: list[str] | None,
    value: str | None,
    rater_column: str | None,
    subject: str | None,
) -> Ratings:
    """Bring wide (raters as columns) or long (subject, rater, value) data into wide form."""
    notes: list[str] = []
    if raters:
        if value or rater_column:
            raise ValueError("give either raters (wide layout) or value + rater_column (long)")
        cols = [resolve_column(frame, c) for c in raters]
        if len(set(cols)) != len(cols):
            raise ValueError(f"raters names a column twice: {raters}")
        wide = cast("pd.DataFrame", frame[cols].copy())
    else:
        if not (value and rater_column and subject):
            raise ValueError(
                "give the rater columns (raters=['reader_1', 'reader_2'], one row per "
                "subject), or value, rater_column and subject for a long table"
            )
        v, r, s = (resolve_column(frame, c) for c in (value, rater_column, subject))
        long = cast("pd.DataFrame", frame[[s, r, v]]).dropna(subset=[s, r])
        dup = long.duplicated(subset=[s, r])
        if bool(dup.any()):
            raise ValueError(
                f"{int(dup.sum())} rows repeat a (subject, rater) pair; each rater must rate "
                "each subject once (filter repeated sessions with where)"
            )
        wide = long.pivot(index=s, columns=r, values=v)
        wide.columns = [str(c) for c in wide.columns]
        cols = list(wide.columns)
        notes.append(f"Long table pivoted: {len(cols)} raters from {r}, one row per {s}.")
    if len(cols) < 2:
        raise ValueError("agreement needs at least two raters")
    n_before = len(wide)
    complete = wide.dropna()
    n_dropped = n_before - len(complete)
    if n_dropped:
        notes.append(f"{n_dropped} of {n_before} subjects left out: at least one rating missing.")
    if complete.empty:
        raise ValueError("no subject has a rating from every rater")
    return Ratings(
        wide=complete,
        raters=[str(c) for c in cols],
        n_dropped=n_dropped,
        n_before=n_before,
        notes=notes,
    )


def category_order(wide: pd.DataFrame, scale: Scale, order: list[str] | None) -> list[str]:
    """The ordered categories; ordinal text labels need an explicit order."""
    present = natural_order(
        [v for c in wide.columns for v in as_category(cast("pd.Series", wide[c])).tolist()]
    )
    if order:
        order = [str(x) for x in order]
        unknown = [x for x in present if x not in set(order)]
        if unknown:
            raise ValueError(f"order misses categories in the data: {unknown}; present: {present}")
        return order
    if scale == "ordinal":
        try:
            [float(x) for x in present]
        except ValueError:
            raise ValueError(
                f"ordinal text ratings need their order, e.g. order={present!r} rearranged "
                "from lowest to highest"
            ) from None
    return present


# ------------------------------------------------------------------- kappas


@dataclass
class KappaRow:
    """One kappa with its interval and test."""

    statistic: str
    weighting: str
    estimate: float
    ci_low: float | None
    ci_high: float | None
    se: float | None
    p_value: float | None
    method: str


def _codes(wide: pd.DataFrame, order: list[str]) -> np.ndarray:
    """Ratings as integer positions in ``order`` (subjects x raters)."""
    index = {label: i for i, label in enumerate(order)}
    cols = [as_category(cast("pd.Series", wide[c])).map(index) for c in wide.columns]
    return np.column_stack([c.to_numpy(dtype=int) for c in cols])


def crosstab(wide: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Square table of rater 1 (rows) against rater 2 (columns), every category kept."""
    a, b = (
        pd.Categorical(as_category(cast("pd.Series", wide[c])), categories=order)
        for c in wide.columns[:2]
    )
    table = pd.crosstab(a, b, dropna=False)
    return table.reindex(index=order, columns=order, fill_value=0)


def cohen(wide: pd.DataFrame, order: list[str], weightings: list[Weighting]) -> list[KappaRow]:
    """Cohen's kappa from scikit-learn; SE, CI and p from statsmodels on the same table."""
    if len(order) < 2:
        raise ValueError(f"every rating is {order[0]!r}: kappa is undefined with one category")
    a, b = (as_category(cast("pd.Series", wide[c])).to_numpy() for c in wide.columns[:2])
    table = crosstab(wide, order).to_numpy()
    rows: list[KappaRow] = []
    for w in weightings:
        sk = float(cohen_kappa_score(a, b, labels=order, weights=None if w == "unweighted" else w))
        res = _cohens_kappa(table, wt=None if w == "unweighted" else w)
        if not np.isclose(sk, float(res.kappa), atol=1e-9):
            raise RuntimeError(
                f"scikit-learn ({sk}) and statsmodels ({res.kappa}) disagree on {w} kappa"
            )
        finite = bool(np.isfinite(res.std_kappa))
        rows.append(
            KappaRow(
                statistic="Cohen's kappa",
                weighting=w,
                estimate=sk,
                ci_low=float(res.kappa_low) if finite else None,
                ci_high=float(res.kappa_upp) if finite else None,
                se=float(res.std_kappa) if finite else None,
                p_value=float(res.pvalue_two_sided) if np.isfinite(res.pvalue_two_sided) else None,
                method=(
                    "sklearn.metrics.cohen_kappa_score; asymptotic 95% CI and z-test of "
                    "kappa = 0 from statsmodels.stats.inter_rater.cohens_kappa"
                ),
            )
        )
    return rows


def _fleiss(counts: np.ndarray) -> float:
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(fleiss_kappa(counts, method="fleiss"))


def fleiss(wide: pd.DataFrame, order: list[str], *, n_resamples: int, seed: int) -> KappaRow:
    """Fleiss' kappa from statsmodels; BCa bootstrap CI over subjects (scipy)."""
    if len(order) < 2:
        raise ValueError(f"every rating is {order[0]!r}: kappa is undefined with one category")
    counts, _ = aggregate_raters(_codes(wide, order), n_cat=len(order))
    kappa = _fleiss(counts)

    def stat(idx: np.ndarray) -> float:
        return _fleiss(counts[idx.astype(int)])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = _bootstrap(
            (np.arange(len(counts)),),
            stat,
            n_resamples=n_resamples,
            vectorized=False,
            confidence_level=0.95,
            method="BCa",
            rng=np.random.default_rng(seed),
        )
    low, high = float(res.confidence_interval.low), float(res.confidence_interval.high)
    ok = np.isfinite(low) and np.isfinite(high)
    return KappaRow(
        statistic="Fleiss' kappa",
        weighting="unweighted",
        estimate=kappa,
        ci_low=low if ok else None,
        ci_high=high if ok else None,
        se=None,
        p_value=None,
        method=(
            "statsmodels.stats.inter_rater.fleiss_kappa; 95% CI by BCa bootstrap over "
            f"subjects (scipy.stats.bootstrap, {n_resamples} resamples, seed {seed})"
        ),
    )


@dataclass
class PercentAgreement:
    """Subjects on which every rater gave the same rating."""

    agreed: int
    of: int
    ci_low: float
    ci_high: float


def percent_agreement(wide: pd.DataFrame, order: list[str]) -> PercentAgreement:
    """Count of complete agreement with a Wilson 95% CI (statsmodels)."""
    codes = _codes(wide, order)
    agreed = int((codes == codes[:, :1]).all(axis=1).sum())
    n = len(codes)
    low, high = _proportion_confint(agreed, n, alpha=0.05, method="wilson")
    return PercentAgreement(agreed=agreed, of=n, ci_low=float(low), ci_high=float(high))


# ------------------------------------------------------------- Bland-Altman


@dataclass
class BlandAltman:
    """Bias and 95% limits of agreement with their 95% CIs, as pingouin drew them."""

    bias: float
    bias_ci: tuple[float, float]
    loa_lower: float
    loa_lower_ci: tuple[float, float]
    loa_upper: float
    loa_upper_ci: tuple[float, float]
    percentage: bool
    shapiro_p: float | None
    files: dict[str, str]


def _band(patch: object) -> tuple[float, float]:
    if not isinstance(patch, Rectangle):
        raise RuntimeError("pingouin.plot_blandaltman drew an unexpected CI band")
    y0 = float(patch.get_y())
    return (y0, y0 + float(patch.get_height()))


@dataclass
class Limits:
    """Bias and 95% limits of agreement with their 95% CIs (pingouin)."""

    bias: float
    bias_ci: tuple[float, float]
    loa_lower: float
    loa_lower_ci: tuple[float, float]
    loa_upper: float
    loa_upper_ci: tuple[float, float]


def draw_blandaltman(
    ax: Axes, a: pd.Series, b: pd.Series, *, percentage: bool = False, **scatter: Any
) -> Limits:
    """Draw ``pingouin.plot_blandaltman`` on *ax* and read its numbers from the drawing.

    ``pingouin.plot_blandaltman`` (0.7) returns only the axes; it draws, in this
    order, the zero line, the bias, the upper and the lower limit as horizontal
    lines, then the 95% CI bands of bias, upper and lower limit. Any other layout
    (a changed pingouin) raises instead of guessing. *ax* must be empty.
    """
    pg.plot_blandaltman(
        a,
        b,
        agreement=1.96,
        confidence=0.95,
        annotate=False,
        percentage=percentage,
        ax=ax,
        **scatter,
    )
    ys = [float(cast("Any", line.get_ydata())[0]) for line in ax.get_lines()]
    patches = list(ax.patches)
    if len(ys) != 4 or ys[0] != 0.0 or len(patches) != 3:
        raise RuntimeError(
            "pingouin.plot_blandaltman drew an unexpected layout; its numbers cannot be read"
        )
    bias_ci, upper_ci, lower_ci = (_band(p) for p in patches)
    return Limits(
        bias=ys[1],
        bias_ci=bias_ci,
        loa_lower=ys[3],
        loa_lower_ci=lower_ci,
        loa_upper=ys[2],
        loa_upper_ci=upper_ci,
    )


def limits_of_agreement(a: pd.Series, b: pd.Series, *, percentage: bool = False) -> Limits:
    """Bias and limits from pingouin, drawn on a scratch figure that is discarded."""
    fig, ax = plt.subplots()
    try:
        return draw_blandaltman(ax, a, b, percentage=percentage)
    finally:
        plt.close(fig)


def bland_altman(
    a: pd.Series,
    b: pd.Series,
    stem: Path,
    *,
    percentage: bool = False,
    title: str | None = None,
) -> BlandAltman:
    """The Bland-Altman figure from pingouin, its numbers, and the normality check."""
    style = Style(width="single", height_mm=80.0)
    with figure_context(style):
        fig, ax = plt.subplots(figsize=style.size_inches())
        try:
            lim = draw_blandaltman(
                ax,
                a,
                b,
                percentage=percentage,
                color=OKABE_ITO[0],
                s=12,
                alpha=0.85,
                linewidth=0,
                zorder=3,
            )
        except RuntimeError:
            plt.close(fig)
            raise
        bias, upper, lower = lim.bias, lim.loa_upper, lim.loa_lower
        bias_ci, upper_ci, lower_ci = lim.bias_ci, lim.loa_upper_ci, lim.loa_lower_ci
        for value, label in ((bias, "Bias"), (upper, "+1.96 SD"), (lower, "−1.96 SD")):
            ax.annotate(
                f"{label}: {value:.3g}",
                xy=(1.0, value),
                xycoords=("axes fraction", "data"),
                xytext=(2, 0),
                textcoords="offset points",
                va="center",
                ha="left",
                fontsize=style.font_size - 1.5,
                color=INK,
            )
        if title:
            ax.set_title(title)
        fig.tight_layout()
        files = save_tight(fig, stem, style)
        plt.close(fig)
    shapiro_p: float | None = None
    diff = a.to_numpy(dtype=float) - b.to_numpy(dtype=float)
    if not percentage and len(diff) >= 3 and float(np.ptp(diff)) > 0:
        shapiro_p = float(shapiro(diff).pvalue)
    return BlandAltman(
        bias=bias,
        bias_ci=bias_ci,
        loa_lower=lower,
        loa_lower_ci=lower_ci,
        loa_upper=upper,
        loa_upper_ci=upper_ci,
        percentage=percentage,
        shapiro_p=shapiro_p,
        files=files,
    )


# ---------------------------------------------------------------------- ICC

KOO_LI_SOURCE = (
    "Koo TK, Li MY. A guideline of selecting and reporting intraclass correlation "
    "coefficients for reliability research. J Chiropr Med 2016;15(2):155-163"
)
KOO_LI = "<0.50 poor, 0.50-0.75 moderate, 0.75-0.90 good, >0.90 excellent"


def koo_li(icc: float) -> str:
    """The Koo & Li (2016) label of an ICC.

    Koo & Li (2016) suggest reading reliability as poor below 0.5, moderate from
    0.5 to 0.75, good from 0.75 to 0.9 and excellent above 0.9, preferably applied
    to the 95% CI rather than the point estimate. These are fixed bands from the
    guideline (a convention), not a computed statistic.
    """
    if icc < 0.5:
        return "poor"
    if icc < 0.75:
        return "moderate"
    if icc <= 0.9:
        return "good"
    return "excellent"


IccDesign = Literal["random_raters", "fixed_raters", "repeated_sessions", "different_raters"]
IccDefinition = Literal["absolute", "consistency"]

# pingouin 0.7 names the forms after McGraw & Wong (1996) / Liljequist et al. (2019);
# the Shrout & Fleiss (1979) names many papers still use, and the model each implies.
ICC_FORMS: dict[str, tuple[str, str]] = {
    "ICC(1,1)": ("ICC(1,1)", "one-way random effects, single rater"),
    "ICC(A,1)": ("ICC(2,1)", "two-way, absolute agreement, single rater"),
    "ICC(C,1)": ("ICC(3,1)", "two-way, consistency, single rater"),
    "ICC(1,k)": ("ICC(1,k)", "one-way random effects, mean of k raters"),
    "ICC(A,k)": ("ICC(2,k)", "two-way, absolute agreement, mean of k raters"),
    "ICC(C,k)": ("ICC(3,k)", "two-way, consistency, mean of k raters"),
}


@dataclass
class IccRecommendation:
    """The ICC form that fits the design, and why."""

    form: str
    shrout_fleiss: str
    model: str
    definition: str
    unit: str
    reason: str


def recommend_icc(
    design: IccDesign, definition: IccDefinition | None, mean_of_raters: bool
) -> IccRecommendation:
    """Choose the ICC form from the study design (Koo & Li 2016; McGraw & Wong 1996).

    - ``random_raters``: the raters are a sample of the raters the result should
      generalise to, each rating every subject (typical inter-rater study):
      two-way random effects, absolute agreement -> ICC(A,1) = Shrout & Fleiss
      ICC(2,1).
    - ``fixed_raters``: these raters are the only ones of interest: two-way mixed
      effects, consistency -> ICC(C,1) = ICC(3,1) (absolute agreement on request;
      its value is the same expression as ICC(A,1), McGraw & Wong 1996).
    - ``repeated_sessions``: intra-rater or test-retest (the "raters" are sessions
      of one rater or instrument): two-way mixed effects, absolute agreement ->
      ICC(A,1), as Koo & Li recommend.
    - ``different_raters``: each subject rated by a different set of raters:
      one-way random effects -> ICC(1,1).

    ``mean_of_raters`` gives the k form, for when the measurement used in
    practice is the mean of the k raters.
    """
    unit_suffix, unit = ("k", "mean of k raters") if mean_of_raters else ("1", "single rater")
    if design == "different_raters":
        if definition == "consistency":
            raise ValueError(
                "consistency needs every rater to rate every subject (a two-way design); "
                "with a different set of raters per subject only the one-way ICC applies"
            )
        return IccRecommendation(
            form=f"ICC(1,{unit_suffix})",
            shrout_fleiss=f"ICC(1,{unit_suffix})",
            model="one-way random effects",
            definition="absolute agreement",
            unit=unit,
            reason=(
                "each subject was rated by a different set of raters, so rater effects "
                "cannot be separated from error: one-way random-effects model"
            ),
        )
    model, default, why = {
        "random_raters": (
            "two-way random effects",
            "absolute",
            "the raters stand for a larger population of raters (results should apply to "
            "other raters), and each rated every subject: two-way random-effects model; "
            "absolute agreement because interchangeable raters should give the same values",
        ),
        "fixed_raters": (
            "two-way mixed effects",
            "consistency",
            "these raters are the only ones of interest (no generalisation to other "
            "raters): two-way mixed-effects model; consistency, because a constant offset "
            "between these raters does not matter for ranking subjects",
        ),
        "repeated_sessions": (
            "two-way mixed effects",
            "absolute",
            "intra-rater or test-retest reliability (the same rater or instrument in "
            "repeated sessions): two-way mixed-effects model with absolute agreement, as "
            "Koo & Li (2016) recommend, since a session-to-session shift is measurement error",
        ),
    }[design]
    chosen = definition or default
    letter = "A" if chosen == "absolute" else "C"
    if definition and definition != default:
        why += f"; {chosen} requested instead of the usual {default}"
    form = f"ICC({letter},{unit_suffix})"
    if mean_of_raters:
        why += "; the k form because the measurement used in practice is the mean of the raters"
    return IccRecommendation(
        form=form,
        shrout_fleiss=ICC_FORMS[form][0],
        model=model,
        definition="absolute agreement" if chosen == "absolute" else "consistency",
        unit=unit,
        reason=why,
    )


@dataclass
class IccFit:
    """Every ICC form from pingouin, and the test of a systematic rater difference."""

    forms: pd.DataFrame
    rater_means: pd.DataFrame
    bias_test: dict[str, float]


def icc(wide: pd.DataFrame) -> IccFit:
    """All six ICC forms from ``pingouin.intraclass_corr``; rater bias from ``rm_anova``.

    *wide* is one row per subject, one numeric column per rater, complete rows.
    The CIs are pingouin's (it rounds them to two decimals). pingouin's F and p
    test the between-subject variance against the residual (ICC = 0). Whether the
    raters differ systematically is a separate repeated-measures ANOVA of the
    ratings on the rater (pingouin ``rm_anova``), which is what decides between
    absolute agreement and consistency in Liljequist et al. (2019).
    """
    subject, rater, value = "_subject", "_rater", "_rating"
    long = (
        wide.reset_index(drop=True)
        .rename_axis(subject)
        .reset_index()
        .melt(id_vars=subject, var_name=rater, value_name=value)
    )
    long[value] = long[value].astype(float)
    forms = pg.intraclass_corr(data=long, targets=subject, raters=rater, ratings=value)
    aov = pg.rm_anova(data=long, dv=value, within=rater, subject=subject)
    p_col = "p_unc" if "p_unc" in aov.columns else "p-unc"
    bias = {
        "F": float(aov.at[0, "F"]),
        "df1": float(aov.at[0, "ddof1"]),
        "df2": float(aov.at[0, "ddof2"]),
        "p_value": float(aov.at[0, p_col]),
    }
    means = (
        long.groupby(rater, sort=False)[value]
        .agg(["mean", "std"])
        .rename_axis("rater")
        .reset_index()
        .rename(columns={"std": "sd"})
    )
    return IccFit(forms=forms, rater_means=means, bias_test=bias)
