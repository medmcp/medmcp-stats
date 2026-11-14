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

Not offered: the intraclass correlation (would need ``pingouin.intraclass_corr``;
pending a licence decision), Lin's concordance correlation coefficient, Krippendorff's
alpha, Gwet's AC1, a weighted (ordinal) multi-rater kappa and the within-subject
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
