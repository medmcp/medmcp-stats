"""Diagnostic accuracy of a test or model against a reference standard.

Every number comes from a library call:

- counts: ``sklearn.metrics.confusion_matrix``;
- sensitivity, specificity, PPV, NPV, accuracy: ``recall_score``,
  ``precision_score`` and ``accuracy_score`` (scikit-learn), each with a Wilson
  score interval from ``statsmodels.stats.proportion.proportion_confint``;
- ROC curve and AUC: ``roc_curve`` and ``roc_auc_score`` (scikit-learn), the AUC
  interval from ``scipy.stats.bootstrap`` (BCa) with a fixed seed, resampling
  patients rather than rows when an id column is given;
- calibration: ``sklearn.calibration.calibration_curve`` and
  ``brier_score_loss``;
- decision curve: ``dcurves.dca`` (net benefit of the model, treat all, treat
  none).

Not offered: DeLong's test or interval for an AUC, or for comparing two AUCs (no
maintained Python library implements it), and choosing a threshold from the
data being evaluated (an "optimal" Youden cut-off is optimistic on the same data).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dcurves import dca
from scipy.stats import bootstrap
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from statsmodels.stats.proportion import proportion_confint

from medmcp_stats.engine.data import resolve_column
from medmcp_stats.engine.reporting import save_tight
from medmcp_stats.engine.style import INK, OKABE_ITO, Style, figure_context

_TRUE = {"1", "1.0", "true", "yes", "y", "positive", "pos"}
_FALSE = {"0", "0.0", "false", "no", "n", "negative", "neg"}

# Typed loosely in their stubs (zero_division as str, results as unions).
_recall: Any = recall_score
_precision: Any = precision_score
_proportion_confint: Any = proportion_confint
_bootstrap: Any = bootstrap


def binary(series: pd.Series, positive: Sequence[str] | None, what: str) -> pd.Series:
    """1 = positive, 0 = negative, NaN = missing; text values need ``positive``."""
    texts = [None if pd.isna(cast("float", v)) else str(v).strip() for v in series.tolist()]
    present = sorted({t for t in texts if t is not None})
    if positive:
        wanted = {str(v).strip().casefold() for v in positive}
        if not wanted & {t.casefold() for t in present}:
            raise ValueError(f"none of {list(positive)} occurs in {what}; values: {present[:12]}")
        values = [None if t is None else float(t.casefold() in wanted) for t in texts]
    elif {t.casefold() for t in present} <= (_TRUE | _FALSE):
        values = [None if t is None else float(t.casefold() in _TRUE) for t in texts]
    else:
        raise ValueError(
            f"{what} holds {present[:12]}; say which values mean positive, e.g. "
            f"positive=['{present[0] if present else 'disease'}']"
        )
    return pd.Series(values, index=series.index, dtype=float)


@dataclass
class DiagnosticData:
    """Rows with a reference result and a prediction and/or score."""

    y: np.ndarray
    pred: np.ndarray | None
    score: np.ndarray | None
    ids: np.ndarray | None
    notes: list[str] = field(default_factory=lambda: [])


def diagnostic_data(
    frame: pd.DataFrame,
    *,
    truth: str,
    positive: Sequence[str] | None,
    prediction: str | None,
    prediction_positive: Sequence[str] | None,
    score: str | None,
    threshold: float | None,
    higher_is_positive: bool,
    id_column: str | None,
) -> DiagnosticData:
    """Resolve the columns, code them 0/1, drop incomplete rows (and say how many)."""
    if (prediction is None) == (score is None):
        raise ValueError("give either a binary prediction column or a score column")
    if threshold is not None and score is None:
        raise ValueError("threshold applies to a score column")
    notes: list[str] = []
    data = pd.DataFrame(
        {"y": binary(cast("pd.Series", frame[resolve_column(frame, truth)]), positive, truth)}
    )
    if prediction is not None:
        col = resolve_column(frame, prediction)
        pred_col = cast("pd.Series", frame[col])
        try:
            # 0/1 or yes/no predictions need no labels, even when the reference does.
            data["pred"] = binary(pred_col, prediction_positive, prediction)
        except ValueError:
            if prediction_positive or not positive:
                raise
            # Same labels as the reference (e.g. both "MS" / "control").
            data["pred"] = binary(pred_col, positive, prediction)
    if score is not None:
        col = resolve_column(frame, score)
        data["score"] = pd.to_numeric(frame[col], errors="coerce")
        if not higher_is_positive:
            data["score"] = -data["score"]
            notes.append(f"Lower values of {score} indicate disease; the score was negated.")
        if threshold is not None:
            cut = -threshold if not higher_is_positive else threshold
            data["pred"] = (data["score"] >= cut).astype(float).where(data["score"].notna())
            notes.append(
                f"Test positive when {score} {'>=' if higher_is_positive else '<='} {threshold}."
            )
    if id_column:
        data["id"] = frame[resolve_column(frame, id_column)].astype(str)
    before = len(data)
    data = data.dropna()
    if len(data) < before:
        notes.append(f"{before - len(data)} of {before} rows left out: missing reference or test.")
    if data.empty:
        raise ValueError("no rows with both a reference result and a test result")
    y = data["y"].to_numpy(dtype=int)
    if len(set(y.tolist())) < 2:
        raise ValueError("the reference column has only one class in these rows")
    ids = data["id"].to_numpy() if id_column else None
    if ids is not None:
        n_ids = len(set(ids.tolist()))
        if n_ids < len(ids):
            notes.append(
                f"{len(ids)} rows from {n_ids} patients: the AUC interval resamples patients; "
                "the Wilson intervals treat rows as independent and are too narrow."
            )
    return DiagnosticData(
        y=y,
        pred=data["pred"].to_numpy(dtype=int) if "pred" in data else None,
        score=data["score"].to_numpy(dtype=float) if "score" in data else None,
        ids=ids,
        notes=notes,
    )


def _wilson(count: int, nobs: int, alpha: float) -> tuple[float | None, float | None]:
    if nobs == 0:
        return None, None
    low, high = _proportion_confint(count, nobs, alpha=alpha, method="wilson")
    return float(low), float(high)


def classification_table(
    y: np.ndarray, pred: np.ndarray, *, alpha: float = 0.05
) -> tuple[dict[str, int], pd.DataFrame]:
    """Confusion counts and the five proportions with Wilson intervals."""
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    nan = float("nan")
    rows = [
        ("sensitivity", _recall(y, pred, pos_label=1, zero_division=nan), tp, tp + fn),
        ("specificity", _recall(y, pred, pos_label=0, zero_division=nan), tn, tn + fp),
        ("PPV", _precision(y, pred, pos_label=1, zero_division=nan), tp, tp + fp),
        ("NPV", _precision(y, pred, pos_label=0, zero_division=nan), tn, tn + fn),
        ("accuracy", accuracy_score(y, pred), tp + tn, len(y)),
    ]
    table = pd.DataFrame(
        [
            {
                "metric": name,
                "estimate": float(est),
                "ci_low": _wilson(k, n, alpha)[0],
                "ci_high": _wilson(k, n, alpha)[1],
                "count": k,
                "of": n,
            }
            for name, est, k, n in rows
        ]
    )
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}, table


@dataclass
class AUCResult:
    """AUC with its bootstrap interval and the ROC curve."""

    auc: float
    ci_low: float | None
    ci_high: float | None
    fpr: np.ndarray
    tpr: np.ndarray
    n_resamples: int
    seed: int
    unit: str  # "patients" or "rows"
    method: str


def auc_with_ci(
    y: np.ndarray,
    score: np.ndarray,
    ids: np.ndarray | None,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> AUCResult:
    """ROC AUC with a BCa bootstrap interval; resamples patients when ``ids`` is given."""
    fpr, tpr, _ = roc_curve(y, score)
    auc = float(roc_auc_score(y, score))
    statistic: Callable[..., float]
    if ids is not None:
        labels, codes = np.unique(ids, return_inverse=True)
        members = [np.flatnonzero(codes == i) for i in range(len(labels))]

        def by_patient(sel: np.ndarray) -> float:
            rows = np.concatenate([members[int(i)] for i in sel])
            return _safe_auc(y[rows], score[rows])

        statistic, data, unit, paired = by_patient, (np.arange(len(labels)),), "patients", False
    else:
        statistic, data, unit, paired = _safe_auc, (y, score), "rows", True
    res = _bootstrap(
        data,
        statistic,
        n_resamples=n_resamples,
        paired=paired,
        vectorized=False,
        confidence_level=confidence_level,
        method="BCa",
        rng=np.random.default_rng(seed),
    )
    low, high = float(res.confidence_interval.low), float(res.confidence_interval.high)
    ok = np.isfinite(low) and np.isfinite(high)
    return AUCResult(
        auc=auc,
        ci_low=low if ok else None,
        ci_high=high if ok else None,
        fpr=fpr,
        tpr=tpr,
        n_resamples=n_resamples,
        seed=seed,
        unit=unit,
        method="BCa bootstrap (scipy.stats.bootstrap)",
    )


def _safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    """AUC of one resample; NaN when the resample holds a single class."""
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, s))


@dataclass
class Calibration:
    """Binned calibration and the Brier score."""

    observed: np.ndarray
    predicted: np.ndarray
    brier: float
    n_bins: int


def calibration(y: np.ndarray, prob: np.ndarray, n_bins: int = 10) -> Calibration:
    """Calibration curve (quantile bins) and Brier score from scikit-learn."""
    if bool(((prob < 0) | (prob > 1)).any()):
        raise ValueError(
            "calibration needs predicted probabilities between 0 and 1; this score is not one"
        )
    observed, predicted = calibration_curve(y, prob, n_bins=n_bins, strategy="quantile")
    return Calibration(
        observed=observed,
        predicted=predicted,
        brier=float(brier_score_loss(y, prob)),
        n_bins=n_bins,
    )


def decision_curve(y: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    """Net benefit of the model, treat-all and treat-none from ``dcurves.dca``."""
    frame = pd.DataFrame({"outcome": y, "model": prob})
    thresholds = [round(t, 2) for t in np.arange(0.01, 1.0, 0.01)]
    result = dca(data=frame, outcome="outcome", modelnames=["model"], thresholds=thresholds)
    return cast(
        "pd.DataFrame",
        result[["model", "threshold", "net_benefit", "net_intervention_avoided"]],
    ).reset_index(drop=True)


# ------------------------------------------------------------------- figures


def plot_roc(
    auc: AUCResult,
    stem: Path,
    *,
    operating_point: tuple[float, float] | None = None,
    title: str | None = None,
) -> dict[str, str]:
    """ROC curve with the chance diagonal, the AUC and the threshold's point."""
    style = Style(width="single", height_mm=80.0)
    with figure_context(style):
        fig, ax = plt.subplots(figsize=style.size_inches())
        label = f"AUC {auc.auc:.3f}"
        if auc.ci_low is not None and auc.ci_high is not None:
            label += f" (95% CI {auc.ci_low:.3f} to {auc.ci_high:.3f})"
        ax.plot(
            auc.fpr, auc.tpr, color=OKABE_ITO[0], linewidth=1.4, label=label, drawstyle="default"
        )
        ax.plot([0, 1], [0, 1], color=INK, linewidth=0.7, linestyle="--")
        if operating_point is not None:
            ax.plot(*operating_point, "o", color=OKABE_ITO[3], markersize=4.5, label="Threshold")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.set_xlabel("1 − specificity")
        ax.set_ylabel("Sensitivity")
        ax.legend(loc="lower right")
        if title:
            ax.set_title(title)
        fig.tight_layout()
        files = save_tight(fig, stem, style)
        plt.close(fig)
    return files


def plot_calibration(cal: Calibration, stem: Path, *, title: str | None = None) -> dict[str, str]:
    """Observed against predicted risk per bin, with the line of perfect calibration."""
    style = Style(width="single", height_mm=80.0)
    with figure_context(style):
        fig, ax = plt.subplots(figsize=style.size_inches())
        ax.plot([0, 1], [0, 1], color=INK, linewidth=0.7, linestyle="--", label="Ideal")
        ax.plot(
            cal.predicted,
            cal.observed,
            "o-",
            color=OKABE_ITO[0],
            markersize=3.5,
            linewidth=1.2,
            label=f"Model (Brier {cal.brier:.3f})",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed proportion")
        ax.legend(loc="upper left")
        if title:
            ax.set_title(title)
        fig.tight_layout()
        files = save_tight(fig, stem, style)
        plt.close(fig)
    return files


def plot_decision_curve(
    dc: pd.DataFrame, stem: Path, *, title: str | None = None
) -> dict[str, str]:
    """Net benefit against threshold probability, as computed by dcurves."""
    style = Style(width="single", height_mm=70.0)
    names = {"model": "Model", "all": "Treat all", "none": "Treat none"}
    colors = {"model": OKABE_ITO[0], "all": OKABE_ITO[1], "none": INK}
    with figure_context(style):
        fig, ax = plt.subplots(figsize=style.size_inches())
        for key in ("model", "all", "none"):
            sub = cast("pd.DataFrame", dc[dc["model"] == key])
            ax.plot(
                sub["threshold"],
                sub["net_benefit"],
                color=colors[key],
                linewidth=1.3 if key == "model" else 0.9,
                linestyle="-" if key != "none" else ":",
                label=names[key],
            )
        top = float(cast("pd.Series", dc["net_benefit"]).max())
        ax.set_ylim(-0.05 * max(top, 0.01) * 2, max(top, 0.01) * 1.1)
        ax.set_xlim(0, 1)
        ax.set_xlabel("Threshold probability")
        ax.set_ylabel("Net benefit")
        ax.legend(loc="upper right")
        if title:
            ax.set_title(title)
        fig.tight_layout()
        files = save_tight(fig, stem, style)
        plt.close(fig)
    return files
