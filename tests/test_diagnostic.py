"""Diagnostic accuracy, checked against scikit-learn, statsmodels, scipy and dcurves."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dcurves import dca
from scipy.stats import bootstrap
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from statsmodels.stats.proportion import proportion_confint

from medmcp_stats.tools.diagnostic import diagnostic_performance


def _frame(n: int = 240, seed: int = 7) -> pd.DataFrame:
    """Disease status, a risk probability that tracks it, and a reader's call."""
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.35, n)
    logit = -0.8 + 1.8 * y + rng.normal(0, 1, n)
    prob = 1 / (1 + np.exp(-logit))
    reader = np.where(rng.uniform(size=n) < np.where(y == 1, 0.8, 0.15), "positive", "negative")
    return pd.DataFrame(
        {
            "patient": [f"P{i // 2:03d}" for i in range(n)],
            "diagnosis": np.where(y == 1, "MS", "control"),
            "risk": prob.round(4),
            "reader": reader,
        }
    )


def _auc(y: np.ndarray, s: np.ndarray) -> float:
    return float(roc_auc_score(y, s))


def _write(frame: pd.DataFrame, tmp_path: Path) -> Path:
    path = tmp_path / "dx.csv"
    frame.to_csv(path, index=False)
    return path


def test_binary_prediction_matches_sklearn_and_wilson(tmp_path: Path) -> None:
    """Counts equal confusion_matrix; each proportion and Wilson CI equals statsmodels."""
    frame = _frame()
    res = diagnostic_performance(
        _write(frame, tmp_path),
        truth="diagnosis",
        positive=["MS"],
        prediction="reader",
        prediction_positive=["positive"],
        output_dir=tmp_path / "out",
    )
    y = (frame["diagnosis"] == "MS").astype(int).to_numpy()
    p = (frame["reader"] == "positive").astype(int).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    assert res["confusion"] == {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
    sens = next(m for m in res["metrics"] if m["metric"] == "sensitivity")
    low, high = proportion_confint(tp, tp + fn, method="wilson")
    assert sens["estimate"] == pytest.approx(tp / (tp + fn), abs=1e-4)
    assert (sens["ci_low"], sens["ci_high"]) == pytest.approx((low, high), abs=1e-4)
    npv = next(m for m in res["metrics"] if m["metric"] == "NPV")
    assert npv["count"] == tn and npv["of"] == tn + fn
    assert res["auc"] is None and res["figures"] == {}
    assert Path(str(res["metrics_path"])).is_file()


def test_score_without_threshold_reports_auc_only(tmp_path: Path) -> None:
    """AUC equals roc_auc_score; the bootstrap CI equals scipy with the same seed."""
    frame = _frame()
    res = diagnostic_performance(
        _write(frame, tmp_path),
        truth="diagnosis",
        positive=["MS"],
        score="risk",
        n_bootstrap=500,
        seed=3,
        output_dir=tmp_path / "out",
    )
    y = (frame["diagnosis"] == "MS").astype(int).to_numpy()
    s = frame["risk"].to_numpy()
    assert res["metrics"] == [] and res["confusion"] is None
    assert res["auc"] is not None
    assert res["auc"]["auc"] == pytest.approx(roc_auc_score(y, s), abs=1e-4)
    ref = bootstrap(
        (y, s),
        _auc,
        n_resamples=500,
        paired=True,
        vectorized=False,
        method="BCa",
        rng=np.random.default_rng(3),
    )
    assert res["auc"]["ci_low"] == pytest.approx(ref.confidence_interval.low, abs=1e-4)
    assert res["auc"]["ci_high"] == pytest.approx(ref.confidence_interval.high, abs=1e-4)
    assert res["auc"]["seed"] == 3 and res["auc"]["resampled"] == "rows"
    assert any("No threshold" in n for n in res["notes"])
    assert Path(res["figures"]["roc"]).is_file()


def test_probability_score_adds_calibration_and_decision_curve(tmp_path: Path) -> None:
    """Brier, calibration bins and net benefit equal sklearn / dcurves on the same data."""
    frame = _frame()
    res = diagnostic_performance(
        _write(frame, tmp_path),
        truth="diagnosis",
        positive=["MS"],
        score="risk",
        threshold=0.5,
        score_is_probability=True,
        id_column="patient",
        n_bootstrap=300,
        output_dir=tmp_path / "out",
    )
    y = (frame["diagnosis"] == "MS").astype(int).to_numpy()
    s = frame["risk"].to_numpy()
    assert res["calibration"] is not None
    assert res["calibration"]["brier"] == pytest.approx(brier_score_loss(y, s), abs=1e-4)
    obs, pred = calibration_curve(y, s, n_bins=10, strategy="quantile")
    bins = res["calibration"]["bins"]
    assert [b["observed"] for b in bins] == pytest.approx(list(obs), abs=1e-3)  # type: ignore[index]
    assert [b["predicted"] for b in bins] == pytest.approx(list(pred), abs=1e-3)  # type: ignore[index]
    dc = pd.read_csv(res["files"]["decision_curve_csv"])
    ref = dca(
        data=pd.DataFrame({"outcome": y, "model": s}),
        outcome="outcome",
        modelnames=["model"],
        thresholds=[0.2],
    )
    want = float(ref.loc[ref["model"] == "model", "net_benefit"].iloc[0])
    got = dc.loc[(dc["model"] == "model") & (dc["threshold"].round(2) == 0.2), "net_benefit"]
    assert float(got.iloc[0]) == pytest.approx(want, abs=1e-9)
    assert res["auc"] is not None and res["auc"]["resampled"] == "patients"
    assert set(res["figures"]) == {"roc", "calibration", "decision_curve"}
    tn, fp, fn, tp = confusion_matrix(y, (s >= 0.5).astype(int)).ravel()
    assert res["confusion"] == {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
    assert any("patients" in n for n in res["notes"])


def test_prediction_coding_follows_its_own_values(tmp_path: Path) -> None:
    """A 0/1 prediction needs no labels; a prediction in the reference's labels reuses them."""
    frame = _frame()
    frame["call01"] = (frame["reader"] == "positive").astype(int)
    frame["call_text"] = np.where(frame["reader"] == "positive", "MS", "control")
    path = _write(frame, tmp_path)
    a = diagnostic_performance(
        path, truth="diagnosis", positive=["MS"], prediction="call01", output_dir=tmp_path / "out"
    )
    b = diagnostic_performance(
        path,
        truth="diagnosis",
        positive=["MS"],
        prediction="call_text",
        output_dir=tmp_path / "out",
    )
    assert a["confusion"] == b["confusion"]


def test_text_truth_needs_positive_and_render_warns(tmp_path: Path) -> None:
    """A text reference is never guessed; the render rules carry the key warnings."""
    path = _write(_frame(), tmp_path)
    with pytest.raises(ValueError, match="positive"):
        diagnostic_performance(path, truth="diagnosis", score="risk", output_dir=tmp_path / "out")
    res = diagnostic_performance(
        path,
        truth="diagnosis",
        positive=["MS"],
        score="risk",
        n_bootstrap=200,
        output_dir=tmp_path / "out",
    )
    assert "prevalence" in res["_render"] and "optimal" in res["_render"]
    assert "DeLong" in res["not_offered"]
    with pytest.raises(ValueError, match="probabilit"):
        diagnostic_performance(
            path,
            truth="diagnosis",
            positive=["MS"],
            score="risk",
            higher_is_positive=False,
            score_is_probability=True,
            n_bootstrap=200,
            output_dir=tmp_path / "out",
        )
