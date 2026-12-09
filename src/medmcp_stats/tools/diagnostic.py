"""Tool: diagnostic accuracy of a test or model against a reference standard."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs
from medmcp_stats.engine.diagnostic import (
    auc_with_ci,
    calibration,
    classification_table,
    decision_curve,
    diagnostic_data,
    plot_calibration,
    plot_decision_curve,
    plot_roc,
)
from medmcp_stats.tools._common import (
    PRIVACY,
    TABLE_NOTES_RULE,
    load,
    num,
    questions,
    records,
    sidecars,
    table_notes,
    write_csv,
)

NOT_OFFERED = (
    "DeLong's test or interval (for one AUC or for comparing two) is not offered: no "
    "maintained Python library implements it. A threshold is never chosen from the "
    "data being evaluated."
)


class DiagnosticResult(TypedDict):
    """Diagnostic accuracy against a reference standard.

    Attributes:
        n: Rows used.
        n_positive: Rows positive on the reference standard.
        prevalence: Share of reference-positive rows in this sample.
        confusion: TP, FP, FN, TN (None without a binary prediction or threshold).
        metrics: Sensitivity, specificity, PPV, NPV, accuracy with Wilson 95% CIs
            and the counts behind them (empty without a prediction or threshold).
        auc: ROC AUC with its bootstrap 95% CI, resampling unit, resamples and
            seed (None without a score).
        calibration: Brier score and the binned observed vs predicted risk (None
            unless the score is a predicted probability).
        figures: Figure name -> PNG path (roc, calibration, decision_curve).
        files: Every written file (figures as PNG/SVG/PDF, CSVs).
        metrics_path: The metrics as CSV.
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        caption: Draft legend for the ROC figure.
        notes: How the columns were coded, rows left out, and caveats.
        not_offered: What this tool deliberately does not compute.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    n: int
    n_positive: int
    prevalence: float | None
    confusion: dict[str, int] | None
    metrics: list[dict[str, object]]
    auc: dict[str, object] | None
    calibration: dict[str, object] | None
    figures: dict[str, str]
    files: dict[str, str]
    metrics_path: str | None
    sidecar_paths: list[str]
    caption: str
    notes: list[str]
    not_offered: str
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def diagnostic_performance(
    table_path: Path,
    truth: str,
    positive: list[str] | None = None,
    prediction: str | None = None,
    prediction_positive: list[str] | None = None,
    score: str | None = None,
    threshold: float | None = None,
    higher_is_positive: bool = True,
    score_is_probability: bool = False,
    id_column: str | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    where: list[str] | None = None,
    sheet: str | None = None,
    title: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> DiagnosticResult:
    """Diagnostic accuracy of a test, reader or model against a reference standard.

    Use this for "sensitivity and specificity of X", "ROC curve and AUC of the
    score", "how well does the model discriminate / is it calibrated". ``truth`` is
    the reference standard (0/1, yes/no, or text with ``positive=["MS"]``). Give
    either a binary ``prediction`` column (test positive / negative), or a
    continuous ``score`` (a biomarker, a model's predicted risk).

    With a score, the AUC and ROC curve are always reported. Sensitivity,
    specificity, PPV and NPV need a ``threshold`` fixed beforehand (from the
    literature, a guideline, or a separate development set); if the user has none,
    report the AUC only and say so. Never pick an "optimal" threshold (Youden) on
    the same data: it overstates accuracy. Set ``score_is_probability=True`` only
    for a model's predicted probabilities (0-1): this adds the calibration curve,
    the Brier score and a decision curve (net benefit). Pass ``id_column`` when a
    patient contributes several rows (lesions, eyes, scans): the AUC interval then
    resamples patients.

    Computed by scikit-learn (confusion matrix, sensitivity = recall, PPV =
    precision, ROC, AUC, calibration curve, Brier score), statsmodels (Wilson
    intervals), scipy (BCa bootstrap of the AUC, seed reported) and dcurves
    (decision curve). Not available: DeLong's test or interval and the comparison
    of two AUCs, as no maintained Python library implements DeLong.

    Args:
        table_path: Absolute path to the table.
        truth: Reference-standard column.
        positive: Values of ``truth`` meaning disease present, if not 0/1 or yes/no.
        prediction: Binary test-result column.
        prediction_positive: Values of ``prediction`` meaning test positive
            (default: the same as ``positive``).
        score: Continuous score or predicted probability column.
        threshold: Pre-specified cut-off: test positive when score >= threshold
            (<= when ``higher_is_positive`` is False).
        higher_is_positive: Higher score means disease (default True).
        score_is_probability: The score is a predicted probability (adds
            calibration, Brier score and decision curve).
        id_column: Patient id when patients have several rows.
        n_bootstrap: Bootstrap resamples for the AUC interval (default 2000).
        seed: Random seed of the bootstrap (reported).
        where: Row filters, e.g. ``["cohort == test"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        title: Figure title.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``diagnostic_<test>_vs_<truth>``); each figure and table adds its part
            (``_roc``, ``_metrics.csv`` …).

    Returns:
        A :class:`DiagnosticResult`.
    """
    if n_bootstrap < 200:
        raise ValueError("n_bootstrap must be at least 200 for a stable interval")
    if score_is_probability and score is None:
        raise ValueError("score_is_probability applies to a score column")
    frame = load(table_path, sheet, where)
    data = diagnostic_data(
        frame,
        truth=truth,
        positive=positive,
        prediction=prediction,
        prediction_positive=prediction_positive,
        score=score,
        threshold=threshold,
        higher_is_positive=higher_is_positive,
        id_column=id_column,
    )
    notes = list(data.notes)
    test_name = score or prediction or "test"
    stem = output_file(output_dir, filename, f"diagnostic_{test_name}_vs_{truth}", "")
    files: dict[str, str] = {}
    figures: dict[str, str] = {}

    confusion: dict[str, int] | None = None
    metrics: list[dict[str, object]] = []
    metrics_frame: pd.DataFrame | None = None
    operating_point: tuple[float, float] | None = None
    if data.pred is not None:
        confusion, metrics_frame = classification_table(data.y, data.pred)
        metrics = records(metrics_frame, 4)
        sens = float(
            metrics_frame.loc[metrics_frame["metric"] == "sensitivity", "estimate"].iloc[0]
        )
        spec = float(
            metrics_frame.loc[metrics_frame["metric"] == "specificity", "estimate"].iloc[0]
        )
        operating_point = (1 - spec, sens)
    elif score is not None:
        notes.append(
            "No threshold given: AUC only. Sensitivity, specificity, PPV and NPV need a "
            "cut-off fixed beforehand (literature, guideline or a development set), not "
            "one chosen on these data."
        )

    auc_out: dict[str, object] | None = None
    cal_out: dict[str, object] | None = None
    caption = ""
    if data.score is not None:
        auc = auc_with_ci(data.y, data.score, data.ids, n_resamples=n_bootstrap, seed=seed)
        if auc.ci_low is None:
            notes.append(
                "The bootstrap interval could not be computed (resamples with a single "
                "class); the sample is too small or too unbalanced."
            )
        if auc.auc < 0.5:
            notes.append(
                "AUC below 0.5: the score runs the other way. Only set "
                "higher_is_positive=False if that direction was known beforehand."
            )
        auc_out = {
            "auc": num(auc.auc, 4),
            "ci_low": num(auc.ci_low, 4),
            "ci_high": num(auc.ci_high, 4),
            "method": auc.method,
            "resampled": auc.unit,
            "n_resamples": auc.n_resamples,
            "seed": auc.seed,
        }
        roc = plot_roc(
            auc, stem.with_name(f"{stem.name}_roc"), operating_point=operating_point, title=title
        )
        figures["roc"] = roc["png"]
        files.update({f"roc_{k}": v for k, v in roc.items()})
        ci = (
            f" (95% CI {auc.ci_low:.3f} to {auc.ci_high:.3f}, BCa bootstrap over {auc.unit}, "
            f"{auc.n_resamples} resamples, seed {auc.seed})"
            if auc.ci_low is not None and auc.ci_high is not None
            else ""
        )
        caption = (
            f"Receiver operating characteristic curve of {score} for {truth} "
            f"(n = {len(data.y)}, {int(data.y.sum())} positive); AUC {auc.auc:.3f}{ci}. "
            "The dashed line marks chance."
            + (" The dot marks the pre-specified threshold." if operating_point else "")
        )
        if score_is_probability:
            cal = calibration(data.y, data.score)
            cal_frame = pd.DataFrame({"predicted": cal.predicted, "observed": cal.observed})
            cal_out = {
                "brier": num(cal.brier, 4),
                "bins": records(cal_frame, 3),
                "strategy": f"{cal.n_bins} quantile bins",
            }
            fig = plot_calibration(cal, stem.with_name(f"{stem.name}_calibration"), title=title)
            figures["calibration"] = fig["png"]
            files.update({f"calibration_{k}": v for k, v in fig.items()})
            files["calibration_csv"] = write_csv(
                cal_frame, stem.with_name(f"{stem.name}_calibration.csv")
            )
            dc = decision_curve(data.y, data.score)
            fig = plot_decision_curve(
                dc, stem.with_name(f"{stem.name}_decision_curve"), title=title
            )
            figures["decision_curve"] = fig["png"]
            files.update({f"decision_curve_{k}": v for k, v in fig.items()})
            files["decision_curve_csv"] = write_csv(
                dc, stem.with_name(f"{stem.name}_decision_curve.csv")
            )
    else:
        caption = (
            f"Diagnostic accuracy of {prediction} against {truth} (n = {len(data.y)}, "
            f"{int(data.y.sum())} positive); 95% Wilson confidence intervals."
        )

    metrics_path: str | None = None
    if metrics_frame is not None:
        metrics_path = write_csv(metrics_frame, stem.with_name(f"{stem.name}_metrics.csv"))
        files["metrics_csv"] = metrics_path
    sidecar_paths = sidecars(
        files.values(),
        tool="diagnostic_performance",
        sources=[table_path],
        parameters={
            "truth": truth,
            "positive": positive,
            "prediction": prediction,
            "prediction_positive": prediction_positive,
            "score": score,
            "threshold": threshold,
            "higher_is_positive": higher_is_positive,
            "score_is_probability": score_is_probability,
            "id_column": id_column,
            "n_bootstrap": n_bootstrap if score is not None else None,
            "seed": seed if score is not None else None,
            "where": where,
            "sheet": sheet,
            "title": title,
        },
    )
    n_pos = int(data.y.sum())
    return DiagnosticResult(
        n=len(data.y),
        n_positive=n_pos,
        prevalence=num(float(np.mean(data.y)), 4),
        confusion=confusion,
        metrics=metrics,
        auc=auc_out,
        calibration=cal_out,
        figures=figures,
        files=files,
        metrics_path=metrics_path,
        sidecar_paths=sidecar_paths,
        caption=caption,
        notes=notes,
        not_offered=NOT_OFFERED,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give n, the number reference-positive and the prevalence. With a "
            "confusion table, show TP/FP/FN/TN and then sensitivity, specificity, PPV, "
            "NPV and accuracy, each as a percentage with its 95% Wilson CI and the "
            "counts (e.g. 45/50). Say that PPV and NPV depend on the prevalence in this "
            "sample and do not carry over to a setting with a different prevalence. "
            "With a score, give the AUC with its 95% CI and say how the interval was "
            "obtained (BCa bootstrap, resampled unit, resamples, seed). If no threshold "
            "was given, give the AUC only and say a threshold must be fixed beforehand "
            "(literature, guideline, development set); never propose one from these "
            "data, and refuse to find an 'optimal' cut-off on them. With calibration, "
            "give the Brier score and describe the curve (over- or under-estimation); "
            "describe the decision curve as the threshold range where the model's net "
            "benefit exceeds treat-all and treat-none. Give each path in figures. "
            "Relay every note and not_offered when asked about DeLong or comparing "
            "AUCs. Quote the caption as a draft legend.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer the analysis in a subgroup (where) or with a "
            "pre-specified threshold."
        ),
    )
