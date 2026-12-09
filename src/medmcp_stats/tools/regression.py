"""Tool: multivariable regression from a table."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import pandas as pd

from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs
from medmcp_stats.engine.regression import MODEL_NAMES, RegressionModel, fit_regression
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


def _coefficients(table: pd.DataFrame) -> list[dict[str, object]]:
    """Coefficient rows for the result: estimates rounded, p-values exact and as text."""
    rows = records(table, 6)
    for row, p in zip(rows, table["p_value"].tolist(), strict=True):
        row["p_value"] = float(p)
        row["p_text"] = p_text(float(p))
    return rows


class RegressResult(TypedDict):
    """A fitted regression.

    Attributes:
        model: The model fitted, as written in a paper.
        outcome: The dependent variable.
        predictors: The independent variables.
        n: Complete rows used.
        coefficients: Per term: coef, std_err, p_value, p_text, ci_low, ci_high
            (95%).
        fit: Fit statistics from statsmodels (R² for OLS, pseudo-R² for
            logistic, log-likelihood, AIC, BIC where defined).
        coefficients_path: The coefficient table as CSV (``term, coef, std_err,
            p_value, ci_low, ci_high``), readable by ``forest_plot`` and
            ``adjust_pvalues``.
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        notes: Rows left out, reference levels, outcome coding.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    model: str
    outcome: str
    predictors: list[str]
    n: int
    coefficients: list[dict[str, object]]
    fit: dict[str, float | None]
    coefficients_path: str
    sidecar_paths: list[str]
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def regress(
    table_path: Path,
    outcome: str,
    predictors: list[str],
    model: RegressionModel = "ols",
    subject: str | None = None,
    positive: str | None = None,
    where: list[str] | None = None,
    sheet: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> RegressResult:
    """Fit a multivariable regression of an outcome on predictors (statsmodels).

    Use this to adjust for confounders ("is lesion volume associated with EDSS
    after adjusting for age and sex", "does MGMT status predict survival time
    adjusted for age"). The model is the user's choice: ``ols`` for a continuous
    outcome, ``logistic`` for a two-valued one (``positive`` = the value coded 1),
    ``ordinal`` for an ordered score such as EDSS or mRS (``ols`` treats it as
    continuous), ``mixedlm`` for repeated measures with ``subject`` = the patient
    id column (random intercept per patient). Numeric predictors enter as they
    are; text predictors as categories against their first level (named in
    ``notes``). Rows with a missing value in any model column are left out. For
    time-to-event outcomes with censoring use ``survival_analysis`` instead.

    Args:
        table_path: Absolute path to the table.
        outcome: The dependent variable.
        predictors: Independent variables.
        model: ``ols``, ``logistic``, ``ordinal`` or ``mixedlm``.
        subject: Patient id column for ``mixedlm``.
        positive: For ``logistic``, the outcome value coded 1.
        where: Row filters, e.g. ``["MGMT in methylated, not methylated"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``regression_<outcome>``).

    Returns:
        A :class:`RegressResult`.
    """
    frame = load(table_path, sheet, where)
    fit = fit_regression(
        frame,
        outcome=outcome,
        predictors=predictors,
        model=model,
        subject=subject,
        positive=positive,
    )
    dest = output_file(output_dir, filename, f"regression_{fit.outcome}", ".csv")
    return RegressResult(
        model=MODEL_NAMES[fit.model],
        outcome=fit.outcome,
        predictors=fit.predictors,
        n=fit.n,
        coefficients=_coefficients(fit.coefficients),
        fit={k: num(v, 4) for k, v in fit.fit.items()},
        coefficients_path=write_csv(fit.coefficients, dest),
        sidecar_paths=sidecars(
            [dest],
            tool="regress",
            sources=[table_path],
            parameters={
                "outcome": fit.outcome,
                "predictors": fit.predictors,
                "model": model,
                "subject": subject,
                "positive": positive,
                "where": where,
                "sheet": sheet,
            },
        ),
        notes=fit.notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give the model, outcome and n, then the coefficient table (term, coef, 95% "
            "CI, p_text) and the fit statistics. Interpret each coefficient holding the "
            "other predictors fixed, in the outcome's units per unit of the predictor "
            "(per level against the reference for categories). Logistic and ordinal "
            "coefficients are log odds ratios. Relay every note (rows left out, "
            "reference levels, outcome coding). If the outcome is an ordinal score and "
            "the model is OLS, say ordinal regression is usually more appropriate and "
            "let the user decide. p-values are unadjusted.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer a forest plot (forest_plot on coefficients_path), other "
            "covariates, or a different model."
        ),
    )
