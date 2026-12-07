"""Multivariable regression from a table (statsmodels).

Linear (OLS), logistic, ordinal (the usual choice for an ordinal score such as
EDSS) and linear mixed-effects models (repeated measures, a random intercept per
subject). Categorical predictors are treatment-coded against their first level
(or the reference level the user names); variance inflation factors on request;
the ordinal cut-points and the mixed model's variance terms are not reported.
Every coefficient, standard error, p-value, confidence interval and fit statistic
is read from the fitted statsmodels result.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal, cast

import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel

from medmcp_stats.engine.collinearity import vif_notes, vif_table
from medmcp_stats.engine.data import (
    as_category,
    natural_order,
    numeric,
    reference_first,
    resolve_column,
)

RegressionModel = Literal["ols", "logistic", "ordinal", "mixedlm"]

MODEL_NAMES: dict[str, str] = {
    "ols": "linear regression (OLS)",
    "logistic": "logistic regression",
    "ordinal": "ordinal logistic regression (proportional odds)",
    "mixedlm": "linear mixed-effects model (random intercept per subject)",
}

_PLACEHOLDER = re.compile(r"C\((x\d+)\)|\b(x\d+)\b")


@dataclass
class RegressionFit:
    """A fitted model as tidy coefficients plus what was done to the rows."""

    coefficients: pd.DataFrame
    model: str
    outcome: str
    predictors: list[str]
    n: int
    fit: dict[str, float | None]
    rows: pd.Index
    outcome_coded: pd.Series | None = None
    vif: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=lambda: [])


def _relabel(term: str, inverse: dict[str, str]) -> str:
    """Map a formula term's placeholders back to the column names."""

    def back(match: re.Match[str]) -> str:
        return inverse.get(match.group(1) or match.group(2), match.group(0))

    return _PLACEHOLDER.sub(back, term)


def _coef_table(result: object) -> pd.DataFrame:
    """Tidy fixed-effect coefficients; drop ordinal cut-points and variance terms."""
    params = cast("pd.Series", result.params)  # type: ignore[attr-defined]
    bse = cast("pd.Series", result.bse)  # type: ignore[attr-defined]
    pvalues = cast("pd.Series", result.pvalues)  # type: ignore[attr-defined]
    conf = cast("pd.DataFrame", result.conf_int())  # type: ignore[attr-defined]
    rows: list[dict[str, object]] = []
    for term in params.index:
        label = str(term)
        if "/" in label or label.endswith("Var"):  # ordinal cut-points / mixedlm variance
            continue
        low, high = conf.loc[term]
        rows.append(
            {
                "term": label,
                # Keep precision: tiny coefficients (e.g. per-mm3 effects) must not
                # round to 0 next to a significant p-value.
                "coef": float(params[term]),
                "std_err": float(bse[term]),
                "p_value": float(pvalues[term]),
                "ci_low": float(low),
                "ci_high": float(high),
            }
        )
    return pd.DataFrame(rows)


def _fit_statistics(result: object, model: str) -> dict[str, float | None]:
    """Fit statistics as statsmodels reports them for this kind of model."""
    wanted = {
        "ols": ["rsquared", "rsquared_adj", "aic", "bic"],
        "logistic": ["prsquared", "llr_pvalue", "aic", "bic"],
        "ordinal": ["llf", "aic", "bic"],
        "mixedlm": ["llf"],
    }[model]
    out: dict[str, float | None] = {}
    for name in wanted:
        value = getattr(result, name, None)
        out[name] = None if value is None else float(value)
    return out


def fit_regression(
    frame: pd.DataFrame,
    *,
    outcome: str,
    predictors: list[str],
    model: RegressionModel = "ols",
    subject: str | None = None,
    positive: str | None = None,
    reference: Mapping[str, str] | None = None,
    vif: bool = False,
) -> RegressionFit:
    """Fit a regression of ``outcome`` on ``predictors``.

    Args:
        frame: The table.
        outcome: The dependent variable.
        predictors: Independent variables; numeric columns enter as they are,
            other columns as categories against their first level.
        model: ``"ols"``, ``"logistic"`` (two-valued outcome), ``"ordinal"``
            (ordered score) or ``"mixedlm"`` (repeated measures; needs ``subject``).
        subject: Subject id column for ``mixedlm``.
        positive: For ``logistic``: the outcome value coded 1 (default: the
            second of the two values in sorted order).
        reference: Reference level per categorical predictor (resolved column
            names); a numeric predictor named here enters as a category.
        vif: Also compute variance inflation factors of the terms.

    Returns:
        A :class:`RegressionFit`.

    Raises:
        KeyError: If a named column is absent.
        ValueError: If the outcome does not suit the model, or ``mixedlm`` lacks
            ``subject``.
    """
    if model not in MODEL_NAMES:
        raise ValueError(f"model must be one of {list(MODEL_NAMES)}")
    if not predictors:
        raise ValueError("give at least one predictor")
    out_col = resolve_column(frame, outcome)
    pred_cols = [resolve_column(frame, p) for p in predictors]
    if out_col in pred_cols:
        raise ValueError(f"{out_col!r} is the outcome; it cannot also be a predictor")
    sub_col = resolve_column(frame, subject) if subject else None
    if model == "mixedlm" and sub_col is None:
        raise ValueError("mixedlm needs subject (the column identifying each patient)")
    notes: list[str] = []

    # Placeholder names in the formula, so any column name (spaces, units,
    # brackets) works; terms are mapped back afterwards.
    safe = {var: f"x{i}" for i, var in enumerate([out_col, *pred_cols])}
    data = pd.DataFrame(index=frame.index)
    if model == "logistic":
        labels = as_category(cast("pd.Series", frame[out_col]))
        levels = natural_order(labels.dropna().tolist())
        if len(levels) != 2:
            raise ValueError(
                f"logistic needs an outcome with two values; {out_col!r} has {len(levels)}: "
                f"{levels[:10]}"
            )
        one = str(positive) if positive is not None else levels[1]
        if one not in levels:
            raise ValueError(f"positive={positive!r} is not a value of {out_col!r}: {levels}")
        zero = next(v for v in levels if v != one)
        data[safe[out_col]] = labels.map({one: 1.0, zero: 0.0})
        notes.append(f"{out_col} = {one} is coded 1 (the modelled event), {zero} is 0.")
    else:
        # numeric() refuses '<5' next to numbers instead of dropping those rows.
        data[safe[out_col]] = numeric(frame, out_col)

    categorical: list[str] = []
    for column in pred_cols:
        series = cast("pd.Series", frame[column])
        if pd.api.types.is_numeric_dtype(series) and column not in (reference or {}):
            data[safe[column]] = series
        else:
            data[safe[column]] = as_category(series)
            categorical.append(column)
    if sub_col is not None:
        data["subject"] = as_category(cast("pd.Series", frame[sub_col]))

    before = len(data)
    data = data.dropna()
    if len(data) < before:
        where = "the outcome, a predictor" + (" or the subject column" if sub_col else "")
        notes.append(f"{before - len(data)} of {before} rows left out: a missing value in {where}.")
    if data.empty:
        raise ValueError("no complete rows for this model")
    multilevel = False
    for column in categorical:
        levels = reference_first(data[safe[column]].tolist(), column, reference or {})
        data[safe[column]] = pd.Categorical(data[safe[column]], categories=levels)
        notes.append(f"Reference level of {column}: {levels[0]}.")
        multilevel = multilevel or len(levels) > 2

    terms = " + ".join(f"C({safe[p]})" if p in categorical else safe[p] for p in pred_cols)
    formula = f"{safe[out_col]} ~ {terms}"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if model == "ols":
            result = smf.ols(formula, data=data).fit()
        elif model == "logistic":
            result = smf.logit(formula, data=data).fit(disp=False)
        elif model == "ordinal":
            result = OrderedModel.from_formula(formula, data=data, distr="logit").fit(
                method="bfgs", disp=False
            )
        else:
            result = smf.mixedlm(formula, data=data, groups=data["subject"]).fit()
            notes.append(f"{data['subject'].nunique()} subjects, {len(data)} rows.")
    # Only the library's own warnings (convergence, boundary, singular fit).
    own = [w for w in caught if w.category.__module__.startswith("statsmodels")]
    for message in dict.fromkeys(str(w.message).strip() for w in own):
        notes.append(f"statsmodels warned: {message}")

    inverse = {placeholder: original for original, placeholder in safe.items()}
    coefficients = _coef_table(result)
    coefficients["term"] = [_relabel(str(t), inverse) for t in coefficients["term"]]
    vifs: pd.DataFrame | None = None
    if vif:
        model_obj = result.model  # type: ignore[attr-defined]
        names = [str(n) for n in model_obj.exog_names]
        exog = pd.DataFrame(model_obj.exog, columns=pd.Index(names))
        exog = exog.drop(columns=[n for n in names if n == "Intercept"])
        vifs = vif_table(exog)
        vifs["term"] = [_relabel(str(t), inverse) for t in vifs["term"]]
        notes += vif_notes(vifs, multilevel=multilevel)
    return RegressionFit(
        coefficients=coefficients,
        model=model,
        outcome=out_col,
        predictors=pred_cols,
        n=len(data),
        fit=_fit_statistics(result, model),
        rows=data.index,
        outcome_coded=cast("pd.Series", data[safe[out_col]]) if model == "logistic" else None,
        vif=vifs,
        notes=notes,
    )
