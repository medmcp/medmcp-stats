"""Collinearity of a model's terms: variance inflation factors (statsmodels).

Each VIF comes from statsmodels' ``variance_inflation_factor`` on the model's
design matrix with an intercept column, one value per coefficient: 1 / (1 - R²)
of that column regressed on all the others. For a linear model this is what R's
``car::vif`` reports for one-degree-of-freedom terms. A category with more than
two levels gets one VIF per indicator column; the generalized VIF (GVIF) for the
whole factor is not computed (statsmodels has none).
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# Conventional thresholds, named as conventions in the notes.
VIF_HIGH = 5.0
VIF_SEVERE = 10.0


def vif_table(design: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factor per column of *design* (without its intercept).

    Args:
        design: One numeric column per coefficient (indicators for categories),
            complete rows only, no intercept column.

    Returns:
        A frame with ``term`` and ``vif``.

    Raises:
        ValueError: With fewer than two terms (a VIF needs other terms).
    """
    if design.shape[1] < 2:
        raise ValueError("a variance inflation factor needs at least two terms in the model")
    exog = cast("pd.DataFrame", add_constant(design.astype(float), has_constant="add"))
    values = exog.to_numpy(dtype=float)
    rows = [
        {"term": str(term), "vif": float(variance_inflation_factor(values, i))}
        for i, term in enumerate(exog.columns)
        if i > 0
    ]
    return pd.DataFrame(rows)


def vif_notes(table: pd.DataFrame, *, multilevel: bool) -> list[str]:
    """Notes on the VIFs: which terms pass the usual thresholds, and what was computed."""
    notes = [
        "Variance inflation factors (statsmodels) from the design matrix with an "
        "intercept, one per coefficient"
        + (
            "; a category with more than two levels has one per level, not a "
            "generalized VIF for the factor."
            if multilevel
            else "."
        )
    ]
    vif = cast("pd.Series", table["vif"]).to_numpy(dtype=float)
    terms = cast("pd.Series", table["term"]).astype(str).tolist()
    infinite = [t for t, v in zip(terms, vif, strict=True) if not np.isfinite(v)]
    high = [
        f"{t} ({v:.1f})"
        for t, v in zip(terms, vif, strict=True)
        if np.isfinite(v) and v >= VIF_HIGH
    ]
    if infinite:
        notes.append(
            f"Perfect collinearity: {', '.join(infinite)} is an exact combination of "
            "other terms; its coefficient is not identifiable."
        )
    if high:
        notes.append(
            f"VIF of {VIF_HIGH:g} or more (a common convention; {VIF_SEVERE:g} by a laxer "
            f"one): {', '.join(high)}. Their confidence intervals are widened by "
            "collinearity."
        )
    return notes
