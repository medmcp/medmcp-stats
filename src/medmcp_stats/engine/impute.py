"""Impute missing values in a table's numeric columns (scikit-learn).

Imputation changes the data, so it is an explicit, user-approved step that reports
how many values it filled per column. The values come from scikit-learn's
``SimpleImputer`` (mean, median, most frequent) or ``KNNImputer`` (mean of the k
nearest rows by nan-Euclidean distance over the imputed columns, unscaled).
Categorical gaps are out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer

from medmcp_stats.engine.data import looks_like_id, resolve_column

ImputeMethod = Literal["mean", "median", "most_frequent", "knn"]

METHOD_NAMES: dict[str, str] = {
    "mean": "mean imputation",
    "median": "median imputation",
    "most_frequent": "most-frequent-value imputation",
    "knn": "k-nearest-neighbour imputation",
}


@dataclass
class Imputation:
    """The imputed table and how many values were filled per column."""

    frame: pd.DataFrame
    filled: dict[str, int]
    columns: list[str]
    notes: list[str] = field(default_factory=lambda: [])


def impute_table(
    frame: pd.DataFrame,
    *,
    method: ImputeMethod = "median",
    columns: list[str] | None = None,
    n_neighbors: int = 5,
) -> Imputation:
    """Impute missing numeric values and report how many were filled.

    Args:
        frame: The table.
        method: ``"mean"``, ``"median"``, ``"most_frequent"`` or ``"knn"``.
        columns: Numeric columns to impute (default: every numeric column except
            identifier columns). With ``knn`` these columns are also the ones the
            neighbours are found on.
        n_neighbors: Neighbours for ``"knn"``.

    Returns:
        An :class:`Imputation`.

    Raises:
        KeyError: If a named column is absent.
        ValueError: If no numeric column is left to impute.
    """
    if method not in METHOD_NAMES:
        raise ValueError(f"method must be one of {list(METHOD_NAMES)}")
    notes: list[str] = []
    if columns is None:
        targets = [
            str(c)
            for c in frame.columns
            if pd.api.types.is_numeric_dtype(frame[c]) and not looks_like_id(frame, str(c))
        ]
    else:
        targets = [resolve_column(frame, c) for c in columns]
        text = [c for c in targets if not pd.api.types.is_numeric_dtype(frame[c])]
        if text:
            notes.append(f"Not imputed (not numeric): {', '.join(text)}.")
        targets = [c for c in targets if c not in text]
    empty = [c for c in targets if bool(frame[c].isna().all())]
    if empty:
        notes.append(f"Not imputed (no values at all): {', '.join(empty)}.")
        targets = [c for c in targets if c not in empty]
    if not targets:
        raise ValueError("no numeric column to impute")

    numeric = pd.DataFrame(
        {c: cast("pd.Series", pd.to_numeric(frame[c], errors="coerce")) for c in targets}
    )
    before = {c: int(numeric[c].isna().sum()) for c in targets}
    imputer = (
        KNNImputer(n_neighbors=n_neighbors) if method == "knn" else SimpleImputer(strategy=method)
    )
    filled_array = np.asarray(imputer.fit_transform(numeric), dtype=float)

    imputed = frame.copy()
    for index, column in enumerate(targets):
        imputed[column] = filled_array[:, index]
    after = {c: int(np.isnan(filled_array[:, i]).sum()) for i, c in enumerate(targets)}
    filled = {c: before[c] - after[c] for c in targets}
    return Imputation(frame=imputed, filled=filled, columns=targets, notes=notes)
