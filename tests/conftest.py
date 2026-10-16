"""Shared fixtures: small, seeded clinical-style tables written to disk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ms_table(tmp_path: Path) -> Path:
    """A synthetic MS cohort: subtype groups, EDSS, skewed lesion volume, paired NfL."""
    rng = np.random.default_rng(1)
    n = 90
    subtype = rng.choice(["RRMS", "SPMS", "PPMS"], n, p=[0.5, 0.3, 0.2])
    progressive = subtype != "RRMS"
    edss = np.clip(np.round((rng.normal(2, 1, n) + progressive * 2) * 2) / 2, 0, 9.5)
    lesion = np.exp(rng.normal(1.5, 0.8, n) + progressive * 0.6)
    base = rng.normal(10, 2, n)
    frame = pd.DataFrame(
        {
            "patient_id": [f"P{i:03d}" for i in range(n)],
            "subtype": subtype,
            "sex": rng.choice(["F", "M"], n, p=[0.7, 0.3]),
            "age": rng.normal(45, 10, n).round(),
            "EDSS": edss,
            "lesion_volume_ml": lesion.round(2),
            "nfl_baseline": base.round(2),
            "nfl_month12": (base + rng.normal(-0.6, 1, n)).round(2),
            "relapse": rng.choice(["yes", "no"], n, p=[0.3, 0.7]),
        }
    )
    path = tmp_path / "ms.csv"
    frame.to_csv(path, index=False)
    return path


@pytest.fixture
def out(tmp_path: Path) -> Path:
    """An output directory."""
    path = tmp_path / "out"
    path.mkdir()
    return path


def normal_groups(
    sizes: tuple[int, ...], means: tuple[float, ...], sds: tuple[float, ...], seed: int = 0
) -> pd.DataFrame:
    """Long data with normally distributed groups A, B, C and so on."""
    rng = np.random.default_rng(seed)
    parts = [
        pd.DataFrame({"group": chr(65 + i), "value": rng.normal(m, s, n)})
        for i, (n, m, s) in enumerate(zip(sizes, means, sds, strict=True))
    ]
    return pd.concat(parts, ignore_index=True)


def skewed_groups(sizes: tuple[int, ...], shifts: tuple[float, ...], seed: int = 0) -> pd.DataFrame:
    """Long data with strongly right-skewed (log-normal) groups."""
    rng = np.random.default_rng(seed)
    parts = [
        pd.DataFrame({"group": chr(65 + i), "value": np.exp(rng.normal(s, 1.2, n))})
        for i, (n, s) in enumerate(zip(sizes, shifts, strict=True))
    ]
    return pd.concat(parts, ignore_index=True)
