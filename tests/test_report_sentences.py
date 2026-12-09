"""Every test-type tool returns a manuscript results sentence (``report_sentence``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from medmcp_stats.tools.agreement import agreement
from medmcp_stats.tools.analysis import contingency_test


def _table(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    n = 60
    a = rng.normal(50, 10, n)
    frame = pd.DataFrame(
        {
            "exposed": ["yes"] * 30 + ["no"] * 30,
            "outcome": ["event"] * 22 + ["none"] * 8 + ["event"] * 6 + ["none"] * 24,
            "method_a": a,
            "method_b": a + rng.normal(1.0, 2.0, n),
            "reader_1": rng.integers(1, 4, n),
        }
    )
    frame["reader_2"] = np.clip(frame["reader_1"] + rng.integers(-1, 2, n), 1, 3)
    path = tmp_path / "data.csv"
    frame.to_csv(path, index=False)
    return path


def test_contingency_sentence_names_test_effect_and_n(tmp_path: Path) -> None:
    """2x2: test, p, Cramér's V, odds ratio with CI and n in one sentence."""
    res = contingency_test(
        _table(tmp_path), rows="exposed", columns="outcome", output_dir=tmp_path / "out"
    )
    s = res["report_sentence"]
    assert s.startswith("exposed and outcome were associated (")
    assert "Cramér's V" in s and "odds ratio" in s and "95% CI" in s and "n = 60" in s


def test_bland_altman_sentence_gives_bias_and_limits(tmp_path: Path) -> None:
    """Continuous: bias with CI and the limits of agreement."""
    res = agreement(
        _table(tmp_path),
        raters=["method_a", "method_b"],
        scale="continuous",
        output_dir=tmp_path / "out",
    )
    s = res["report_sentence"]
    assert s.startswith("The mean difference method_a − method_b was ")
    assert "limits of agreement" in s and "n = 60" in s


def test_kappa_sentence_names_statistic_band_and_agreement(tmp_path: Path) -> None:
    """Ordinal: the weighted kappa, its CI, the Landis & Koch band and percent agreement."""
    res = agreement(
        _table(tmp_path),
        raters=["reader_1", "reader_2"],
        scale="ordinal",
        output_dir=tmp_path / "out",
    )
    s = res["report_sentence"]
    assert s.startswith("Agreement between reader_1, reader_2 was")
    assert "kappa" in s.lower() and "Landis & Koch" in s and "/60" in s
