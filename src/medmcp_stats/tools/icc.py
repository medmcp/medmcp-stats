"""Tool: intraclass correlation (reliability of continuous ratings)."""

from __future__ import annotations

from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd

from medmcp_stats.engine.agreement import (
    ICC_FORMS,
    KOO_LI,
    KOO_LI_SOURCE,
    IccDefinition,
    IccDesign,
    icc,
    koo_li,
    ratings_table,
    recommend_icc,
)
from medmcp_stats.engine.data import output_file, refuses_overwriting_inputs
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

# Koo & Li (2016) ask for at least 30 subjects and 3 raters in a reliability study.
_KOO_LI_MIN_SUBJECTS = 30


class IccResult(TypedDict):
    """Intraclass correlation of two or more raters.

    Attributes:
        raters: The rater (or session) columns.
        n_subjects: Subjects rated by every rater (rows used).
        n_dropped: Subjects left out for a missing or non-numeric rating.
        recommended: The form that fits the design: its name (pingouin and
            Shrout & Fleiss), model, definition, unit, estimate, 95% CI and why.
        forms: All six ICC forms as pingouin gives them (ICC, F, df1, df2, p of
            ICC = 0, 95% CI), with the Shrout & Fleiss name and description.
        rater_bias: Repeated-measures ANOVA of the ratings on the rater (F, df,
            p) and each rater's mean and SD.
        interpretation: Koo & Li band of the recommended estimate and of its CI
            limits, the band table and its source.
        statistics_path: The forms as CSV.
        sidecar_paths: The ``.json`` sidecar of each written file (sources and settings).
        caption: Draft methods/results sentence.
        report_sentence: A results sentence for a manuscript.
        notes: Rows left out and caveats.
        table_notes: How the table was read and how many rows each filter kept.
        questions: Questions for the user before the result is interpreted (a
            filter that keeps few rows, an unclear grouping); empty when none.
        _render: Mandatory display instructions for this result.
    """

    raters: list[str]
    n_subjects: int
    n_dropped: int
    recommended: dict[str, object]
    forms: list[dict[str, object]]
    rater_bias: dict[str, object]
    interpretation: dict[str, object]
    statistics_path: str
    sidecar_paths: list[str]
    caption: str
    report_sentence: str
    notes: list[str]
    table_notes: list[str]
    questions: list[str]
    _render: str


@refuses_overwriting_inputs("table_path")
def intraclass_correlation(
    table_path: Path,
    raters: list[str] | None = None,
    value: str | None = None,
    rater_column: str | None = None,
    subject: str | None = None,
    design: IccDesign = "random_raters",
    definition: IccDefinition | None = None,
    mean_of_raters: bool = False,
    where: list[str] | None = None,
    sheet: str | None = None,
    output_dir: Path | None = None,
    filename: str | None = None,
) -> IccResult:
    """Intraclass correlation coefficient (ICC): reliability of continuous ratings.

    Use this for "ICC", "inter-rater reliability of the volumes", "test-retest
    reliability", "intra-rater reliability of the measurements", agreement of
    three or more raters on a continuous scale. (Two methods on a continuous scale
    and the size of their differences: ``agreement`` with ``scale="continuous"``,
    Bland-Altman. Categorical grades: ``agreement``, kappa.)

    Layout: wide, one row per subject (target) with one numeric column per rater
    (``raters=["reader_1", "reader_2", "reader_3"]``), or long, one row per rating
    (``value``, ``rater_column``, ``subject``). For test-retest the sessions are
    the raters. Subjects missing any rating are left out and counted (pingouin
    needs complete, balanced data). ``where`` filters rows first.

    All six forms come from ``pingouin.intraclass_corr`` with the 95% CIs as
    pingouin gives them (rounded to two decimals): ICC(1,1), ICC(A,1), ICC(C,1)
    and their mean-of-k versions (McGraw & Wong 1996 names; Shrout & Fleiss
    ICC(1,1), ICC(2,1), ICC(3,1)). A systematic difference between raters is
    tested by ``pingouin.rm_anova`` of the ratings on the rater. ``design``
    chooses the form to report, following Koo & Li (2016):

    - ``random_raters`` (default): the raters represent other raters (typical
      inter-rater study) -> two-way random effects, absolute agreement,
      ICC(A,1) = ICC(2,1).
    - ``fixed_raters``: only these raters matter -> two-way mixed effects,
      consistency, ICC(C,1) = ICC(3,1).
    - ``repeated_sessions``: intra-rater or test-retest -> two-way mixed effects,
      absolute agreement, ICC(A,1).
    - ``different_raters``: each subject rated by different raters -> one-way,
      ICC(1,1).

    ``definition`` overrides absolute/consistency; ``mean_of_raters=True`` gives
    the k form when the mean of the raters is the measurement used in practice.
    The interpretation uses the bands of Koo TK, Li MY (J Chiropr Med
    2016;15:155-163): below 0.50 poor, 0.50-0.75 moderate, 0.75-0.90 good, above
    0.90 excellent. They are fixed labels from that guideline (applied to the
    estimate and to both CI limits), not a computed statistic.

    Args:
        table_path: Absolute path to the table.
        raters: Rater (or session) columns, wide layout.
        value: Rating column, long layout.
        rater_column: Column naming the rater, long layout.
        subject: Subject (target) id column, long layout.
        design: ``random_raters``, ``fixed_raters``, ``repeated_sessions`` or
            ``different_raters``.
        definition: ``absolute`` or ``consistency`` instead of the design's usual one.
        mean_of_raters: Recommend the mean-of-k-raters form.
        where: Row filters, e.g. ``["site == A"]``.
            Operators: == != < <= > >=, in, startswith, endswith, contains,
            matches (regex); ``not ...``; ``i`` prefix ignores case; is missing.
        sheet: Excel sheet name.
        output_dir: A folder the user asked for, used as is. Leave empty for
            ``results/medmcp/stats/`` in the workspace.
        filename: Output file stem the user asked for (default
            ``icc_<raters>``); ``_statistics.csv`` is added.

    Returns:
        An :class:`IccResult`.
    """
    rec = recommend_icc(design, definition, mean_of_raters)
    frame = load(table_path, sheet, where)
    data = ratings_table(
        frame, raters=raters, value=value, rater_column=rater_column, subject=subject
    )
    notes = list(data.notes)
    names = data.raters
    wide = cast("pd.DataFrame", data.wide.apply(pd.to_numeric, errors="coerce"))
    bad = int(cast("pd.Series", wide.isna().any(axis=1)).sum())
    if bad:
        notes.append(f"{bad} subjects left out: a rating is not a number.")
        wide = wide.dropna()
    n = len(wide)
    if n < 3:
        raise ValueError("the ICC needs at least 3 subjects rated by every rater")
    if bool((wide.nunique() <= 1).all()) or float(np.ptp(wide.to_numpy())) == 0:
        raise ValueError("every rating is the same value; the ICC is undefined")
    if n < _KOO_LI_MIN_SUBJECTS:
        notes.append(
            f"{n} subjects: Koo & Li (2016) recommend at least {_KOO_LI_MIN_SUBJECTS} "
            "subjects (and 3 raters); the CI is wide."
        )
    fit = icc(wide)

    forms = fit.forms.copy()
    ci = forms["CI95"].tolist()
    forms["ci_low"] = [float(c[0]) for c in ci]
    forms["ci_high"] = [float(c[1]) for c in ci]
    forms = forms.drop(columns="CI95").rename(
        columns={"Type": "form", "ICC": "icc", "pval": "p_value"}
    )
    labels = [str(f) for f in forms["form"]]
    forms.insert(
        1, "shrout_fleiss", pd.Series([ICC_FORMS[f][0] for f in labels], index=forms.index)
    )
    forms.insert(2, "description", pd.Series([ICC_FORMS[f][1] for f in labels], index=forms.index))
    forms["p_text"] = [p_text(float(p)) for p in forms["p_value"]]
    forms["recommended"] = forms["form"] == rec.form
    row = forms.loc[forms["form"] == rec.form].iloc[0]
    est, lo, hi = float(row["icc"]), float(row["ci_low"]), float(row["ci_high"])

    bias = fit.bias_test
    rater_bias: dict[str, object] = {
        "test": "repeated-measures ANOVA of the ratings on the rater (pingouin.rm_anova)",
        "F": num(bias["F"], 3),
        "df1": round(bias["df1"]),
        "df2": round(bias["df2"]),
        "p_value": num(bias["p_value"], 6),
        "p_text": p_text(bias["p_value"]),
        "rater_means": records(fit.rater_means, 3),
    }
    get = cast("pd.Series", forms.set_index("form")["icc"])
    if bias["p_value"] < 0.05:
        notes.append(
            f"The raters differ systematically (rm_anova {p_text(bias['p_value'])}): "
            f"ICC(A,1) {float(get['ICC(A,1)']):.3f} vs ICC(C,1) {float(get['ICC(C,1)']):.3f}. "
            "ICC(1,1) assumes no rater bias and should not be reported; give absolute "
            "agreement and consistency together (Liljequist et al. 2019)."
        )
    if est < 0:
        notes.append(
            "The ICC is negative: the between-subject variance is smaller than the "
            "error; reliability is poor, and the sample may lack spread between subjects."
        )
    band = koo_li(est)
    interpretation: dict[str, object] = {
        "band": band,
        "ci_band": f"{koo_li(lo)} to {koo_li(hi)}",
        "bands": KOO_LI,
        "source": KOO_LI_SOURCE,
        "note": (
            "Fixed bands from Koo & Li (2016), a convention, not a test; they suggest "
            "judging by the 95% CI, so give the band of both CI limits."
        ),
    }
    recommended: dict[str, object] = {
        "form": rec.form,
        "shrout_fleiss": rec.shrout_fleiss,
        "model": rec.model,
        "definition": rec.definition,
        "unit": rec.unit,
        "icc": num(est, 3),
        "ci_low": num(lo, 2),
        "ci_high": num(hi, 2),
        "p_value": num(float(row["p_value"]), 6),
        "reason": rec.reason,
        "method": "pingouin.intraclass_corr (CI as pingouin gives it)",
    }
    stem = output_file(output_dir, filename, f"icc_{'_'.join(names[:3])}", "")
    out = forms.copy()
    out.insert(0, "raters", " vs ".join(names))
    out["n_subjects"] = n
    statistics_path = write_csv(out, stem.with_name(f"{stem.name}_statistics.csv"))
    sidecar_paths = sidecars(
        [statistics_path],
        tool="intraclass_correlation",
        sources=[table_path],
        parameters={
            "raters": names,
            "value": value,
            "rater_column": rater_column,
            "subject": subject,
            "design": design,
            "definition": definition,
            "mean_of_raters": mean_of_raters,
            "where": where,
            "sheet": sheet,
        },
    )
    caption = (
        f"Reliability of {', '.join(names)} on {n} subjects: {rec.form} "
        f"({rec.shrout_fleiss} in Shrout & Fleiss notation; {rec.model}, "
        f"{rec.definition}, {rec.unit}) {est:.2f} (95% CI {lo:.2f} to {hi:.2f}), "
        f"computed with pingouin.intraclass_corr."
    )
    bias_part = (
        f"; the raters differed systematically (repeated-measures ANOVA {p_text(bias['p_value'])})"
        if bias["p_value"] < 0.05
        else ""
    )
    sentence = (
        f"Reliability of {', '.join(names)} on {n} subjects was {rec.form} = {est:.2f} "
        f"(95% CI {lo:.2f} to {hi:.2f}; {rec.model}, {rec.definition}, {rec.unit}){bias_part}."
    )
    return IccResult(
        raters=names,
        n_subjects=n,
        n_dropped=data.n_dropped + bad,
        recommended=recommended,
        forms=records(forms, 6),
        rater_bias=rater_bias,
        interpretation=interpretation,
        statistics_path=statistics_path,
        sidecar_paths=sidecar_paths,
        caption=caption,
        report_sentence=sentence,
        notes=notes,
        table_notes=table_notes(frame),
        questions=questions(frame),
        _render=(
            "DISPLAY RULES — follow exactly:\n"
            "Give the raters, n subjects and how many were left out. Lead with the "
            "recommended form, written with model, definition and unit (e.g. 'ICC(A,1) "
            "= ICC(2,1), two-way random effects, absolute agreement, single rater: "
            "0.73, 95% CI 0.43 to 0.93') and the reason it fits the design; check the "
            "design with the user if it was not stated. Show the six forms as a "
            "compact table (form, Shrout & Fleiss name, ICC, 95% CI). Never pick the "
            "form after seeing which is highest. Give the rater-bias test and say "
            "what it means for absolute agreement vs consistency. If you use a band, "
            "name it as Koo & Li (2016), say it is a convention and give the band of "
            "the CI (interpretation.ci_band), not only of the estimate. The p-value "
            "tests ICC = 0, which says nothing about adequate reliability. Relay every "
            "note. Quote the caption and the report_sentence as drafts.\n"
            + PRIVACY
            + "\n"
            + TABLE_NOTES_RULE
            + "\n"
            "NEXT ACTION: offer a Bland-Altman of two raters (agreement, "
            "scale='continuous') to show the size of their differences."
        ),
    )
