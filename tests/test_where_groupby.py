"""Text operators in `where`, `describe_table` per group, and questions for the user.

Rehearsal D3: groups encoded only in the participant id (sub-tbi01, sub-control01)
were split with grep because `where` had no prefix operator and describe_table no
grouping. The table here is synthetic, shaped like that one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import jsonschema
import pandas as pd
import pytest
from mcp.shared.memory import create_connected_server_and_client_session

from medmcp_stats.engine.data import ColumnNotFoundError, apply_where, resolve_column
from medmcp_stats.server import mcp
from medmcp_stats.tools.analysis import compare_groups, describe_table
from medmcp_stats.tools.frequencies import frequencies

FRAME = pd.DataFrame(
    {
        "participant_id": ["sub-tbi01", "sub-tbi02", "sub-TBI03", "sub-control01", "sub-control02"],
        "time in months": [2.0, 3.0, None, 3.0, 4.0],
        "Disease_Subtype": ["RRMS", "SPMS", "rrms", None, "PPMS"],
        "grade": [1, 2, 12, 2, 1],
    }
)


@pytest.mark.parametrize(
    ("where", "expected"),
    [
        (["participant_id startswith sub-tbi"], 2),
        (["participant_id istartswith sub-tbi"], 3),
        (["participant_id not startswith sub-tbi"], 3),
        (["participant_id endswith 01"], 2),
        (["participant_id contains control"], 2),
        (["participant_id icontains TBI"], 3),
        (["participant_id matches ^sub-control0[12]$"], 2),
        (["participant_id regex tbi"], 2),
        (["participant_id imatches tbi"], 3),
        (["participant_id not matches tbi"], 3),
        (["participant_id STARTSWITH sub-c"], 2),
        (["Disease_Subtype in RRMS, PPMS"], 2),
        (["Disease_Subtype not in RRMS"], 4),  # the empty cell is kept by "not"
        (["Disease_Subtype not in RRMS", "Disease_Subtype is not missing"], 3),
        (["Disease_Subtype is missing"], 1),
        (["time in months >= 3"], 3),  # a column name with " in " needs no quotes
        (["`time in months` < 3"], 1),
        (["time in months != 3"], 3),
        (["grade startswith 1"], 3),  # numbers as text: 1, 12, 1
        (["grade in 1, 2"], 4),
        (["disease subtype == SPMS"], 1),  # spaces/underscores/case ignored
    ],
)
def test_where_operators(where: list[str], expected: int) -> None:
    """Prefix, suffix, substring, regex, any-case, lists, numbers and missing values."""
    assert len(apply_where(FRAME, where)) == expected


def test_where_counts_rows_per_filter() -> None:
    """Each filter's kept rows are noted, in order."""
    kept = apply_where(FRAME, ["participant_id startswith sub-tbi", "time in months >= 2"])
    assert kept.attrs["where_notes"] == [
        "Filter 'participant_id startswith sub-tbi': 2 of 5 rows kept.",
        "Filter 'time in months >= 2': 2 of 2 rows kept.",
    ]
    assert kept.attrs["questions"] == []


def test_filter_keeping_few_rows_is_asked_about() -> None:
    """A filter that keeps under a quarter of the rows raises a question, not a guess."""
    big = pd.concat([FRAME] * 4, ignore_index=True)
    kept = apply_where(big, ["participant_id == sub-tbi01"])
    assert len(kept) == 4
    (question,) = kept.attrs["questions"]
    assert "keep 4 of 20 rows" in question and "intended" in question


def test_unknown_operator_lists_the_valid_ones() -> None:
    """'like' is not an operator; the error names startswith and the rest."""
    with pytest.raises(ValueError, match="unknown operator 'like'") as err:
        apply_where(FRAME, ["participant_id like sub-tbi%"])
    assert "startswith" in str(err.value) and "matches" in str(err.value)


def test_unparsable_filter_lists_the_valid_operators() -> None:
    """A filter without an operator shows the syntax and every operator."""
    with pytest.raises(ValueError, match="Valid operators"):
        apply_where(FRAME, ["__import__('os')"])


def test_unknown_column_suggests_and_asks() -> None:
    """A misspelt column is never guessed: the close match comes back as a question."""
    with pytest.raises(ColumnNotFoundError) as err:
        apply_where(FRAME, ["participnt_id startswith sub"])
    assert "available columns" in str(err.value)
    assert err.value.questions == ["Did you mean 'participant_id' for 'participnt_id'?"]
    assert isinstance(err.value, KeyError)


def test_ambiguous_column_is_asked_about() -> None:
    """Two columns matching one name: the user picks; a single match is used."""
    frame = pd.DataFrame({"Age": [1, 2], "AGE": [3, 4], "age_y": [5, 6], "Age Y": [7, 8]})
    with pytest.raises(ColumnNotFoundError, match="matches several columns") as err:
        resolve_column(frame, "age")
    assert err.value.questions == ["Which column is meant by 'age': 'Age', 'AGE'?"]
    with pytest.raises(ColumnNotFoundError, match="matches several columns"):
        resolve_column(frame, "AGE-Y")
    assert resolve_column(frame, "age y") == "Age Y"


def test_comparison_on_text_names_text_operators() -> None:
    """'<' on a text column points to the text operators."""
    with pytest.raises(ValueError, match="startswith"):
        apply_where(FRAME, ["participant_id > sub"])


def test_bad_regex_is_explained() -> None:
    """An invalid regular expression is refused with the reason."""
    with pytest.raises(ValueError, match="not a valid regular expression"):
        apply_where(FRAME, ["participant_id matches (["])


def test_no_rows_left_says_which_filter_and_case_hint() -> None:
    """Zero rows: the filter that emptied the table, and what ignoring case would keep."""
    with pytest.raises(ValueError, match="'participant_id startswith SUB-TBI' kept 0") as err:
        apply_where(FRAME, ["participant_id startswith SUB-TBI"])
    assert "istartswith" in str(err.value)


# ---------------------------------------------------------------- describe_table


@pytest.fixture
def tbi_table(tmp_path: Path) -> Path:
    """Patients and controls told apart only by the id; intervals 'N/A' for controls."""
    tbi, ctl = range(1, 8), range(1, 7)
    frame = pd.DataFrame(
        {
            "participant_id": [f"sub-tbi{i:02d}" for i in tbi]
            + [f"sub-control{i:02d}" for i in ctl],
            "months_injury_t1": [str(2 + i % 3) for i in tbi] + ["N/A"] * len(ctl),
            "months_t1_t2": [3 + i % 2 for i in tbi] + [2 + i % 3 for i in ctl],
            "months_t2_t3": [str(5 + i % 3) for i in tbi] + ["N/A"] * len(ctl),
        }
    )
    frame["sex"] = ["F", "M"] * 6 + [None]
    path = tmp_path / "participants.tsv"
    frame.to_csv(path, sep="\t", index=False)
    return path


def _by(result: Any, group: str, column: str) -> dict[str, Any]:
    (row,) = [c for c in result["columns"] if c["group"] == group and c["column"] == column]
    return row


def test_describe_groups_by_conditions(tbi_table: Path, out: Path) -> None:
    """Groups from the id prefix: per-group n, missingness and summaries (pandas)."""
    result = describe_table(
        tbi_table,
        groups={
            "TBI": "participant_id startswith sub-tbi",
            "control": ["participant_id startswith sub-control"],
        },
        output_dir=out,
    )
    assert result["group_by"] == "groups"
    assert [(g["group"], g["n_rows"]) for g in result["groups"]] == [("TBI", 7), ("control", 6)]
    frame = pd.read_csv(tbi_table, sep="\t", na_values=["N/A"])
    is_tbi = frame["participant_id"].str.startswith("sub-tbi")
    tbi = cast("pd.Series", frame.loc[is_tbi, "months_t1_t2"])
    row = _by(result, "TBI", "months_t1_t2")
    assert row["mean"] == pytest.approx(tbi.mean(), abs=1e-3)
    assert row["sd"] == pytest.approx(tbi.std(), abs=1e-3)
    assert row["median"] == pytest.approx(tbi.median())
    empty = _by(result, "control", "months_t2_t3")
    assert (empty["type"], empty["n"], empty["missing"]) == ("empty (no values)", 0, 6)
    assert result["questions"] == []
    written = pd.read_csv(result["summary_path"])
    assert list(written.columns[:2]) == ["group", "column"]


def test_describe_group_by_column_with_missing(tbi_table: Path, out: Path) -> None:
    """group_by a column: its levels in order, empty cells as their own group, noted."""
    result = describe_table(tbi_table, group_by="SEX", output_dir=out)
    assert result["group_by"] == "sex"
    assert [(g["group"], g["n_rows"]) for g in result["groups"]] == [
        ("F", 6),
        ("M", 6),
        ("(missing)", 1),
    ]
    assert "1 row(s) have no sex" in result["notes"][0]
    assert {c["column"] for c in result["columns"]} == {
        "participant_id",
        "months_injury_t1",
        "months_t1_t2",
        "months_t2_t3",
    }


def test_group_by_an_id_asks_and_suggests_prefixes(tbi_table: Path, out: Path) -> None:
    """Grouping by an identifier is not done; the question offers the id prefixes."""
    result = describe_table(tbi_table, group_by="participant_id", output_dir=out)
    assert result["group_by"] is None and result["groups"] == []
    (question,) = result["questions"]
    assert "sub-tbi (7 rows), sub-control (6 rows)" in question
    assert "'participant_id startswith sub-tbi'" in question
    assert "sub-tbi01" not in json.dumps(result)


def test_overlapping_and_empty_groups_are_asked_about(tbi_table: Path, out: Path) -> None:
    """Rows in two groups, a group with no rows, and unassigned rows are not guessed."""
    result = describe_table(
        tbi_table,
        groups={
            "all": "participant_id startswith sub-",
            "tbi": "participant_id contains tbi",
            "typo": "participant_id startswith sub-ctrl",
        },
        output_dir=out,
    )
    text = " ".join(result["questions"])
    assert "7 row(s) fall in more than one group" in text
    assert "'typo' matched no rows" in text
    result = describe_table(
        tbi_table, groups={"tbi": "participant_id contains tbi"}, output_dir=out
    )
    assert result["notes"] == ["6 row(s) are in none of the groups."]
    assert "none of the groups" in result["questions"][0]


def test_group_by_and_groups_together_are_refused(tbi_table: Path, out: Path) -> None:
    """One way of grouping per call."""
    with pytest.raises(ValueError, match="not both"):
        describe_table(tbi_table, group_by="sex", groups={"a": "sex == F"}, output_dir=out)


def test_where_questions_reach_every_tool(ms_table: Path, out: Path) -> None:
    """A filter keeping few rows is asked about in other tools' results too."""
    result = frequencies(
        ms_table, ["subtype"], where=["patient_id istartswith p00"], output_dir=out
    )
    assert result["questions"] and "rows" in result["questions"][0]
    assert any("istartswith" in n for n in result["table_notes"])
    res = compare_groups(
        ms_table, "age", "subtype", where=["patient_id matches [0-4]$"], output_dir=out
    )
    assert res["questions"] == []


# ------------------------------------------------------------- over MCP (schemas)


async def test_changed_tools_validate_against_output_schemas(
    tbi_table: Path, ms_table: Path, out: Path
) -> None:
    """Through an in-memory MCP client, the new outputs match the declared schemas."""
    calls: list[tuple[str, dict[str, Any]]] = [
        (
            "describe_table",
            {
                "table_path": str(tbi_table),
                "output_dir": str(out),
                "groups": {
                    "TBI": "participant_id startswith sub-tbi",
                    "control": "participant_id startswith sub-control",
                },
            },
        ),
        (
            "describe_table",
            {"table_path": str(tbi_table), "output_dir": str(out), "group_by": "participant_id"},
        ),
        ("describe_table", {"table_path": str(tbi_table), "output_dir": str(out)}),
        (
            "describe_table",
            {
                "table_path": str(tbi_table),
                "output_dir": str(out),
                "group_by": "sex",
                "where": ["participant_id istartswith SUB-TBI"],
            },
        ),
        (
            "frequencies",
            {
                "table_path": str(ms_table),
                "output_dir": str(out),
                "columns": ["subtype"],
                "where": ["patient_id istartswith p00"],
            },
        ),
        (
            "compare_groups",
            {
                "table_path": str(ms_table),
                "output_dir": str(out),
                "y": "age",
                "x": "subtype",
                "where": ["patient_id matches [0-4]$"],
            },
        ),
    ]
    async with create_connected_server_and_client_session(mcp) as client:
        schemas = {t.name: t.outputSchema for t in (await client.list_tools()).tools}
        for name, args in calls:
            result = await client.call_tool(name, args)
            assert not result.isError, (name, result.content)
            assert result.structuredContent is not None
            jsonschema.validate(result.structuredContent, schemas[name] or {})
            assert "questions" in result.structuredContent
        bad = await client.call_tool(
            "describe_table",
            {"table_path": str(tbi_table), "output_dir": str(out), "where": ["sex like F"]},
        )
        assert bad.isError
        assert "startswith" in json.dumps([c.model_dump() for c in bad.content])


@pytest.mark.parametrize(
    "condition",
    [
        "Disease_Subtype in RRMS, SPMS",
        "Disease_Subtype in [RRMS, SPMS]",
        "Disease_Subtype in (RRMS, SPMS)",
        "Disease_Subtype in ['RRMS', 'SPMS']",
    ],
)
def test_an_in_list_may_be_written_with_brackets(condition: str) -> None:
    """Models write lists as ``[A, B]``; that keeps the same rows as ``A, B``."""
    kept = apply_where(FRAME, [condition])
    assert sorted(kept["participant_id"]) == ["sub-tbi01", "sub-tbi02"]


def test_a_column_named_group_is_not_called_group_groups(tmp_path: Path) -> None:
    """A grouping column called 'Group' reads 'between groups', not 'between Group groups'."""
    table = tmp_path / "t.csv"
    pd.DataFrame(
        {"EF": [60, 62, 65, 58, 30, 25, 28, 35], "Group": ["NOR"] * 4 + ["DCM"] * 4}
    ).to_csv(table, index=False)
    out = tmp_path / "out"
    out.mkdir()
    result = compare_groups(table, "EF", "Group", output_dir=out)
    assert "between groups" in result["report_sentence"]
    assert "Group groups" not in result["report_sentence"]
