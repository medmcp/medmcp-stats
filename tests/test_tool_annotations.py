"""Every tool declares its effect and the standard MCP hints a stack-agnostic core reads.

A client that knows no stack or tool names (the MedMCP core in plan-first mode)
treats a tool by its effect (``_meta["org.medmcp/effect"]``) and its
``ToolAnnotations`` as listed over MCP. These tests list the
tools through a real MCP client session (in memory) so they see exactly what the
core sees, and pin each value; ``server.py`` says why each one is what it is.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import Tool

from medmcp_stats.effects import EFFECT_META_KEY
from medmcp_stats.server import mcp

ROOT = Path(__file__).resolve().parents[1]

# Write no file at all: the only read-only tools (effect "read_only").
READ_ONLY = {"check_assumptions", "correlate"}
# Write their own results (results/medmcp/stats/ or the output_dir named; effect
# "writes_new", not destructive).
WRITES_RESULTS = {
    "describe_table",
    "frequencies",
    "table_one",
    "compare_groups",
    "contingency_test",
    "regress",
    "make_figure",
    "restyle_figure",
    "survival_analysis",
    "cox_time_varying",
    "impute",
    "adjust_pvalues",
    "forest_plot",
    "power_analysis",
    "diagnostic_performance",
    "agreement",
    "intraclass_correlation",
}
# Write one more file each time they are called with the same arguments.
NOT_IDEMPOTENT = {"restyle_figure"}
_HINTS = {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}


def _listed_tools() -> list[Tool]:
    """The tools as an MCP client lists them (tools/list over a session)."""

    async def run() -> list[Tool]:
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:  # pyright: ignore[reportPrivateUsage]
            return (await client.list_tools()).tools

    return anyio.run(run)


def _label() -> dict[str, Any]:
    """The ``org.medmcp.stack`` label of the Dockerfile, parsed."""
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    found = re.search(r"^LABEL org\.medmcp\.stack='(.*)'$", text, re.MULTILINE)
    assert found is not None
    return json.loads(found.group(1))


def test_every_listed_tool_is_pinned() -> None:
    """A new tool must get its effect and hints decided here, not inherit none."""
    assert {tool.name for tool in _listed_tools()} == READ_ONLY | WRITES_RESULTS


@pytest.mark.parametrize("name", sorted(READ_ONLY | WRITES_RESULTS))
def test_tool_declares_its_effect_and_all_four_hints(name: str) -> None:
    """The effect in ``_meta`` and explicit booleans for all four hints that follow."""
    tool = next(tool for tool in _listed_tools() if tool.name == name)
    read_only = name in READ_ONLY
    assert tool.meta == {EFFECT_META_KEY: "read_only" if read_only else "writes_new"}
    assert tool.annotations is not None
    assert tool.annotations.model_dump(include=_HINTS) == {
        "readOnlyHint": read_only,
        "destructiveHint": False,
        "idempotentHint": name not in NOT_IDEMPOTENT,
        "openWorldHint": False,
    }


def test_read_only_tools_take_no_output_folder() -> None:
    """A read-only tool has no argument that names where to write."""
    for tool in _listed_tools():
        if tool.name in READ_ONLY:
            assert {"output_dir", "filename"}.isdisjoint(tool.inputSchema["properties"])


def test_label_declares_no_user_reply_tool() -> None:
    """The label parses; no tool takes the user's reply, so none is declared."""
    label = _label()
    assert label["name"] == "medmcp-stats"
    assert "requires_user_reply" not in label
    assert not any(
        "user_reply" in tool.inputSchema.get("properties", {}) for tool in _listed_tools()
    )


def test_read_only_tools_leave_the_folder_unchanged(tmp_path: Path) -> None:
    """check_assumptions and correlate add, change and remove nothing next to the table."""
    import pandas as pd

    from medmcp_stats.tools.analysis import check_assumptions, correlate

    table = tmp_path / "data.csv"
    pd.DataFrame(
        {
            "group": ["a", "b"] * 15,
            "x": [float(i % 7) for i in range(30)],
            "y": [float((i * 3) % 11) for i in range(30)],
        }
    ).to_csv(table, index=False)
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")}
    correlate(table, x="x", y="y")
    check_assumptions(table, y="y", x="group")
    assert {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*")} == before
