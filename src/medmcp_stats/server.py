"""MCP server entrypoint for medmcp-stats.

Exposes every statistic, table and figure computed from a table in the workspace
(CSV, TSV, Excel): descriptive tables, frequencies and Table 1, tests,
regression, survival, imputation, diagnostic accuracy, agreement and ICC, power,
and publication figures. Selecting and assembling the data (cohorts, datasets) is
medmcp-cohort's job. See README.md for the tools and the workflow.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

from medmcp_stats import __version__
from medmcp_stats.effects import Effect, ToolEffect, tool_effect
from medmcp_stats.tools.agreement import agreement
from medmcp_stats.tools.analysis import (
    check_assumptions,
    compare_groups,
    contingency_test,
    correlate,
    describe_table,
)
from medmcp_stats.tools.diagnostic import diagnostic_performance
from medmcp_stats.tools.figures import make_figure, restyle_figure
from medmcp_stats.tools.frequencies import frequencies
from medmcp_stats.tools.icc import intraclass_correlation
from medmcp_stats.tools.impute import impute
from medmcp_stats.tools.power import power_analysis
from medmcp_stats.tools.regression import regress
from medmcp_stats.tools.reporting import adjust_pvalues, forest_plot
from medmcp_stats.tools.survival import survival_analysis
from medmcp_stats.tools.table_one import table_one
from medmcp_stats.tools.time_varying import cox_time_varying

mcp = FastMCP("medmcp-stats")

# Report this stack's own version in the MCP handshake (serverInfo.version). FastMCP
# takes no version argument and otherwise reports the mcp library's version.
mcp._mcp_server.version = __version__  # pyright: ignore[reportPrivateUsage]

# Every tool declares its effect for the approval card (effects.py, which sets
# readOnlyHint and destructiveHint from it) and the other two standard MCP hints
# explicitly; a client that knows no stack or tool names (the MedMCP core in
# plan-first mode) treats the tool by them:
#
# - "read_only" only for check_assumptions and correlate, which take no
#   output_dir and write no file at all. Every other tool is "writes_new": it
#   writes a CSV, Markdown, figure or figure recipe, each with a .json sidecar
#   (power_analysis only when given output_dir, so it is not read-only either).
# - Where: MedMCP's file convention (_outputs.py, a copy of medmcp-template's).
#   Without output_dir a tool writes to <workspace>/results/medmcp/stats/; a
#   folder the caller names is used as is. Names are the tool's default stem
#   (``table1``, ``regression_<outcome>``, ``<table>_imputed``) or the caller's
#   ``filename``.
# - No tool is destructive. None deletes anything; each writes its own results
#   and re-creating those is not destructive: the core asks before a call whose
#   output path already exists. A result never lands on an input: every write
#   checks its final path against the call's input files
#   (engine.data.writable_output) and refuses (tests/test_no_input_overwrite.py).
#   restyle_figure writes the next free ``<stem>_v<N>`` beside the figure it restyles.
# - idempotentHint: True for every tool but restyle_figure. The same call on the
#   same table writes the same files again (bootstraps are seeded; the imputers
#   are deterministic; a sidecar only gets a new time); restyle_figure writes one
#   more version each time.
# - openWorldHint: False everywhere. The stack reads and writes local files only.
#
# No tool takes the user's verbatim reply, so the image label declares no
# "requires_user_reply". tests/test_tool_annotations.py pins every value.


def _effect(effect: Effect, *, idempotent: bool = True) -> ToolEffect:
    """Registration arguments: the effect, idempotent unless said, without network."""
    kwargs = tool_effect(effect)
    kwargs["annotations"] = kwargs["annotations"].model_copy(
        update={"idempotentHint": idempotent, "openWorldHint": False}
    )
    return kwargs


mcp.add_tool(describe_table, **_effect("writes_new"))  # <table>_describe.csv
mcp.add_tool(frequencies, **_effect("writes_new"))  # frequencies_<columns>.csv
mcp.add_tool(table_one, **_effect("writes_new"))  # table1[_by_<group>].csv/.md
mcp.add_tool(check_assumptions, **_effect("read_only"))  # returns its result only
mcp.add_tool(compare_groups, **_effect("writes_new"))  # compare_<y>_by_<x>.csv
mcp.add_tool(correlate, **_effect("read_only"))  # returns its result only
mcp.add_tool(contingency_test, **_effect("writes_new"))  # contingency_<r>_by_<c>.csv
mcp.add_tool(regress, **_effect("writes_new"))  # regression_<outcome>.csv
mcp.add_tool(make_figure, **_effect("writes_new"))  # figures + .plot.json recipe
mcp.add_tool(restyle_figure, **_effect("writes_new", idempotent=False))  # <stem>_v<N> + recipe
mcp.add_tool(survival_analysis, **_effect("writes_new"))  # curve + summary CSV
mcp.add_tool(cox_time_varying, **_effect("writes_new"))  # cox_time_varying[_intervals|_vif].csv
mcp.add_tool(impute, **_effect("writes_new"))  # <table>_imputed.csv
mcp.add_tool(adjust_pvalues, **_effect("writes_new"))  # <table>_<method>.csv
mcp.add_tool(forest_plot, **_effect("writes_new"))  # <table>_forest figures
mcp.add_tool(power_analysis, **_effect("writes_new"))  # power_<design> figure, with output_dir
mcp.add_tool(diagnostic_performance, **_effect("writes_new"))  # ROC/calibration + CSVs
mcp.add_tool(agreement, **_effect("writes_new"))  # agreement_* CSVs + figure
mcp.add_tool(intraclass_correlation, **_effect("writes_new"))  # icc_* CSV


def server_config() -> dict[str, object]:
    """Return MCP server metadata for autodiscovery by the local agent."""
    return {
        "name": "medmcp-stats",
        "command": "medmcp-stats",
        "skills_path": str(_pkg_files("medmcp_stats") / "skills"),
        "tool_timeout_sec": 300.0,
        # matplotlib/seaborn/pingouin take a few seconds to import on first start.
        "startup_timeout_sec": 60.0,
    }


def main() -> None:
    """Launch the MCP server over stdio (JSON-RPC)."""
    mcp.run(transport="stdio")
