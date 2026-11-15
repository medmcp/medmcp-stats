"""MCP server entrypoint for medmcp-stats.

Exposes every statistic, table and figure computed from a table in the workspace
(CSV, TSV, Excel): descriptive tables, frequencies and Table 1, tests,
regression, survival, imputation, diagnostic accuracy, agreement and ICC, power,
and publication figures. Selecting and assembling the data (cohorts, datasets) is
medmcp-cohort's job. See README.md for the tools and the workflow.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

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

mcp = FastMCP("medmcp-stats")

# Every tool declares all four standard MCP hints explicitly; a client that knows
# no stack or tool names (the MedMCP core in plan-first mode) treats the tool by
# them:
#
# - readOnlyHint: True only for check_assumptions and correlate, which take no
#   output_dir and write no file at all. Every other tool writes a CSV, Markdown,
#   figure or figure recipe (power_analysis only when given output_dir, so it is
#   not read-only either).
# - destructiveHint: False for every tool. None deletes anything; each writes
#   its own results (a default stem such as ``table1``, ``regression_<outcome>``,
#   or the caller's ``filename``) into output_dir, and re-creating those is not
#   destructive: the core asks before a call whose output path already exists.
#   A result never lands on an input: every write checks its final path
#   against the call's input files (engine.data.writable_output) and refuses
#   (tests/test_no_input_overwrite.py).
#   restyle_figure writes ``<stem>_v2`` beside the figure it restyles.
# - idempotentHint: True for every tool. The same call on the same table writes
#   the same files again (bootstraps are seeded; the imputers are deterministic).
# - openWorldHint: False everywhere. The stack reads and writes local files only.
#
# No tool takes the user's verbatim reply, so the image label declares no
# "requires_user_reply". tests/test_tool_annotations.py pins every value.
_LOOKUP = ToolAnnotations(
    readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False
)
_WRITES_RESULTS = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
)

mcp.add_tool(describe_table, annotations=_WRITES_RESULTS)  # <stem>.csv
mcp.add_tool(frequencies, annotations=_WRITES_RESULTS)  # <stem>.csv
mcp.add_tool(table_one, annotations=_WRITES_RESULTS)  # table1[_by_<group>].csv/.md
mcp.add_tool(check_assumptions, annotations=_LOOKUP)  # returns its result only
mcp.add_tool(compare_groups, annotations=_WRITES_RESULTS)  # results CSV
mcp.add_tool(correlate, annotations=_LOOKUP)  # returns its result only
mcp.add_tool(contingency_test, annotations=_WRITES_RESULTS)  # contingency_<r>_by_<c>.csv
mcp.add_tool(regress, annotations=_WRITES_RESULTS)  # regression_<outcome>.csv
mcp.add_tool(make_figure, annotations=_WRITES_RESULTS)  # figures + .plot.json recipe
mcp.add_tool(restyle_figure, annotations=_WRITES_RESULTS)  # <stem>_v2 (+1) figures + recipe
mcp.add_tool(survival_analysis, annotations=_WRITES_RESULTS)  # curve + summary CSV
mcp.add_tool(impute, annotations=_WRITES_RESULTS)  # <table>_imputed.csv
mcp.add_tool(adjust_pvalues, annotations=_WRITES_RESULTS)  # results CSV
mcp.add_tool(forest_plot, annotations=_WRITES_RESULTS)  # forest_<table> figures
mcp.add_tool(power_analysis, annotations=_WRITES_RESULTS)  # power_<design> figure, with output_dir
mcp.add_tool(diagnostic_performance, annotations=_WRITES_RESULTS)  # ROC/calibration + CSVs
mcp.add_tool(agreement, annotations=_WRITES_RESULTS)  # agreement_* CSVs + figure
mcp.add_tool(intraclass_correlation, annotations=_WRITES_RESULTS)  # icc_* CSV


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
