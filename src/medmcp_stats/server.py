"""MCP server entrypoint for medmcp-stats.

Exposes every statistic, table and figure computed from a table in the workspace
(CSV, TSV, Excel): descriptive tables, frequencies and Table 1, tests,
regression, survival, imputation, diagnostic accuracy, agreement and ICC, power,
and publication figures. Selecting and assembling the data (cohorts, datasets) is
medmcp-cohort's job. See README.md for the tools and the workflow.
"""

from importlib.resources import files as _pkg_files

from mcp.server.fastmcp import FastMCP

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

mcp.add_tool(describe_table)
mcp.add_tool(frequencies)
mcp.add_tool(table_one)
mcp.add_tool(check_assumptions)
mcp.add_tool(compare_groups)
mcp.add_tool(correlate)
mcp.add_tool(contingency_test)
mcp.add_tool(regress)
mcp.add_tool(make_figure)
mcp.add_tool(restyle_figure)
mcp.add_tool(survival_analysis)
mcp.add_tool(impute)
mcp.add_tool(adjust_pvalues)
mcp.add_tool(forest_plot)
mcp.add_tool(power_analysis)
mcp.add_tool(diagnostic_performance)
mcp.add_tool(agreement)
mcp.add_tool(intraclass_correlation)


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
