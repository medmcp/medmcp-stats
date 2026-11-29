"""medmcp-stats: statistical tests and publication figures for tabular data."""

from importlib.metadata import PackageNotFoundError, version

# pyproject.toml is the only place the version is written; this reads it back
# from the installed distribution.
try:
    __version__ = version("medmcp-stats")
except PackageNotFoundError:  # a source tree that is not installed
    __version__ = "0.0.0+local"
