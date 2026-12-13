# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""chemparseplot public surface with deferred heavy submodules.

``parse`` and ``units`` remain attributes; they load via importlib on first
access so a bare ``import chemparseplot`` does not construct the pint registry
or pull the full parse package graph until needed.
"""

from __future__ import annotations

import atexit
import importlib
import os
import sys
from typing import TYPE_CHECKING, Any

from chemparseplot._citations import (
    enable_atexit_citations as _enable_atexit_citations,
)
from chemparseplot._citations import (
    format_bibtex as citation_bibtex,
)
from chemparseplot._citations import (
    please_cite as _please_cite,
)

try:
    from chemparseplot._version import __version__
except ImportError:
    # A source tree that hatch-vcs has not built yet has no _version.py.
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("chemparseplot")
    except PackageNotFoundError:
        __version__ = "0.0.0+unknown"

__all__ = ["__version__", "citation_bibtex", "parse", "please_cite", "units"]


def please_cite(key: str = "chemparseplot_software") -> None:
    """Record a method for the citation note and the BibTeX bibliography.

    An empty call records use of the software alone. Repeated calls for the
    same method share one entry. Unknown keys raise KeyError.
    """
    _please_cite(key)



def _write_tool_references(directory: str) -> None:
    """Let the launcher report a successful run, using the worker's own versions."""
    from pathlib import Path

    from chemparseplot import _citations

    if _citations.is_suppressed() or not _citations.get_citations(include_always=False):
        return
    root = Path(directory)
    with (root / _citations.BIBTEX_FILENAME).open("x", encoding="utf-8") as bib:
        bib.write(citation_bibtex())
    with (root / "chemparseplot.txt").open("x", encoding="utf-8") as note:
        note.write(_citations.format_banner())


_tool_report = os.environ.get("_RG_TOOL_REFERENCES")
if _tool_report:
    atexit.register(_write_tool_references, _tool_report)
elif "pytest" not in sys.modules:
    # pytest clears PYTEST_CURRENT_TEST before interpreter shutdown.
    _enable_atexit_citations()

if TYPE_CHECKING:
    from chemparseplot import parse as parse
    from chemparseplot import units as units


def __getattr__(name: str) -> Any:
    if name == "parse":
        return importlib.import_module("chemparseplot.parse")
    if name == "units":
        return importlib.import_module("chemparseplot.units")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
