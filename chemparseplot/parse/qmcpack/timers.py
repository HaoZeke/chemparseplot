# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""QMCPACK stack timer profiles as a tree.

QMCPACK prints one stack timer profile at the end of a run and writes the same
tree to the ``<timing>`` section of ``<project>.info.xml``. Both give, per
node, the inclusive seconds, the exclusive seconds and the call count. A node
is identified by its path from the root, since one timer name recurs under
several parents (``VMCBatched`` under ``Total`` and under
``QMCLinearOptimizeBatched`` in an optimisation run).

```{versionadded} 1.15.0
```
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "PATH_SEP",
    "TimerDelta",
    "TimerNode",
    "diff_timers",
    "parse_timer_text",
    "parse_timer_xml",
    "read_timers",
]

#: Separator of the names in a node path. Timer names hold ``:`` and ``::``.
PATH_SEP = "/"

# QMCPACK indents the name by two spaces per stack level.
_INDENT = 2
_HEADER = re.compile(r"^Timer\s+Inclusive_time\s+Exclusive_time\s+Calls\s+Time_per_call")
# name, inclusive, exclusive, calls, time per call; the name may hold spaces.
_ROW = re.compile(
    r"^(?P<indent> *)(?P<name>\S.*?)\s+(?P<incl>[-+0-9.eE]+)\s+(?P<excl>[-+0-9.eE]+)"
    r"\s+(?P<calls>\d+)\s+(?P<per>[-+0-9.eE]+|nan|inf)\s*$"
)
_SYNTHETIC_ROOT = "(all)"


@dataclass
class TimerNode:
    """One node of a stack timer profile.

    ``inclusive_s`` holds the seconds between the start and the stop of the
    timer. ``exclusive_s`` is the inclusive time less that of the timers
    started inside it.
    """

    name: str
    inclusive_s: float
    exclusive_s: float
    calls: int
    children: list[TimerNode] = field(default_factory=list)

    def walk(self, prefix: str = "") -> Iterator[tuple[str, int, TimerNode]]:
        """Yield ``(path, depth, node)`` for this node and all below, in print order."""
        path = f"{prefix}{PATH_SEP}{self.name}" if prefix else self.name
        stack = [(path, 0, self)]
        while stack:
            p, depth, node = stack.pop()
            yield p, depth, node
            stack.extend(
                (f"{p}{PATH_SEP}{c.name}", depth + 1, c) for c in reversed(node.children)
            )

    def by_path(self) -> dict[str, TimerNode]:
        """Map each path to its node.

        Two siblings with one name share a path; their times and calls add.
        """
        out: dict[str, TimerNode] = {}
        for path, _, node in self.walk():
            seen = out.get(path)
            if seen is None:
                out[path] = node
            else:
                out[path] = TimerNode(
                    node.name,
                    seen.inclusive_s + node.inclusive_s,
                    seen.exclusive_s + node.exclusive_s,
                    seen.calls + node.calls,
                    [*seen.children, *node.children],
                )
        return out

    def find(self, path: str) -> TimerNode:
        """Return the node at ``path``; a missing path is a ``KeyError``."""
        nodes = self.by_path()
        if path not in nodes:
            msg = f"no timer at {path!r}; the paths are {sorted(nodes)}"
            raise KeyError(msg)
        return nodes[path]

    @property
    def depth(self) -> int:
        """Levels below this node (0 for a leaf)."""
        return max((d for _, d, _ in self.walk()), default=0)


def _single_root(roots: list[TimerNode], source: str) -> TimerNode:
    if not roots:
        msg = (
            f"no stack timer profile in {source}; QMCPACK prints one when built "
            "with timers and writes it to <timing> in the info.xml"
        )
        raise ValueError(msg)
    if len(roots) == 1:
        return roots[0]
    return TimerNode(
        _SYNTHETIC_ROOT,
        sum(r.inclusive_s for r in roots),
        0.0,
        0,
        roots,
    )


def parse_timer_text(text: str, *, source: str = "the text") -> TimerNode:
    """Read the stack timer profile QMCPACK prints at the end of its output.

    The table starts at the ``Timer  Inclusive_time  Exclusive_time  Calls
    Time_per_call`` header and ends at the first line that is not a row. The
    last table of ``text`` is read when it holds several. Several rows at
    stack level 0 come back under a root named ``(all)``.

    Parameters
    ----------
    text
        Standard output of a QMCPACK run, or the table alone.
    source
        Name used in the error message.

    Returns
    -------
    TimerNode
        The root, normally ``Total``.

    Raises
    ------
    ValueError
        When ``text`` holds no table, or a row is indented deeper than one
        level below the row before it.
    """
    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if _HEADER.match(line)]
    if not starts:
        return _single_root([], source)
    roots: list[TimerNode] = []
    stack: list[TimerNode] = []
    for line in lines[starts[-1] + 1 :]:
        m = _ROW.match(line)
        if m is None:
            break
        depth = len(m["indent"]) // _INDENT
        node = TimerNode(m["name"], float(m["incl"]), float(m["excl"]), int(m["calls"]))
        if depth > len(stack):
            msg = (
                f"{source}: timer row {m['name']!r} sits {depth} levels deep under "
                f"a row at level {len(stack) - 1}"
            )
            raise ValueError(msg)
        del stack[depth:]
        (stack[-1].children if stack else roots).append(node)
        stack.append(node)
    return _single_root(roots, source)


def _xml_node(elem: ET.Element, source: str) -> TimerNode:
    def text(tag: str) -> str:
        child = elem.find(tag)
        if child is None or child.text is None:
            msg = f"{source}: a <timer> lacks <{tag}>"
            raise ValueError(msg)
        return child.text.strip()

    includes = elem.find("includes")
    children = [] if includes is None else includes.findall("timer")
    return TimerNode(
        text("name"),
        float(text("time_incl")),
        float(text("time_excl")),
        int(text("calls")),
        [_xml_node(c, source) for c in children],
    )


def parse_timer_xml(text: str, *, source: str = "the text") -> TimerNode:
    """Read the ``<timing>`` section of a QMCPACK ``info.xml``.

    Parameters
    ----------
    text
        Contents of ``<project>.info.xml``.
    source
        Name used in the error message.

    Returns
    -------
    TimerNode
        The root, normally ``Total``.

    Raises
    ------
    ValueError
        When the document has no ``<timing>`` section or it holds no timer.
        An ``info.xml`` of a build without stack timers has none.
    """
    # The file is the output of a run the caller chose to read.
    root = ET.fromstring(text)  # noqa: S314
    timing = root if root.tag == "timing" else root.find(".//timing")
    if timing is None:
        return _single_root([], source)
    return _single_root([_xml_node(t, source) for t in timing.findall("timer")], source)


def read_timers(path: str | Path) -> TimerNode:
    """Read a timer tree from a QMCPACK output file.

    A path ending in ``.xml`` is read as ``info.xml``, anything else as
    standard output.
    """
    p = Path(path)
    text = p.read_text(errors="replace")
    if p.suffix == ".xml":
        return parse_timer_xml(text, source=str(p))
    return parse_timer_text(text, source=str(p))


@dataclass(frozen=True)
class TimerDelta:
    """Inclusive seconds and calls of one path in two runs.

    A side is ``None`` when the path is absent from that run.
    """

    path: str
    before_s: float | None
    after_s: float | None
    calls_before: int | None
    calls_after: int | None

    @property
    def delta_s(self) -> float:
        """``after - before`` in inclusive seconds, an absent side counting as 0."""
        return (self.after_s or 0.0) - (self.before_s or 0.0)

    @property
    def matched(self) -> bool:
        """True when both runs hold the path."""
        return self.before_s is not None and self.after_s is not None


def diff_timers(before: TimerNode, after: TimerNode) -> list[TimerDelta]:
    """Compare two timer trees node by node on INCLUSIVE time.

    Nodes are matched by path, so a timer that recurs under two parents is
    two rows. Paths held by one tree only are kept, with ``None`` on the other
    side.

    Exclusive time is not comparable between trees of different shape, and
    this function does not offer it. A timer added inside a region takes its
    seconds out of the exclusive column of the parent, so the parent reads
    faster in the run with the finer tree although the region costs the same.
    This is a measured trap: a comparison ranked by exclusive time reported a
    region as much faster when the only change was a new child timer.
    Inclusive time of a matched path covers the same region in both runs.

    Returns
    -------
    list of TimerDelta
        In the print order of ``before``, then the paths only ``after`` holds.
    """
    b, a = before.by_path(), after.by_path()
    out = []
    for path in [*b, *(p for p in a if p not in b)]:
        nb, na = b.get(path), a.get(path)
        out.append(
            TimerDelta(
                path,
                None if nb is None else nb.inclusive_s,
                None if na is None else na.inclusive_s,
                None if nb is None else nb.calls,
                None if na is None else na.calls,
            )
        )
    return out
