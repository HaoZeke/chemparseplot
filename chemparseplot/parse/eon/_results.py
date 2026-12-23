# SPDX-License-Identifier: MIT
"""The ``results.dat`` table that every eOn job leaves in its directory."""

from __future__ import annotations

from pathlib import Path


def result_entries(directory: str | Path) -> list[tuple[str, str]] | None:
    """Read the ``(key, value)`` pairs of ``results.dat`` in file order.

    eOn writes one ``value key`` pair per line. The 2.x clients put the key
    first in their timing lines. Lines with more than two words are remarks.

    Returns:
        The pairs, or ``None`` if the directory has no ``results.dat``.
    """
    path = Path(directory) / "results.dat"
    if not path.is_file():
        return None
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        match line.split():
            case [("time_seconds" | "user_time" | "system_time") as key, value]:
                entries.append((key, value))
            case [value, key]:
                entries.append((key, value))
    return entries
