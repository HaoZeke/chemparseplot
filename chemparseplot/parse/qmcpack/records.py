# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""Run records of a QMCPACK campaign, one JSON object per line.

A record is one run: ``case`` (what was run), ``layout`` (how it was placed,
for example ``"24x8"`` ranks by threads), ``walkers``, ``crowds``, ``nodes``,
``wall_s``, ``energy`` and ``energy_err`` in hartree, and ``timers``, an
object of timer name to seconds. Repeats of one configuration are separate
lines.

```{versionadded} 1.15.0
```
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "RunRecord",
    "ScalingSeries",
    "read_run_records",
    "scaling_series",
    "timer_series",
]

_REQUIRED = ("case", "layout", "walkers", "crowds", "nodes", "wall_s")
_KINDS = ("strong", "weak")


@dataclass
class RunRecord:
    """One run of a campaign."""

    case: str
    layout: str
    walkers: int
    crowds: int
    nodes: int
    wall_s: float
    energy: float | None = None
    energy_err: float | None = None
    timers: dict[str, float] = field(default_factory=dict)


def _opt(value) -> float | None:
    return None if value is None else float(value)


def read_run_records(path: str | Path) -> list[RunRecord]:
    """Read JSON-lines run records.

    ``case``, ``layout``, ``walkers``, ``crowds``, ``nodes`` and ``wall_s``
    are required. ``energy`` and ``energy_err`` may be ``null`` or absent (a
    run that printed no energy) and ``timers`` defaults to empty. Blank lines
    are skipped. Unknown keys are ignored.

    Raises
    ------
    ValueError
        Naming the file and line, when a line is not a JSON object, lacks a
        required field, or the file holds no record.
    """
    p = Path(path)
    out: list[RunRecord] = []
    with p.open() as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError as exc:
                msg = f"{p}:{lineno}: not JSON ({exc.msg})"
                raise ValueError(msg) from exc
            if not isinstance(obj, dict):
                msg = f"{p}:{lineno}: a record is a JSON object, got {type(obj).__name__}"
                raise ValueError(msg)
            missing = [k for k in _REQUIRED if obj.get(k) is None]
            if missing:
                msg = f"{p}:{lineno}: record lacks {missing}"
                raise ValueError(msg)
            timers = obj.get("timers") or {}
            if not isinstance(timers, dict):
                msg = f"{p}:{lineno}: timers is an object of name to seconds"
                raise ValueError(msg)
            out.append(
                RunRecord(
                    case=str(obj["case"]),
                    layout=str(obj["layout"]),
                    walkers=int(obj["walkers"]),
                    crowds=int(obj["crowds"]),
                    nodes=int(obj["nodes"]),
                    wall_s=float(obj["wall_s"]),
                    energy=_opt(obj.get("energy")),
                    energy_err=_opt(obj.get("energy_err")),
                    timers={str(k): float(v) for k, v in timers.items()},
                )
            )
    if not out:
        msg = f"{p} holds no run record"
        raise ValueError(msg)
    return out


def _spread(values: Sequence[float]) -> float:
    """Sample standard deviation; 0 for a single value."""
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


@dataclass
class ScalingSeries:
    """Scaling of one ``(case, layout)`` over node counts.

    Every array has one entry per node count, ascending. The ``_sd`` arrays
    are sample standard deviations over the repeats, 0 where a node count has
    one run.
    """

    case: str
    layout: str
    kind: str
    nodes: np.ndarray
    wall_s: np.ndarray
    wall_sd: np.ndarray
    speedup: np.ndarray
    speedup_sd: np.ndarray
    efficiency: np.ndarray
    efficiency_sd: np.ndarray
    repeats: np.ndarray

    @property
    def label(self) -> str:
        return f"{self.case} {self.layout}"


def scaling_series(
    records: Iterable[RunRecord], *, kind: str = "strong", case: str | None = None
) -> list[ScalingSeries]:
    """Group records by ``(case, layout)`` and reduce the repeats per node count.

    With ``T0`` the mean wall time at the smallest node count ``n0`` of the
    series and ``T`` the wall time of one run at ``n`` nodes:

    - ``kind="strong"`` (fixed work): speedup ``T0 / T``, efficiency
      ``speedup * n0 / n``.
    - ``kind="weak"`` (work grows with nodes): efficiency ``T0 / T``, scaled
      speedup ``efficiency * n / n0``.

    Mean and spread are taken over the per-run ratios, so the bar of the
    first point is the spread of the baseline itself. The function does not
    check that walkers stay fixed (strong) or grow with nodes (weak); that is
    the caller's choice of records.

    Parameters
    ----------
    records
        Run records, repeats included.
    kind
        ``"strong"`` or ``"weak"``.
    case
        Keep this case only.

    Raises
    ------
    ValueError
        On an unknown ``kind`` or when no record is left.
    """
    if kind not in _KINDS:
        msg = f"kind is one of {_KINDS}, got {kind!r}"
        raise ValueError(msg)
    groups: dict[tuple[str, str], dict[int, list[float]]] = {}
    for r in records:
        if case is not None and r.case != case:
            continue
        groups.setdefault((r.case, r.layout), {}).setdefault(r.nodes, []).append(r.wall_s)
    if not groups:
        msg = "no run record to scale" + (f" for case {case!r}" if case else "")
        raise ValueError(msg)
    out = []
    for (name, layout), by_nodes in groups.items():
        nodes = np.asarray(sorted(by_nodes), dtype=float)
        walls = [np.asarray(by_nodes[int(n)], dtype=float) for n in nodes]
        t0 = walls[0].mean()
        ratio = [t0 / w for w in walls]
        scale = nodes / nodes[0]
        if kind == "strong":
            speed = list(ratio)
            eff = [r / s for r, s in zip(ratio, scale, strict=True)]
        else:
            eff = list(ratio)
            speed = [r * s for r, s in zip(ratio, scale, strict=True)]
        out.append(
            ScalingSeries(
                case=name,
                layout=layout,
                kind=kind,
                nodes=nodes.astype(np.int64),
                wall_s=np.asarray([w.mean() for w in walls]),
                wall_sd=np.asarray([_spread(w) for w in walls]),
                speedup=np.asarray([s.mean() for s in speed]),
                speedup_sd=np.asarray([_spread(s) for s in speed]),
                efficiency=np.asarray([e.mean() for e in eff]),
                efficiency_sd=np.asarray([_spread(e) for e in eff]),
                repeats=np.asarray([len(w) for w in walls], dtype=np.int64),
            )
        )
    return out


def timer_series(
    records: Iterable[RunRecord], timer: str, *, case: str | None = None
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Seconds of one timer against walker count, per layout.

    Returns
    -------
    dict
        ``layout -> (walkers, mean seconds, sample standard deviation)`` with
        walkers ascending. Records without the timer are left out, and a
        layout none of whose records hold it is absent.
    """
    groups: dict[str, dict[int, list[float]]] = {}
    for r in records:
        if (case is not None and r.case != case) or timer not in r.timers:
            continue
        groups.setdefault(r.layout, {}).setdefault(r.walkers, []).append(r.timers[timer])
    out = {}
    for layout, by_w in groups.items():
        w = sorted(by_w)
        out[layout] = (
            np.asarray(w, dtype=np.int64),
            np.asarray([np.mean(by_w[k]) for k in w]),
            np.asarray([_spread(by_w[k]) for k in w]),
        )
    return out
