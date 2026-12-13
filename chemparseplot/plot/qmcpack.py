# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""Figures for QMCPACK runs.

Every function takes the records of :mod:`chemparseplot.parse.qmcpack` or
plain arrays and returns a :class:`matplotlib.figure.Figure`; none reads a
file. Colour is never the only channel: series also differ in marker or line
style, and bars that mean different things differ in hatch.

Encodings shared by the figures:

- teal, circles, solid: the measurement (energy trace, wall time, a timer)
- magenta, squares: an estimate derived from it (block means, a fit)
- coral: a decision or a cost (equilibration cut, proposed points, slower)
- sky, dashed: a reference (ideal scaling, trial energy)

```{versionadded} 1.15.0
```
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from chemparseplot.parse.qmcpack.blocking import BlockingResult, reblock
from chemparseplot.parse.qmcpack.records import (
    RunRecord,
    ScalingSeries,
    timer_series,
)
from chemparseplot.parse.qmcpack.scalars import ScalarSeries
from chemparseplot.parse.qmcpack.timers import PATH_SEP, TimerNode, diff_timers
from chemparseplot.plot.theme import RUHI_COLORS, publication_style

__all__ = [
    "plot_energy_trace",
    "plot_population",
    "plot_scaling_panels",
    "plot_timer_diff",
    "plot_timer_icicle",
    "plot_timers_by_walkers",
    "plot_timestep_extrapolation",
    "timer_layout",
]

MEASURED = RUHI_COLORS["teal"]
DERIVED = RUHI_COLORS["magenta"]
REFERENCE = RUHI_COLORS["sky"]
DECISION = RUHI_COLORS["coral"]
NEUTRAL = "#6b6b6b"

_MARKERS = ("o", "s", "^", "D", "v", "P", "X")
_COLORS = (MEASURED, DERIVED, REFERENCE, DECISION, NEUTRAL)
# Tints of the icicle rows, cycled by depth.
_DEPTH_FILL = ("#cfe3e0", "#e3eef5", "#f3e3ee", "#f6efd9")
_ENERGY_LABEL = "local energy (Ha)"
_PATH_TAIL = 3


def _style() -> None:
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path"})


def _series_style(i: int) -> dict:
    return {"color": _COLORS[i % len(_COLORS)], "marker": _MARKERS[i % len(_MARKERS)]}


def timer_layout(root: TimerNode) -> list[tuple[str, int, float, float, TimerNode]]:
    """Place every node of a timer tree for an icicle view.

    Returns
    -------
    list of ``(path, depth, x0, width, node)``
        ``width`` is the inclusive seconds of the node. Children start at
        the ``x0`` of their parent and follow each other in print order, so
        the uncovered right end of a parent is its exclusive time.
    """
    out = []

    def place(node: TimerNode, path: str, depth: int, x0: float) -> None:
        out.append((path, depth, x0, node.inclusive_s, node))
        x = x0
        for child in node.children:
            place(child, f"{path}{PATH_SEP}{child.name}", depth + 1, x)
            x += child.inclusive_s

    place(root, root.name, 0, 0.0)
    return out


@publication_style()
def plot_timer_icicle(
    root: TimerNode,
    *,
    title: str | None = None,
    highlight: Sequence[str] = (),
    label_min_fraction: float = 0.04,
) -> Figure:
    """Icicle (top-down flame) view of one timer tree.

    One row per stack level, the root on top. The width of a box is the
    inclusive time of the timer; the part of a box with nothing below it is
    its exclusive time. Boxes follow the order QMCPACK prints, which is not
    call order.

    Parameters
    ----------
    root
        Tree from :func:`chemparseplot.parse.qmcpack.read_timers`.
    title
        Text above the axes.
    highlight
        Substrings; a timer whose name holds one (case ignored) is drawn in
        coral with a heavier edge.
    label_min_fraction
        Boxes narrower than this fraction of the root carry no name.
    """
    _style()
    boxes = timer_layout(root)
    total = root.inclusive_s
    if total <= 0:
        msg = f"timer {root.name!r} has no inclusive time to draw"
        raise ValueError(msg)
    depth = max(d for _, d, *_ in boxes)
    wanted = [h.lower() for h in highlight]
    fig, ax = plt.subplots(figsize=(9.0, 0.42 * (depth + 1) + 1.3), layout="constrained")
    for _, d, x0, width, node in boxes:
        marked = any(h in node.name.lower() for h in wanted)
        ax.add_patch(
            Rectangle(
                (x0, d),
                width,
                0.92,
                facecolor=DECISION if marked else _DEPTH_FILL[d % len(_DEPTH_FILL)],
                edgecolor=NEUTRAL if marked else "white",
                linewidth=1.2 if marked else 0.5,
                gid=node.name,
            )
        )
        if width / total >= label_min_fraction:
            room = int(width / total * 110)
            name = node.name if len(node.name) <= room else node.name.split("::")[-1]
            if len(name) > room:
                name = name[: max(room - 1, 1)] + "."
            ax.text(
                x0 + width / 2,
                d + 0.46,
                name,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if marked else "black",
                clip_on=True,
            )
    ax.set_xlim(0, total)
    ax.set_ylim(depth + 1.05, -0.1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("inclusive seconds")
    top = ax.secondary_xaxis(
        "top", functions=(lambda s: 100 * s / total, lambda p: p * total / 100)
    )
    top.set_xlabel(f"per cent of {root.name}")
    if title:
        fig.suptitle(title, x=0.02, ha="left", fontsize=11)
    return fig


def _short(path: str) -> str:
    parts = path.split(PATH_SEP)
    if len(parts) <= _PATH_TAIL:
        return path
    return "..." + PATH_SEP + PATH_SEP.join(parts[-_PATH_TAIL:])


@publication_style()
def plot_timer_diff(
    before: TimerNode,
    after: TimerNode,
    *,
    labels: tuple[str, str] = ("before", "after"),
    top: int = 20,
    min_delta_s: float = 0.0,
) -> Figure:
    """Where two runs differ, as bars of ``after - before`` INCLUSIVE seconds.

    Nodes are matched by path (:func:`chemparseplot.parse.qmcpack.diff_timers`)
    and ranked by the size of the change, largest on top. Exclusive time is
    not drawn and cannot be asked for: it is not comparable when the two
    trees differ in shape. A timer added inside a region moves seconds from
    the exclusive column of the parent to the child, and the parent then
    reads faster with no change in cost. This is a measured trap, not a
    hypothetical one. Inclusive time of a matched path covers the same
    region in both runs.

    A path held by one run only is drawn hatched and open, and its bar is
    the whole inclusive time of that timer, so it is a change of tree shape
    before it is a change of cost. Because inclusive times nest, a change in
    a leaf shows again in each of its parents; read the deepest row.

    Parameters
    ----------
    before, after
        Trees of the two runs.
    labels
        Names of the two runs for the axis and the annotations.
    top
        Number of rows drawn.
    min_delta_s
        Rows that changed by less are left out.

    Raises
    ------
    ValueError
        When no row is left to draw.
    """
    _style()
    rows = [
        d
        for d in diff_timers(before, after)
        if d.delta_s != 0.0 and abs(d.delta_s) >= min_delta_s
    ]
    rows.sort(key=lambda d: -abs(d.delta_s))
    rows = rows[:top]
    if not rows:
        msg = f"no timer differs by more than {min_delta_s} s between the two runs"
        raise ValueError(msg)
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.0, 0.32 * len(rows) + 1.6), layout="constrained")
    span = max(abs(d.delta_s) for d in rows) or 1.0
    for yi, d in zip(y, rows, strict=True):
        color = DECISION if d.delta_s > 0 else MEASURED
        ax.barh(
            yi,
            d.delta_s,
            height=0.7,
            color=color if d.matched else "white",
            edgecolor=color,
            hatch=None if d.matched else "////",
            linewidth=1.0,
            gid=d.path,
        )
        if d.matched:
            note = f"{d.before_s:.3g} to {d.after_s:.3g} s"
            if d.calls_before != d.calls_after:
                note += f", calls {d.calls_before} to {d.calls_after}"
        else:
            note = f"only in {labels[1] if d.before_s is None else labels[0]}"
        ax.annotate(
            note,
            (d.delta_s, yi),
            xytext=(4 if d.delta_s >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if d.delta_s >= 0 else "right",
            va="center",
            fontsize=7,
            color=NEUTRAL,
        )
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_yticks(y, [_short(d.path) for d in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-1.45 * span, 1.45 * span)
    ax.set_xlabel(f"inclusive seconds, {labels[1]} less {labels[0]}")
    ax.legend(
        handles=[
            Patch(facecolor=DECISION, edgecolor=DECISION, label=f"slower in {labels[1]}"),
            Patch(facecolor=MEASURED, edgecolor=MEASURED, label=f"faster in {labels[1]}"),
            Patch(facecolor="white", edgecolor=NEUTRAL, hatch="////", label="in one run"),
        ],
        frameon=False,
        fontsize=8,
        loc="lower right",
    )
    return fig


@publication_style()
def plot_energy_trace(
    steps,
    energy,
    *,
    equil: int = 0,
    blocking: BlockingResult | None = None,
    min_blocks: int = 16,
    ylabel: str = _ENERGY_LABEL,
) -> Figure:
    """Energy trace with the equilibration cut, block means and the blocking plateau.

    Left: the series against step, the first ``equil`` samples shaded as
    discarded, the means of the production part in blocks of the plateau
    size, and the mean with its error as a band. Right: the standard error
    against block size with its own uncertainty, the chosen level ringed. A
    curve still rising at the right edge means the run is too short and the
    error a lower bound; the panel says so.

    Parameters
    ----------
    steps, energy
        Step (or block) index and energy, the same length.
    equil
        Number of leading samples to discard.
    blocking
        Result of :func:`chemparseplot.parse.qmcpack.reblock` on
        ``energy[equil:]``; computed when not given.
    min_blocks
        Passed to ``reblock`` when ``blocking`` is not given.
    ylabel
        Label of the energy axis.

    Raises
    ------
    ValueError
        When the lengths differ or ``equil`` leaves too few samples.
    """
    _style()
    t = np.asarray(steps, dtype=float)
    e = np.asarray(energy, dtype=float)
    if t.shape != e.shape or t.ndim != 1:
        msg = f"steps {t.shape} and energy {e.shape} must be equal-length 1-D arrays"
        raise ValueError(msg)
    if not 0 <= equil < e.size:
        msg = f"equil={equil} is outside the {e.size} samples of the series"
        raise ValueError(msg)
    r = blocking if blocking is not None else reblock(e[equil:], min_blocks=min_blocks)
    if r.n != e.size - equil:
        msg = (
            f"blocking covers {r.n} samples and the series has {e.size - equil} "
            f"after equil={equil}"
        )
        raise ValueError(msg)

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(9.0, 3.6), width_ratios=(2.2, 1.0), layout="constrained"
    )
    a1.plot(t, e, "-", color=MEASURED, lw=0.7, alpha=0.75, label="per step", gid="trace")
    if equil:
        a1.axvspan(t[0], t[equil], color=DECISION, alpha=0.12, lw=0, gid="equilibration")
        a1.axvline(
            t[equil], color=DECISION, ls="--", lw=1.0, label=f"cut at {t[equil]:g}"
        )
    size = r.block_size
    n_full = (r.n // size) * size
    prod_t, prod_e = t[equil : equil + n_full], e[equil : equil + n_full]
    bt = prod_t.reshape(-1, size).mean(axis=1)
    be = prod_e.reshape(-1, size).mean(axis=1)
    a1.plot(
        bt,
        be,
        ls="none",
        marker="s",
        ms=3.5,
        color=DERIVED,
        label=f"means of {size}",
        gid="block-means",
    )
    a1.axhspan(r.mean - r.error, r.mean + r.error, color=DERIVED, alpha=0.2, lw=0)
    a1.axhline(r.mean, color=DERIVED, lw=1.0)
    a1.set_xlabel("step")
    a1.set_ylabel(ylabel)
    a1.legend(frameon=False, fontsize=8, ncols=3, loc="upper right")
    a1.set_title(
        f"{r.mean:.6f} +/- {r.error:.2g}, tau_int {r.tau_int:.3g} samples",
        fontsize=9,
        loc="left",
    )

    a2.errorbar(
        r.block_sizes,
        r.errors,
        yerr=r.error_errors,
        color=MEASURED,
        marker="o",
        ms=4,
        lw=1.0,
        capsize=2,
    )
    a2.plot(
        [r.block_size],
        [r.error],
        ls="none",
        marker="o",
        ms=11,
        mfc="none",
        mec=DECISION,
        mew=1.6,
        gid="plateau",
    )
    a2.axhline(r.error, color=DECISION, ls="--", lw=0.9)
    a2.set_xscale("log", base=2)
    a2.set_xlabel("block size (samples)")
    a2.set_ylabel("standard error")
    a2.set_title(
        "plateau" if r.converged else "no plateau: lower bound", fontsize=9, loc="left"
    )
    return fig


@publication_style()
def plot_population(series: ScalarSeries, *, equil: int = 0) -> Figure:
    """Walker population and trial energy against step, from a ``dmc.dat``.

    Top: ``NumOfWalkers``. Bottom: ``TrialEnergy`` (dashed) over
    ``LocalEnergy`` (thin). The trial energy steers the population, so a
    drift in one shows in the other. The first ``equil`` steps are shaded.

    Raises
    ------
    KeyError
        When the series lacks ``NumOfWalkers`` or ``TrialEnergy``, as a
        ``scalar.dat`` does; the message lists the columns it has.
    """
    _style()
    walkers, trial = series["NumOfWalkers"], series["TrialEnergy"]
    t = series.index.astype(float)
    if not 0 <= equil < t.size:
        msg = f"equil={equil} is outside the {t.size} steps of the series"
        raise ValueError(msg)
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(7.0, 4.6), sharex=True, layout="constrained"
    )
    a1.plot(t, walkers, "-", color=MEASURED, lw=1.0, gid="walkers")
    a1.set_ylabel("walkers")
    a2.plot(t, series.energy, "-", color=MEASURED, lw=0.7, alpha=0.7, label="local")
    a2.plot(t, trial, "--", color=REFERENCE, lw=1.2, label="trial", gid="trial")
    a2.set_ylabel("energy (Ha)")
    a2.set_xlabel("step")
    a2.legend(frameon=False, fontsize=8, ncols=2)
    if equil:
        for ax in (a1, a2):
            ax.axvspan(t[0], t[equil], color=DECISION, alpha=0.12, lw=0)
            ax.axvline(t[equil], color=DECISION, ls="--", lw=1.0)
    return fig


@publication_style()
def plot_scaling_panels(series: Sequence[ScalingSeries]) -> Figure:
    """Speedup and parallel efficiency against nodes, with bars from repeats.

    Takes the output of :func:`chemparseplot.parse.qmcpack.scaling_series`.
    Left: speedup on log-log axes with the ideal line (for weak scaling the
    scaled speedup). Right: efficiency with the line at 1. Bars are the
    sample standard deviation over repeats; a point with one run has none.
    Each series has its own marker.

    Raises
    ------
    ValueError
        When ``series`` is empty or mixes strong and weak scaling.
    """
    _style()
    if not series:
        msg = "no scaling series to draw"
        raise ValueError(msg)
    kinds = {s.kind for s in series}
    if len(kinds) != 1:
        msg = f"series mix scaling kinds {sorted(kinds)}; draw one kind per figure"
        raise ValueError(msg)
    kind = kinds.pop()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.4, 3.8), layout="constrained")
    lo = min(s.nodes.min() for s in series)
    hi = max(s.nodes.max() for s in series)
    for i, s in enumerate(series):
        st = _series_style(i)
        scale = s.nodes / s.nodes[0]
        for ax, y, sd in (
            (a1, s.speedup, s.speedup_sd),
            (a2, s.efficiency, s.efficiency_sd),
        ):
            ax.errorbar(
                s.nodes,
                y,
                yerr=np.where(s.repeats > 1, sd, 0.0),
                ms=5,
                lw=1.0,
                capsize=2.5,
                label=s.label,
                **st,
            )
        a1.plot(s.nodes, scale, ":", color=REFERENCE, lw=1.0, zorder=0)
    a1.plot([], [], ":", color=REFERENCE, lw=1.0, label="ideal")
    a2.axhline(1.0, color=REFERENCE, ls=":", lw=1.0)
    ticks = sorted({int(n) for s in series for n in s.nodes})
    for ax in (a1, a2):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ticks, [str(n) for n in ticks])
        ax.minorticks_off()
        ax.set_xlim(lo / 1.25, hi * 1.25)
        ax.set_xlabel("nodes")
    a1.set_yscale("log", base=2)
    a1.set_ylabel("speedup" if kind == "strong" else "scaled speedup")
    a2.set_ylabel(f"{kind} scaling efficiency")
    a2.set_ylim(0, max(1.1, a2.get_ylim()[1]))
    a1.legend(frameon=False, fontsize=8)
    return fig


@publication_style()
def plot_timestep_extrapolation(
    tau,
    energy,
    energy_err,
    *,
    fit_tau=None,
    fit_mean=None,
    fit_std=None,
    next_tau: Iterable[float] = (),
    ylabel: str = "DMC energy (Ha)",
) -> Figure:
    """DMC energy against time step with a caller's fit and proposed next points.

    The points carry their error bars. The fit is not computed here: the
    caller passes its mean and standard deviation on a grid of time steps,
    drawn as a line with a band of one standard deviation on either side.
    Each proposed time step is a dashed vertical line with a triangle on the
    fit (on the axis when there is no fit). The time-step axis starts at 0,
    where the extrapolated energy is read.

    Parameters
    ----------
    tau, energy, energy_err
        Measured time steps (1/Ha), energies and their standard errors.
    fit_tau, fit_mean, fit_std
        Grid, mean and standard deviation of the fit; give all three or none.
    next_tau
        Time steps proposed for the next runs.
    ylabel
        Label of the energy axis.

    Raises
    ------
    ValueError
        When array lengths differ or the fit is given in part.
    """
    _style()
    x = np.asarray(tau, dtype=float)
    y = np.asarray(energy, dtype=float)
    dy = np.asarray(energy_err, dtype=float)
    if not (x.shape == y.shape == dy.shape) or x.ndim != 1 or x.size == 0:
        msg = f"tau {x.shape}, energy {y.shape} and energy_err {dy.shape} must match"
        raise ValueError(msg)
    fit = [
        None if a is None else np.asarray(a, dtype=float)
        for a in (fit_tau, fit_mean, fit_std)
    ]
    given = [a is not None for a in fit]
    if any(given) and not all(given):
        msg = "give fit_tau, fit_mean and fit_std together or none of them"
        raise ValueError(msg)
    if all(given) and not (fit[0].shape == fit[1].shape == fit[2].shape):
        msg = "fit_tau, fit_mean and fit_std must have one shape"
        raise ValueError(msg)
    proposed = np.asarray(list(next_tau), dtype=float)

    fig, ax = plt.subplots(figsize=(5.4, 3.9), layout="constrained")
    if all(given):
        order = np.argsort(fit[0])
        ft, fm, fs = (a[order] for a in fit)
        ax.fill_between(ft, fm - fs, fm + fs, color=DERIVED, alpha=0.2, lw=0, gid="band")
        ax.plot(ft, fm, "-", color=DERIVED, lw=1.4, label="fit, 1 sd band", gid="fit")
    ax.errorbar(
        x,
        y,
        yerr=dy,
        ls="none",
        marker="o",
        ms=5,
        color=MEASURED,
        capsize=3,
        label="measured",
    )
    for i, p in enumerate(proposed):
        ax.axvline(p, color=DECISION, ls="--", lw=0.9)
        if all(given):
            ax.plot(
                [p],
                [np.interp(p, ft, fm)],
                ls="none",
                marker="^",
                ms=8,
                mfc="white",
                mec=DECISION,
                mew=1.5,
                label="proposed" if i == 0 else None,
                gid="proposed",
            )
        else:
            ax.plot(
                [p],
                [0.0],
                transform=ax.get_xaxis_transform(),
                ls="none",
                marker="^",
                ms=8,
                mfc="white",
                mec=DECISION,
                mew=1.5,
                clip_on=False,
                label="proposed" if i == 0 else None,
                gid="proposed",
            )
    right = max([x.max(), *proposed.tolist(), *(fit[0].tolist() if all(given) else [])])
    ax.set_xlim(0.0, 1.06 * right)
    ax.set_xlabel("time step (1/Ha)")
    ax.set_ylabel(ylabel)
    ax.ticklabel_format(axis="y", useOffset=False)
    ax.legend(frameon=False, fontsize=8)
    return fig


@publication_style()
def plot_timers_by_walkers(
    records: Sequence[RunRecord],
    *,
    timers: Sequence[str] | None = None,
    case: str | None = None,
    ncols: int = 3,
) -> Figure:
    """Small multiples: one panel per timer, seconds against walker count.

    Every panel has its own seconds axis, since timers differ by orders of
    magnitude; the walker axis is shared and logarithmic. One line per
    layout, each with its own marker, with the sample standard deviation
    over repeats as bars.

    Parameters
    ----------
    records
        Run records with ``timers``.
    timers
        Names to draw, in this order. By default every timer the records
        hold, the largest mean first.
    case
        Keep this case only.
    ncols
        Panels per row.

    Raises
    ------
    ValueError
        When the records hold none of the timers.
    """
    _style()
    kept = [r for r in records if case is None or r.case == case]
    if timers is None:
        seen: dict[str, list[float]] = {}
        for r in kept:
            for name, seconds in r.timers.items():
                seen.setdefault(name, []).append(seconds)
        names = sorted(seen, key=lambda n: -float(np.mean(seen[n])))
    else:
        names = list(timers)
    panels = [(n, timer_series(kept, n)) for n in names]
    panels = [(n, s) for n, s in panels if s]
    if not panels:
        msg = "the run records hold none of the timers" + (
            f" {names}" if timers is not None else ""
        )
        raise ValueError(msg)
    layouts = sorted({layout for _, s in panels for layout in s})
    ncols = max(1, min(ncols, len(panels)))
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(3.0 * ncols, 2.4 * nrows + 0.4),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    for ax, (name, by_layout) in zip(axes.flat, panels, strict=False):
        for layout, (w, mean, sd) in by_layout.items():
            ax.errorbar(
                w,
                mean,
                yerr=sd,
                ms=4,
                lw=1.0,
                capsize=2,
                label=layout,
                **_series_style(layouts.index(layout)),
            )
        ax.set_title(name, fontsize=8, loc="left")
        ax.set_xscale("log", base=2)
        ax.set_ylim(bottom=0)
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    fig.supxlabel("walkers", fontsize=9)
    fig.supylabel("seconds", fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    by = dict(zip(labels, handles, strict=True))
    for ax in axes.flat[1 : len(panels)]:
        h, lab = ax.get_legend_handles_labels()
        by.update({k: v for k, v in zip(lab, h, strict=True) if k not in by})
    fig.legend(
        [by[k] for k in layouts if k in by],
        [k for k in layouts if k in by],
        frameon=False,
        fontsize=8,
        loc="outside upper right",
        ncols=len(layouts),
    )
    return fig
