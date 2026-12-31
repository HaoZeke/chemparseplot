# SPDX-License-Identifier: MIT
"""Draw a Landfold grid directly, preserving empty bins and marginal mass."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from chemparseplot import please_cite
from chemparseplot._numerics import ln_certified, ln_certified_slice, repro_sum
from chemparseplot.parse.types import LandfoldFesResult
from chemparseplot.plot.theme import publication_style

_MIN_CENTERS = 2
_RASTER_THRESHOLD = 40_000


def grid_values(
    grid: LandfoldFesResult, *, on: str, floor: float, fmax: float | None
) -> np.ndarray:
    """Return display values with NaN outside the selected observations.

    For density, subtract the logs before scaling by -kT to avoid underflow.
    A three-column table carries only the supplied free energy.
    """
    if on not in ("density", "free-energy"):
        msg = f"on must be 'density' or 'free-energy', got {on!r}"
        raise ValueError(msg)
    if not np.isfinite(floor) or not 0 <= floor < 1:
        msg = "floor must be in [0, 1)"
        raise ValueError(msg)
    if fmax is not None and (not np.isfinite(fmax) or fmax <= 0):
        msg = "fmax must be finite and > 0"
        raise ValueError(msg)
    rho = grid.density
    peak = rho.max()
    if on == "density" and peak > 0:
        values = np.full(rho.shape, np.nan, dtype=float)
        keep = rho > floor * peak
        with np.errstate(over="raise"):
            values[keep] = grid.kt * (
                ln_certified(float(peak)) - ln_certified_slice(rho[keep])
            )
    else:
        values = grid.free_energy.copy()
        if floor > 0 and peak > 0:
            values[rho <= floor * peak] = np.nan
    if fmax is not None:
        values[values >= fmax] = np.nan
    if not np.isfinite(values).any():
        msg = "landfold FES has no finite cells at these thresholds"
        raise ValueError(msg)
    return values


def _edges(centers: np.ndarray) -> np.ndarray:
    """Midpoint edges with a half-spacing extension at the boundary."""
    if centers.size < _MIN_CENTERS:
        msg = "At least two centers per axis are required to infer bin widths"
        raise ValueError(msg)
    half = np.diff(centers) / 2
    edges = np.r_[centers[0] - half[0], centers[:-1] + half, centers[-1] + half[-1]]
    if not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        msg = "Grid cell boundaries must be finite and distinct"
        raise ValueError(msg)
    return edges


def marginal_masses(grid: LandfoldFesResult) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of the original density in each x bin and each y bin.

    Integrate over bin area, including observations hidden by a display
    threshold. Divide each factor by its maximum to avoid overflow.
    """
    rho = grid.density
    if rho.max() <= 0:
        msg = "Marginal probabilities need a nonzero density column"
        raise ValueError(msg)
    dx, dy = np.diff(_edges(grid.x)), np.diff(_edges(grid.y))
    mass = (rho / rho.max()) * (dx / dx.max())[None, :] * (dy / dy.max())[:, None]
    mass /= repro_sum(mass)
    return (
        np.array([repro_sum(mass[:, j]) for j in range(mass.shape[1])], dtype=float),
        np.array([repro_sum(mass[i, :]) for i in range(mass.shape[0])], dtype=float),
    )


@publication_style()
def plot_fes_grid(
    fes_result: LandfoldFesResult | Mapping[str, Any],
    *,
    on: str = "density",
    floor: float = 0.0,
    fmax: float | None = None,
    xlabel: str = r"$s_1$",
    ylabel: str = r"$s_2$",
    clabel: str | None = None,
    title: str | None = None,
    cmap: str = "magma",
    marginals: bool = True,
    points: Mapping[str, tuple] | None = None,
    figsize: tuple[float, float] = (6.6, 5.6),
    dpi: int = 170,
):
    """Render the measured cells, optional reference sites and marginal mass.

    The color scale uses the file's thermal units. Open space marks bins
    with no observation or a value outside the requested display range.
    No interpolator or alignment library is required.
    """
    # Keep grid_values usable without importing the plotting backend.
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: PLC0415

    grid = LandfoldFesResult.from_mapping(fes_result)
    z = grid_values(grid, on=on, floor=floor, fmax=fmax)
    ex, ey = _edges(grid.x), _edges(grid.y)
    show_mass = marginals and grid.density.max() > 0
    ink, accent = "#172939", "#137b78"
    fig = plt.figure(figsize=figsize, dpi=dpi, layout="constrained", facecolor="white")
    spec = fig.add_gridspec(
        3 if show_mass else 2,
        2 if show_mass else 1,
        height_ratios=[0.21, 1, 0.055] if show_mass else [1, 0.055],
        width_ratios=[1, 0.19] if show_mass else [1],
        hspace=0.035,
        wspace=0.035,
    )
    ax = fig.add_subplot(spec[-2, 0])
    ax.set_facecolor("#edf1f3")
    mesh = ax.pcolormesh(
        ex,
        ey,
        np.ma.masked_invalid(z),
        cmap=cmap,
        shading="flat",
        edgecolors="none",
        rasterized=z.size > _RASTER_THRESHOLD,
    )
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(ex[0], ex[-1]), ylim=(ey[0], ey[-1]))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(6))
    if points:
        for index, (label, (xs, ys)) in enumerate(points.items()):
            ax.scatter(
                xs,
                ys,
                label=label,
                facecolor="white",
                edgecolor=ink,
                linewidth=1.2,
                s=35,
                marker="o^sD"[index % 4],
                zorder=5,
            )
        ax.legend(loc="best", framealpha=0.95, fontsize=8)
    if show_mass:
        px, py = marginal_masses(grid)
        top = fig.add_subplot(spec[0, 0], sharex=ax)
        side = fig.add_subplot(spec[1, 1], sharey=ax)
        top.stairs(px, ex, fill=True, color=accent)
        side.stairs(py, ey, fill=True, orientation="horizontal", color=accent)
        top.set_ylim(0, px.max() * 1.08)
        side.set_xlim(0, py.max() * 1.08)
        top.tick_params(axis="x", bottom=False, labelbottom=False)
        side.tick_params(axis="y", left=False, labelleft=False)
        for panel, axis in ((top, top.yaxis), (side, side.xaxis)):
            panel.tick_params(labelsize=8, length=2)
            axis.set_major_locator(MaxNLocator(2, prune="upper"))
            axis.set_major_formatter(PercentFormatter(1))
            panel.spines[:].set_visible(False)
            panel.grid(axis=axis.axis_name, color="#dce4e6", lw=0.6)
            panel.set_axisbelow(True)
        note = fig.add_subplot(spec[0, 1])
        note.set_axis_off()
        note.text(
            0.5, 0.67, "Bin mass", ha="center", color=accent, fontsize=9, weight="bold"
        )
        note.text(0.5, 0.28, f"$kT$ = {grid.kt:g}", ha="center", color=ink, fontsize=8)
    if title:
        fig.suptitle(title, x=0.02, ha="left", color=ink, weight="bold")
    cax = fig.add_subplot(spec[-1, 0])
    bar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    derived = on == "density" and grid.density.max() > 0
    bar.set_label(clabel or (r"$-kT\,\ln(\rho/\rho_{\max})$" if derived else r"$F$"))
    bar.outline.set_visible(False)
    please_cite()
    return fig
