# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Landfold FES figures via the same GP landscape as NEB.

The fit target is the observation cloud, not a clipped histogram of
``F``. Default: occupied-bin log-density
``z = -kT ln(rho/rhomax)`` (invert after the counts, never clip to
``fmax`` before the GP). ``on="free-energy"`` uses landfold's ``F``
grid instead. A raw ``(s1, s2, z)`` cloud (frames, landmarks, or
minima energies) is ``cloud_observations``.

Those points go to :func:`chemparseplot.plot.neb.plot_landscape_surface`
(``project_path=False``). Default kernel ``grad_imq``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from chemparseplot.parse.landfold import load_fes_result
from chemparseplot.parse.types import LandfoldFesResult
from chemparseplot.plot.fes import grid_values, plot_fes_grid
from chemparseplot.plot.neb import (
    SurfaceFitConfig,
    landscape_colorbar,
    plot_landscape_surface,
)
from chemparseplot.plot.representation import plot_energy
from chemparseplot.plot.representer import (
    coalesce_sites,
    farthest_indices,
)
from chemparseplot.plot.theme import RUHI_THEME, publication_style

__all__ = [
    "cloud_observations",
    "fes_observations",
    "plot_energy",
    "plot_fes",
    "plot_fes_grid",
]

log = logging.getLogger(__name__)
_MIN_SITES = 2
_UNIT_TOL = 1e-12
_CSV_UNIT = 1e-8


def _validate_fmax(fmax: float | None) -> None:
    if fmax is None:
        return
    if not np.isfinite(fmax) or fmax <= 0.0:
        msg = "fmax must be finite and > 0"
        raise ValueError(msg)


def cloud_observations(
    s1,
    s2,
    z,
    grad_s1=None,
    grad_s2=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Raw map points as GP observations (frames, landmarks, or energies)."""
    s1 = np.asarray(s1, dtype=float).reshape(-1)
    s2 = np.asarray(s2, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)
    if s1.shape != s2.shape or s1.shape != z.shape:
        msg = "cloud s1, s2, and z must have the same length"
        raise ValueError(msg)
    keep = np.isfinite(s1) & np.isfinite(s2) & np.isfinite(z)
    if (grad_s1 is None) != (grad_s2 is None):
        msg = "Provide both gradient components or neither"
        raise ValueError(msg)
    g1 = g2 = None
    if grad_s1 is not None and grad_s2 is not None:
        g1 = np.asarray(grad_s1, dtype=float).reshape(-1)
        g2 = np.asarray(grad_s2, dtype=float).reshape(-1)
        if g1.shape != s1.shape or g2.shape != s1.shape:
            msg = "cloud gradients must match s1/s2/z"
            raise ValueError(msg)
        keep = keep & np.isfinite(g1) & np.isfinite(g2)
        g1, g2 = g1[keep], g2[keep]
    if not np.any(keep):
        msg = "cloud has no finite observations to fit"
        raise ValueError(msg)
    return s1[keep], s2[keep], g1, g2, z[keep]


def _slopes(z: np.ndarray, coordinates: np.ndarray, axis: int) -> np.ndarray:
    """Use central differences or a one-sided difference at a mask edge."""
    along = np.moveaxis(z, axis, -1)
    central = np.gradient(along, coordinates, axis=-1)
    adjacent = np.diff(along, axis=-1) / np.diff(coordinates)
    left = np.pad(adjacent, ((0, 0), (1, 0)), constant_values=np.nan)
    right = np.pad(adjacent, ((0, 0), (0, 1)), constant_values=np.nan)
    one_sided = np.where(np.isfinite(left), left, right)
    return np.moveaxis(np.where(np.isfinite(central), central, one_sided), -1, axis)


def fes_observations(
    fes_result: LandfoldFesResult,
    *,
    on: str = "density",
    floor: float = 0.006,
    fmax: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray]:
    """Collect all supported cells and, where possible, both lattice slopes.

    On a dense grid the slopes use central differences. At a mask edge
    they use a direct neighbor. If either slope cannot be measured at any
    site the whole table uses a value-only model, preserving isolated cells.
    """
    z = grid_values(fes_result, on=on, floor=floor, fmax=fmax)
    keep = np.isfinite(z)
    iy, ix = np.nonzero(keep)
    dx = dy = None
    if min(z.shape) >= _MIN_SITES:
        gx = _slopes(z, fes_result.x, 1)[keep]
        gy = _slopes(z, fes_result.y, 0)[keep]
        if np.isfinite(gx).all() and np.isfinite(gy).all():
            dx, dy = gx, gy
    return fes_result.x[ix], fes_result.y[iy], dx, dy, z[keep]


def _axis_pitch(axis, *, csv):
    """Recognise uniform bin centres at the resolution of their source."""
    if axis.size < _MIN_SITES:
        return None
    step = (axis[-1] - axis[0]) / (axis.size - 1)
    expected = np.linspace(axis[0], axis[-1], axis.size)
    slack = 8 * np.finfo(float).eps * np.max(np.abs(axis))
    # Each centre and the two endpoints can round by half a decimal
    # unit. Landfold falls back to scientific notation for narrow bins.
    if csv and step >= _CSV_UNIT and np.array_equal(axis, np.round(axis, 8)):
        slack += _CSV_UNIT
    if not np.all(np.abs(axis - expected) <= slack):
        return None
    return step


def _fit_indices(grid, s1, s2, count):
    """Break equal cell distances by row order, independently of the grid origin."""
    if grid is not None:
        csv = "source" in grid.metadata
        dx = _axis_pitch(grid.x, csv=csv)
        dy = _axis_pitch(grid.y, csv=csv)
        if dx is not None and dy is not None:
            cells = np.column_stack(
                (np.searchsorted(grid.x, s1), np.searchsorted(grid.y, s2))
            )
            return farthest_indices(cells, count, spacing=(dx, dy))
    return farthest_indices(np.column_stack((s1, s2)), count)


def _reference_groups(points):
    """Collect display coordinates separately from the fit and residuals."""
    groups = {}
    for label, (xs, ys) in (points or {}).items():
        x = np.asarray(xs, dtype=float).ravel()
        y = np.asarray(ys, dtype=float).ravel()
        if x.size != y.size or not np.isfinite(x).all() or not np.isfinite(y).all():
            msg = f"Reference {label} needs paired, finite map coordinates"
            raise ValueError(msg)
        if x.size:
            groups[label] = np.column_stack((x, y))
    return groups


def _mark_references(ax, groups):
    """Name individual structures directly and put group keys below the data."""
    grouped = any(len(xy) > 1 for xy in groups.values())
    ink = "#122e3e"
    xmid = np.mean(ax.get_xlim())
    ymid = np.mean(ax.get_ylim())
    markers = "D^osvP"
    for i, (label, xy) in enumerate(groups.items()):
        ax.scatter(
            *xy.T,
            marker=markers[i % len(markers)],
            s=38,
            edgecolor=ink,
            facecolor="white",
            linewidth=1.2,
            label=label,
            zorder=50,
        )
        if not grouped:
            x, y = xy[0]
            ax.annotate(
                label,
                (x, y),
                xytext=(8 if x < xmid else -8, 6 if y < ymid else -6),
                textcoords="offset points",
                ha="left" if x < xmid else "right",
                va="bottom" if y < ymid else "top",
                fontsize=9,
                fontweight="bold",
                color=ink,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none"},
                zorder=51,
            )
    if grouped:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncols=min(len(groups), 3),
            frameon=False,
            fontsize=8,
        )


@publication_style()
def plot_fes(
    fes_result: LandfoldFesResult | Mapping[str, Any] | None = None,
    *,
    on: str = "density",
    floor: float = 0.006,
    cloud: tuple | None = None,
    xlabel: str = r"$s_1$",
    ylabel: str = r"$s_2$",
    clabel: str | None = None,
    fmax: float | None = None,
    points: dict[str, tuple] | None = None,
    method: str = "grad_imq",
    surface_fit: SurfaceFitConfig | Mapping[str, Any] | None = None,
    rbf_smooth: float | None = None,
    n_inducing: int | None = None,
    show_pts: bool = False,
    support_radius: float | None = None,
    figsize: tuple[float, float] = (5.6, 4.8),
    dpi: int = 170,
    return_surface: bool = False,
):
    """GP landscape of a landfold FES (same stack as NEB visuals).

    Parameters
    ----------
    fes_result
        ``landfold.fes.v1`` mapping or typed result. Ignored when
        *cloud* is set.
    on
        ``density`` (default): fit unclipped ``-kT ln(rho/rhomax)``.
        ``free-energy``: fit landfold's ``F`` grid.
    cloud
        ``(s1, s2, z)`` or ``(s1, s2, z, grad_s1, grad_s2)`` for frames,
        landmarks, or minima energies.
    method
        ``rgpycrumbs.surfaces`` name. The default ``grad_imq`` uses values
        and both slope components. A value-only cloud or a sparse grid
        without paired slopes uses ``imq`` for the entire fit. Choose
        ``grid`` to render only observed bins.
    points
        Map reference names to pairs of coordinates or paired arrays.
        Fitted surfaces extend to the references. They contribute neither
        observations nor gradients to the fit.
    surface_fit
        Default thins the cloud to 300 fit points. The markers, distance mask
        and colour scale use all retained observations.
    return_surface
        Return ``(figure, surface)`` with the evaluated field, distance to data
        and signed residuals at every displayed observation. The residuals
        include training sites and cannot estimate generalization error.
    support_radius
        Fade fitted cells beyond this distance from an observation, in plane units.
    """
    _validate_fmax(fmax)
    if method == "grid":
        if return_surface:
            msg = "The native grid has no fitted surface to evaluate"
            raise ValueError(msg)
        if fes_result is None or cloud is not None:
            msg = "The grid method needs a Landfold grid"
            raise ValueError(msg)
        return plot_fes_grid(
            fes_result,
            on=on,
            floor=floor,
            fmax=fmax,
            xlabel=xlabel,
            ylabel=ylabel,
            clabel=clabel,
            points=points,
            figsize=figsize,
            dpi=dpi,
        )
    kt = 1.0
    result = None
    if cloud is not None:
        if len(cloud) not in (3, 5):
            msg = "cloud must be (s1, s2, z) or (s1, s2, z, grad_s1, grad_s2)"
            raise ValueError(msg)
        s1, s2, g1, g2, z = cloud_observations(*cloud)
        if g1 is None and method.startswith("grad_"):
            method = "rbf"
    elif fes_result is not None:
        result = (
            fes_result
            if isinstance(fes_result, LandfoldFesResult)
            else load_fes_result(fes_result)
        )
        kt = result.kt
        s1, s2, g1, g2, z = fes_observations(result, on=on, floor=floor, fmax=fmax)
    else:
        msg = "plot_fes needs fes_result or cloud"
        raise ValueError(msg)
    if g1 is None and method.startswith("grad_"):
        log.warning("Incomplete slope support. Fitting all observed values with IMQ.")
        method = "imq"
    if cloud is not None:
        s1, s2, g1, g2, z, _ = coalesce_sites(s1, s2, z, g1, g2)
    if s1.size < _MIN_SITES:
        msg = "representer needs at least two distinct sites"
        raise ValueError(msg)
    fit = (
        surface_fit
        if isinstance(surface_fit, SurfaceFitConfig)
        else SurfaceFitConfig.from_mapping(surface_fit)
        if surface_fit is not None
        else SurfaceFitConfig(auto_thin=True, max_surface_points=300)
    )
    max_pts = fit.max_surface_points
    if fit.auto_thin and max_pts < _MIN_SITES:
        msg = "max_surface_points must be at least two"
        raise ValueError(msg)
    observations = (s1, s2, z)
    if fit.auto_thin and s1.size > max_pts:
        idx = _fit_indices(result, s1, s2, max_pts)
        s1, s2, z = s1[idx], s2[idx], z[idx]
        if g1 is not None and g2 is not None:
            g1, g2 = g1[idx], g2[idx]
    if rbf_smooth is None:
        span = float(max(np.ptp(s1), np.ptp(s2)))
        rbf_smooth = max(0.1 * span, 1e-3)
    if not np.isfinite(rbf_smooth) or rbf_smooth <= 0:
        msg = "rbf_smooth must be finite and positive"
        raise ValueError(msg)
    groups = _reference_groups(points)
    extra = np.vstack(list(groups.values())) if groups else None
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi, facecolor="white")
    surface = plot_landscape_surface(
        ax,
        s1,
        s2,
        g1,
        g2,
        z,
        method=method,
        rbf_smooth=rbf_smooth,
        project_path=False,
        extra_points=extra,
        cmap=RUHI_THEME.cmap_landscape,
        show_pts=show_pts,
        color_observations=True,
        evaluate_observations=return_surface,
        observations=observations,
        fade_distance_above=support_radius,
        surface_fit=replace(fit, auto_thin=False),
        n_inducing=n_inducing,
        variance_threshold=0.5,
    )
    if groups:
        _mark_references(ax, groups)
    if clabel is None:
        clabel = r"$F/kT$" if abs(kt - 1.0) < _UNIT_TOL else r"$F$"
    landscape_colorbar(ax, clabel)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return (fig, surface) if return_surface else fig
