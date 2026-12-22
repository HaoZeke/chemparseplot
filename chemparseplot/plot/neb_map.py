# SPDX-License-Identifier: MIT
"""Measured NEB paths on a shared RMSD map, energy relief and molecular strip.

The construction uses the endpoint plane of Goswami, MethodsX (2026),
https://doi.org/10.1016/j.mex.2026.103851. The orthographic view preserves
the measured energy of each bead independently of the field fit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import contourpy
import matplotlib as mpl
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from scipy.interpolate import RegularGridInterpolator

from chemparseplot import please_cite
from chemparseplot._geometry import pairwise_distances
from chemparseplot._numerics import blue_norm2_rows
from chemparseplot.parse.eon.contacts import _identity
from chemparseplot.parse.projection import compute_projection_basis, project_to_sd
from chemparseplot.plot.molecule import ELEMENT_COLORS, atom_radii
from chemparseplot.plot.neb import LandscapeSurface, plot_landscape_surface
from chemparseplot.plot.reaction import align_reaction
from chemparseplot.plot.spheres import render_spheres
from chemparseplot.plot.theme import PlotTheme, get_theme

if TYPE_CHECKING:
    from ase import Atoms

_INK = "#112638"
_SLATE = "#3e5867"
_LINE = "#c7d4d7"
_PAPER = get_theme("ruhi", textcolor=_INK, edgecolor=_SLATE, gridcolor=_LINE)
_GOLD = "#ffcc41"
_RED = "#b33223"
_WHITE = "#ffffff"
_VARIANCE_DASHES = {0.05: (7, 3), 0.50: (4, 2), 0.95: (1.4, 2)}
_MIN_BEADS = 3
_MAX_REFS = 3
_SITE_COLORS = (
    "#196cb0",
    "#51bbd4",
    "#8268a5",
    "#da4e2c",
    "#e7a119",
    "#009371",
    "#ca73a3",
    "#5b6976",
)
_ELEMENTS = {
    **ELEMENT_COLORS,
    "C": "#454f5e",
    "H": "#f9fafb",
    "O": "#e03f2e",
    "N": "#287ad3",
    "Br": "#b7562e",
    "Mg": "#78c959",
}
_TERRAIN = LinearSegmentedColormap.from_list(
    "basins",
    [
        "#173056",
        "#21568b",
        "#18889c",
        "#60b8b3",
        "#d0e3c2",
        "#ffdb86",
        "#f79758",
        "#cf4839",
        "#831f45",
    ],
    N=512,
)


@dataclass(frozen=True)
class MapReference:
    """A labelled structure with two endpoint distances in angstrom.

    No energy is assumed for this structure. The comparison can come
    from another method with a different energetic zero.
    """

    label: str
    r: float
    p: float
    atoms: Atoms


@dataclass(frozen=True)
class BandMap:
    """The field, measured coordinates and energies for both views."""

    field: LandscapeSurface
    positions: np.ndarray
    energy: np.ndarray
    samples: np.ndarray
    references: tuple[MapReference, ...]
    reference_xy: np.ndarray
    projected: bool
    support_radius: float | None

    @property
    def highest(self) -> int:
        """Index of the highest interior image, counting the reactant as zero."""
        return 1 + int(np.argmax(self.energy[1:-1]))


def _window(xy):
    low, high = xy.min(axis=0), xy.max(axis=0)
    centre = (low + high) / 2
    span = high - low
    size = max(span[0], span[1] / 0.72)
    if not np.isfinite(size) or size <= 0:
        msg = "The endpoint distances have no spatial extent"
        raise ValueError(msg)
    half = size * np.array([0.62, 0.435])
    return tuple(zip(centre - half, centre + half, strict=True))


def _support(xy, radius):
    if not np.ptp(xy, axis=0).max():
        msg = "All final images occupy the same point in the RMSD plane"
        raise ValueError(msg)
    if radius is None:
        return None
    if not np.isfinite(radius) or radius <= 0:
        msg = "support_radius must be finite and positive in angstrom"
        raise ValueError(msg)
    return float(radius)


def fit_neb_map(
    r,
    p,
    energy,
    *,
    steps=None,
    grad_r=None,
    grad_p=None,
    references=(),
    project_path=True,
    method="rbf",
    rbf_smooth=None,
    fit_last=False,
    n_inducing=None,
    surface_fit=None,
    support_radius=None,
) -> BandMap:
    """Fit one field for the map and relief.

    Supply distances from the same reactant and product for every frame.
    Rows in a step follow bead order. The largest step identifies the final
    path, while negative steps identify extra oracle calls. Energies share
    a single zero at the last band's first bead. Gradient kernels need both
    gradient components in energy units per angstrom. The default RBF needs
    only the energies. Set ``fit_last`` to keep the history as context only.

    The map and relief cover the entire fitted grid. Dashed contours
    indicate relative predictive variance where the model provides it.
    An explicit ``support_radius`` in angstrom masks distant predictions
    for display only. All predictions remain available in the field.
    """
    r, p, energy = (np.asarray(a, dtype=float) for a in (r, p, energy))
    if steps is None:
        steps = np.zeros_like(energy)
    step = np.asarray(steps)
    if (
        r.ndim != 1
        or not r.size
        or not all(
            a.shape == r.shape and np.isfinite(a).all() for a in (r, p, energy, step)
        )
    ):
        msg = "Expected equally sized finite vectors of distances, energies and steps"
        raise ValueError(msg)
    last = step == step.max()
    if step.max() < 0 or np.count_nonzero(last) < _MIN_BEADS:
        msg = "The final band needs two endpoints and an interior image"
        raise ValueError(msg)
    energy = energy - energy[last][0]
    references = tuple(references)
    if len(references) > _MAX_REFS:
        msg = f"A map fits up to {_MAX_REFS} labelled reference structures"
        raise ValueError(msg)
    ref = np.asarray([(s.r, s.p) for s in references], dtype=float).reshape(-1, 2)
    if not np.isfinite(ref).all():
        msg = "Reference structures require finite endpoint distances"
        raise ValueError(msg)
    xy = np.column_stack((r, p))
    basis = None
    if project_path:
        basis = compute_projection_basis(r[last], p[last])
        xy = np.column_stack(project_to_sd(r, p, basis))
        ref = np.column_stack(project_to_sd(ref[:, 0], ref[:, 1], basis))
    xlim, ylim = _window(np.vstack([xy, ref]))
    radius = _support(xy[last], support_radius)
    use = last if fit_last else np.ones_like(last)

    def gradient(component):
        if not method.startswith("grad_"):
            return None
        values = np.asarray(component, dtype=float)
        if values.shape != r.shape or not np.isfinite(values[use]).all():
            msg = "Incomplete projected gradients. Choose an energy-only fit such as rbf."
            raise ValueError(msg)
        return values[use]

    field = plot_landscape_surface(
        None,
        r[use],
        p[use],
        gradient(grad_r),
        gradient(grad_p),
        energy[use],
        step_data=step[use],
        method=method,
        rbf_smooth=rbf_smooth,
        project_path=project_path,
        n_inducing=n_inducing,
        xlim=xlim,
        ylim=ylim,
        basis=basis,
        surface_fit=surface_fit,
        evaluate_observations=True,
    )
    please_cite("rmsd_map")
    return BandMap(
        field, xy[last], energy[last], xy, references, ref, project_path, radius
    )


def _field_display(data):
    field = data.field
    values = field.values
    shown = np.isfinite(values)
    fade = np.ones_like(values)
    if data.support_radius is not None:
        fraction = field.distance / data.support_radius
        shown &= fraction <= 1
        fade = 1 - np.clip((fraction - 0.56) / 0.44, 0, 1)
    if not shown.any():
        msg = "No grid nodes within support_radius. Increase the display radius."
        raise ValueError(msg)
    # The colour bar and the height scale include the full displayed fit.
    limits = np.r_[data.energy, values[shown]]
    lo, hi = limits.min(), limits.max()
    if hi <= lo:
        delta = max(abs(lo) * 1e-6, 1e-6)
        lo, hi = lo - delta, hi + delta
    return np.ma.array(values, mask=~shown), fade, Normalize(lo, hi)


def _variance_lines(surface):
    """Trace isolines on the common grid, lifting each vertex to its fitted energy."""
    variance = surface.relative_variance
    if variance is None:
        return
    x, y = surface.x[0, :], surface.y[:, 0]
    generator = contourpy.contour_generator(x=x, y=y, z=variance, line_type="Separate")
    height = RegularGridInterpolator((y, x), surface.values)
    for level, pattern in _VARIANCE_DASHES.items():
        for traced in generator.lines(level):
            # Interpolation along the outer grid edge can place a contour
            # one floating-point step beyond the closed rectangle.
            points = np.clip(traced, [x[0], y[0]], [x[-1], y[-1]])
            coordinates = np.column_stack((points, height(points[:, ::-1])))
            yield level, pattern, coordinates


def _names(projected):
    if projected:
        return ("Progress  s", "Deviation  d"), ("s", "d")
    return ("RMSD to reactant", "RMSD to product"), ("r", "p")


def _badges(data):
    pos = data.positions
    yield ("o", "#155578", pos[0], "Reactant", 0)
    i = data.highest
    yield ("D", _RED, pos[i], f"Highest image {i}", i)
    for j, (reference, xy) in enumerate(
        zip(data.references, data.reference_xy, strict=True)
    ):
        yield (("*", "P", "X")[j], "#785018", xy, reference.label, None)
    yield ("s", "#116456", pos[-1], "Product", len(pos) - 1)


def _marker(ax, xy, symbol, colour, *, zorder=10):
    size = 175 if symbol == "*" else 77
    ax.scatter(
        *xy,
        s=size,
        marker=symbol,
        color=_GOLD if symbol == "*" else colour,
        edgecolors=_WHITE,
        linewidths=1.55,
        zorder=zorder,
        path_effects=[effects.withStroke(linewidth=3.0, foreground=_INK)],
    )


def _draw_plan(ax, data, field, fade, norm, cmap, theme):
    surface = data.field
    xx, yy = surface.x, surface.y
    ax.set_facecolor("#f3f6f7" if theme is _PAPER else theme.facecolor)
    colour = cmap(norm(field.filled(np.nan)))
    colour[..., 3] *= fade
    dx, dy = xx[0, 1] - xx[0, 0], yy[1, 0] - yy[0, 0]
    ax.imshow(
        colour,
        origin="lower",
        extent=(
            xx.min() - dx / 2,
            xx.max() + dx / 2,
            yy.min() - dy / 2,
            yy.max() + dy / 2,
        ),
        interpolation="bilinear",
        aspect="equal",
        zorder=1,
    )
    levels = np.linspace(norm.vmin, norm.vmax, 24)[1:-1]
    ax.contour(
        xx,
        yy,
        field,
        levels=levels,
        colors=_INK,
        alpha=0.28,
        linewidths=0.48,
        zorder=2,
    )
    for _, pattern, coords in _variance_lines(surface):
        ax.plot(
            *coords[:, :2].T,
            color=_INK,
            lw=1.05,
            ls=(0, pattern),
            zorder=3,
            path_effects=[effects.withStroke(linewidth=2.35, foreground=_WHITE)],
        )
    x, y = data.positions.T
    ax.plot(x[[0, -1]], y[[0, -1]], lw=1.2, ls=":", color=_INK, zorder=4)
    ax.scatter(
        *data.samples.T,
        s=6,
        c="#0b1821",
        linewidths=0,
        alpha=0.37,
        rasterized=True,
        zorder=5,
        label="Samples",
    )
    ax.plot(
        x,
        y,
        color=_INK,
        lw=2.0,
        zorder=6,
        solid_capstyle="round",
        path_effects=[effects.withStroke(linewidth=4.5, foreground=_WHITE)],
    )
    ax.scatter(
        x,
        y,
        s=28,
        color=_WHITE,
        linewidths=1.3,
        edgecolors=_INK,
        zorder=7,
        label="Final band",
    )
    for k, (symbol, colour, xy, _, _) in enumerate(_badges(data)):
        _marker(ax, xy, symbol, colour, zorder=10 + k)
    names, _ = _names(data.projected)
    ax.set_xlabel(names[0] + "  (Å)", labelpad=5)
    ax.set_ylabel(names[1] + "  (Å)", labelpad=5)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_color(theme.gridcolor)
    ax.tick_params(length=3, width=0.7, pad=4)
    _close_up(ax, data, theme)


def _close_up(ax, data, theme):
    """Separate an almost coincident comparison and peak at their true positions."""
    if not data.references:
        return
    top = data.positions[data.highest]
    distances = blue_norm2_rows(data.reference_xy - top)
    j = int(np.argmin(distances))
    gap = distances[j]
    span = np.ptp(data.field.x)
    if gap >= 0.055 * span:
        return
    other = data.reference_xy[j]
    # Choose the least occupied corner of the original field.
    lo = np.array([data.field.x.min(), data.field.y.min()])
    extent = np.array([span, np.ptp(data.field.y)])
    points = (np.vstack([data.samples, data.reference_xy]) - lo) / extent
    corners = np.array([[0.22, 0.79], [0.78, 0.79], [0.22, 0.21], [0.78, 0.21]])
    scores = [blue_norm2_rows(points - c).min() for c in corners]
    left, bottom = corners[np.argmax(scores)] - [0.18, 0.127]
    detail = ax.inset_axes([left, bottom, 0.36, 0.254], zorder=20)
    detail.set_facecolor(theme.facecolor)
    detail.patch.set_alpha(0.95)
    detail.set_aspect("equal", adjustable="box")
    mid = (top + other) / 2
    width = max(gap * 4.1, span * 0.004)
    detail.set_xlim(mid[0] - width, mid[0] + width)
    detail.set_ylim(mid[1] - width / 2, mid[1] + width / 2)
    detail.set_xticks([])
    detail.set_yticks([])
    detail.grid(False)
    for spine in detail.spines.values():
        spine.set_color(theme.gridcolor)
    detail.plot(
        *data.positions.T,
        color=theme.edgecolor,
        alpha=0.85,
        lw=1.3,
        marker="o",
        mfc=theme.facecolor,
        ms=5,
    )
    _marker(detail, top, "D", _RED)
    symbol = ("*", "P", "X")[j]
    _marker(detail, other, symbol, "#785018", zorder=11)
    label = f"Separation  {gap:.4f} Å"
    detail.text(
        0.5,
        0.97,
        label,
        ha="center",
        va="top",
        fontsize=9.6,
        transform=detail.transAxes,
        color=theme.textcolor,
        zorder=12,
        path_effects=[effects.withStroke(linewidth=2.4, foreground=theme.facecolor)],
    )
    ax.annotate(
        "",
        xy=mid,
        xytext=(left + 0.18, bottom + 0.127),
        textcoords="axes fraction",
        arrowprops={"arrowstyle": "-", "shrinkB": 9, "lw": 0.9, "color": theme.edgecolor},
        zorder=8,
    )


def _draw_height(ax, data, field, fade, norm, cmap, unit, theme):
    surface = data.field
    xx, yy = surface.x, surface.y
    _, symbols = _names(data.projected)
    ax.set_proj_type("ortho")
    ax.view_init(elev=27, azim=-63)
    ax.set_box_aspect((np.ptp(xx), np.ptp(yy), 0.62 * np.ptp(xx)), zoom=1.02)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    extent = norm.vmax - norm.vmin
    floor = norm.vmin - 0.09 * extent
    ax.set_zlim(floor, norm.vmax + 0.04 * extent)
    colour = cmap(norm(field.filled(np.nan)))
    colour[..., 3] *= np.where(field.mask, 0, 0.55 + 0.45 * fade)
    mesh = ax.plot_surface(
        xx,
        yy,
        field.filled(np.nan),
        facecolors=colour,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
        rasterized=True,
        zorder=1,
    )
    mesh.set_label("Fitted energy")
    for _, pattern, coords in _variance_lines(surface):
        ax.plot(
            *coords.T,
            color=_INK,
            lw=0.93,
            ls=(0, pattern),
            zorder=2,
            path_effects=[effects.withStroke(linewidth=2.05, foreground=_WHITE)],
        )
    x, y = data.positions.T
    z = data.energy
    ax.plot(x, y, zs=floor, ls=":", lw=1.6, color=theme.edgecolor, zorder=2)
    for u, v, h in zip(x, y, z, strict=True):
        ax.plot(
            [u, u],
            [v, v],
            [floor, h],
            lw=0.56,
            color=theme.edgecolor,
            alpha=0.55,
            zorder=3,
        )
    # The measured polyline is an overlay: no interpolation or added lift.
    ax.plot(x, y, z, lw=4.2, color=_WHITE, zorder=4)
    ax.plot(
        x,
        y,
        z,
        lw=1.9,
        color=_INK,
        marker="o",
        markerfacecolor=_WHITE,
        markeredgewidth=1.2,
        markersize=5,
        zorder=5,
        label="Measured energy",
    )
    for symbol, color, xy, _, j in _badges(data):
        if j is not None:
            ax.plot(
                [xy[0]],
                [xy[1]],
                [z[j]],
                lw=0,
                marker=symbol,
                markerfacecolor=color,
                markeredgecolor=_WHITE,
                markeredgewidth=1.35,
                markersize=8,
                zorder=6,
            )
    for axis, n in zip((ax.xaxis, ax.yaxis, ax.zaxis), (4, 3, 5), strict=True):
        axis.set_major_locator(MaxNLocator(n, prune="both"))
        axis.set_pane_color(
            (0.959, 0.974, 0.979, 1)
            if theme is _PAPER
            else mpl.colors.to_rgba(theme.facecolor)
        )
        axis.line.set_color(theme.edgecolor)
    ax.set_xlabel(f"{symbols[0]}  (Å)", labelpad=0)
    ax.set_ylabel(f"{symbols[1]}  (Å)", labelpad=0)
    ax.set_zlabel(f"Energy  ({unit})", labelpad=3)
    ax.tick_params(pad=0.5, labelsize=9.6)


def _orient(frames, radii):
    """Pick a single proper rotation that reduces atom occlusion across the strip."""
    xyz = np.stack([frame.positions - frame.positions.mean(axis=0) for frame in frames])
    i, j = np.triu_indices(len(radii), k=1)
    diameter = radii[i] + radii[j]
    best, rotation = np.inf, np.eye(3)
    for yaw in (0, -18, 18, -36, 36):
        y = np.deg2rad(yaw)
        c, s = np.cos(y), np.sin(y)
        side = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        for pitch in (0, -18, 18, -34, 34):
            x = np.deg2rad(pitch)
            c, s = np.cos(x), np.sin(x)
            tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            matrix = side @ tilt
            xy = xyz @ matrix[:, :2]
            gap = blue_norm2_rows(xy[:, i] - xy[:, j])
            score = np.sum(np.maximum(0, 1.15 - gap / diameter) ** 2)
            if score < best:
                best, rotation = score, matrix
    for frame in frames:
        frame.positions = frame.positions @ rotation


def _check_path(data, atoms):
    """Check all measured images, including ones outside the printed strip."""
    if len(atoms) != len(data.positions):
        msg = "Supply exactly one geometry for each bead in the final band"
        raise ValueError(msg)
    reference = atoms[0]
    ids = reference.arrays.get("atom_id")
    for image in atoms:
        if not len(image) or not np.isfinite(image.positions).all():
            msg = "Molecular panels need nonempty, finite coordinates"
            raise ValueError(msg)
        if not np.array_equal(reference.numbers, image.numbers) or not np.array_equal(
            ids, image.arrays.get("atom_id")
        ):
            msg = "All images must retain the same atom identities and order"
            raise ValueError(msg)


def _geometry_view(geom, reference):
    """Align the selected views and set a single camera and atomic scale."""
    if any(len(a) < _MIN_BEADS for a in geom):
        # A diatomic has no second principal axis. One basis for the
        # full strip preserves rotations and end-for-end exchanges.
        anchor = geom[reference].positions
        _, _, axes = np.linalg.svd(anchor - anchor.mean(axis=0), full_matrices=True)
        if np.linalg.det(axes) < 0:
            axes[-1] *= -1
        frames = []
        for a in geom:
            if not np.array_equal(a.numbers, geom[0].numbers):
                msg = "Molecular panels must share atom identities"
                raise ValueError(msg)
            b = a.copy()
            xyz = b.positions - b.positions.mean(axis=0)
            b.positions = xyz @ axes.T
            frames.append(b)
    else:
        frames = align_reaction(geom, reference=reference)
    symbols = frames[0].get_chemical_symbols()
    colors = [_ELEMENTS.get(s, "#7b719f") for s in symbols]
    covalent = atom_radii(symbols, scale=1.0)
    radii = np.clip(0.52 * covalent, 0.22, 0.59)
    limit = 1.17 * (covalent[:, None] + covalent[None, :])
    # Cluster sites labelled with noble gases have no covalent sticks.
    noble = np.isin(symbols, ["He", "Ne", "Ar", "Kr", "Xe", "Rn"])
    if noble.all():
        distances = pairwise_distances(frames[reference].positions)
        nonzero = distances[distances > 0]
        if nonzero.size:
            radii[:] = 0.46 * np.min(nonzero)
    limit[noble, :] = limit[:, noble] = 0
    _orient(frames, radii)
    return frames, colors, radii, limit


def _site_colors(frame):
    """Use persistent IDs as the key even when site order differs across files."""
    ids, _ = _identity(frame)
    if len(ids) > len(_SITE_COLORS):
        msg = f"Site colours support at most {len(_SITE_COLORS)} atoms"
        raise ValueError(msg)
    key = dict(zip(sorted(ids), _SITE_COLORS[: len(ids)], strict=True))
    return [key[i] for i in ids]


def _molecules(data, atoms, *, color_by_id=False):
    _check_path(data, atoms)
    key = data.highest
    # The same projection and physical magnification apply to all images.
    geom = [atoms[0], atoms[key], *(r.atoms for r in data.references), atoms[-1]]
    frames, colors, radii, limit = _geometry_view(geom, reference=1)
    if color_by_id:
        colors = _site_colors(atoms[0])
        for ref in data.references:
            if _identity(ref.atoms) != _identity(atoms[0]):
                msg = "Reference panels must follow the same atom IDs as the path"
                raise ValueError(msg)
    # Crop the square rendering with one common window for the whole strip.
    extents = []
    for frame in frames:
        xyz = frame.positions - frame.positions.mean(axis=0)
        extents.append(
            (
                np.min(xyz[:, :2] - radii[:, None], axis=0),
                np.max(xyz[:, :2] + radii[:, None], axis=0),
            )
        )
    size = 2.12 * np.max(np.abs(extents))
    span = np.max(np.diff(np.asarray(extents), axis=1), axis=(0, 1)) * 1.09
    for frame, box in zip(frames, extents, strict=True):
        d = pairwise_distances(frame.positions)
        i, j = np.nonzero(np.triu((d > 0) & (d < limit), k=1))
        rgba = render_spheres(
            frame.positions,
            radii=radii,
            colors=colors,
            bonds=zip(i, j, strict=True),
            bond_radius=0.112,
            width=size,
            size=560,
            samples=2,
        )
        yield rgba, size, np.mean(box, axis=0), span


def _label(value, digits=3):
    if round(float(value), digits) == 0:
        value = 0.0
    return f"{value:.{digits}f}".replace("-", "\N{MINUS SIGN}")


def _panel(fig, bounds, badge, molecule, data, unit, theme):
    left, bottom, width, height = bounds
    symbol, colour, xy, name, bead = badge
    rgba, size, centre, span = molecule
    pos = (left + 0.5 * width, bottom)
    axis = fig.add_axes(
        [left + 0.02 * width, bottom + 0.209 * height, width * 0.96, height * 0.597],
        label=f"Geometry {name} {left:.4f}",
    )
    axis.imshow(
        rgba,
        extent=(-size / 2, size / 2, -size / 2, size / 2),
        interpolation="hanning",
        aspect="equal",
    )
    axis.set_xlim(centre[0] - span[0] / 2, centre[0] + span[0] / 2)
    axis.set_ylim(centre[1] - span[1] / 2, centre[1] + span[1] / 2)
    axis.set_axis_off()
    fig.add_artist(
        Line2D(
            [left + 0.025 * width, left + 0.975 * width],
            [bottom + height, bottom + height],
            transform=fig.transFigure,
            color=theme.gridcolor,
            lw=1,
        )
    )
    x = pos[0]
    h = bottom + height * 0.899
    # Centre the marker and the name as a single unit.
    marker = Line2D(
        [],
        [],
        marker=symbol,
        markeredgecolor=theme.textcolor,
        markeredgewidth=0.7,
        markerfacecolor=_GOLD if symbol == "*" else colour,
        markersize=13 if symbol == "*" else 8,
        linestyle="none",
    )
    fig.legend(
        [marker],
        [name],
        frameon=False,
        loc="center",
        bbox_to_anchor=(x, h),
        handletextpad=0.3,
        handlelength=1.2,
        borderpad=0,
        prop={"size": 12, "weight": "bold"},
    )
    symbols = _names(data.projected)[1]
    description = f"{symbols[0]}  {_label(xy[0])}    {symbols[1]}  {_label(xy[1])} Å"
    fig.text(
        x,
        bottom + height * 0.131,
        description,
        color=theme.edgecolor,
        ha="center",
        va="center",
        size=10.4,
    )
    value = f"{_label(data.energy[bead])} {unit}" if bead is not None else "Reference"
    fig.text(
        x,
        bottom + height * 0.018,
        value,
        color=theme.textcolor,
        ha="center",
        va="center",
        size=13,
        weight="bold",
    )


def _figure_key(fig, data, xx, yy, width, theme):
    three_column_width = 0.6

    def line(**kw):
        return Line2D([], [], color=theme.textcolor, **kw)

    handles = [
        line(marker=".", markersize=8, ls="", label="Samples"),
        line(
            marker="o", markerfacecolor=theme.facecolor, markersize=5, label="Final band"
        ),
        line(ls=":", label="Endpoint line"),
    ]
    if data.field.relative_variance is not None:
        handles.extend(
            line(ls=(0, pattern), label=f"Relative variance  {level:.2f}", lw=1.05)
            for level, pattern in _VARIANCE_DASHES.items()
        )
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(xx + width / 2, yy),
        frameon=False,
        ncol=2 if width < three_column_width else 3,
        fontsize=10.7,
        handlelength=2.5,
        borderpad=0,
        columnspacing=1.2,
        labelspacing=0.55,
    )


def _font():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for face in ("Atkinson Hyperlegible Next", "Atkinson Hyperlegible", "DejaVu Sans"):
        if face in available:
            return face
    return "sans-serif"


def plot_neb_map(
    data: BandMap,
    atoms,
    *,
    title="Nudged elastic band",
    energy_unit="eV",
    show_height: bool = False,
    color_by_id: bool = False,
    cmap=None,
    theme: str | PlotTheme | None = None,
):
    """Draw the plan, optional energy relief and corresponding molecular views.

    Pass geometries in bead order. All geometries, including optional
    references, must have corresponding atom identities and the same order.
    For up to eight sites, set ``color_by_id=True`` to track individual
    atoms using the ``atom_id`` array or their zero-based indices.
    Contacts use a geometric cutoff of 1.17 times the sum of covalent radii.
    No bond order or saddle energy is inferred. The height polyline uses
    measured energies, drawn above the mesh even where that mesh would
    obscure an image. The diamond is the highest *interior* image.

    Pass "ruhi-dark" or a PlotTheme to change the background, type and
    guides. The field, its colour scale and the path symbols are shared
    between views.
    """
    if theme is None or theme == "ruhi":
        theme = _PAPER
    elif isinstance(theme, str):
        theme = get_theme(theme)
    field, fade, norm = _field_display(data)
    palette = mpl.colormaps.get_cmap(cmap) if cmap is not None else _TERRAIN
    with mpl.rc_context(
        {
            "font.family": _font(),
            "font.size": 11,
            "text.color": theme.textcolor,
            "axes.labelcolor": theme.textcolor,
            "axes.labelsize": 12,
            "axes.grid": False,
            "axes.facecolor": theme.facecolor,
            "xtick.color": theme.edgecolor,
            "ytick.color": theme.edgecolor,
            "legend.frameon": False,
            "grid.color": "#c2d0d5" if theme is _PAPER else theme.gridcolor,
            "grid.linewidth": 0.55,
        }
    ):
        fig = plt.figure(
            figsize=(13.6, 10.1) if show_height else (10.4, 10.0),
            layout="none",
            facecolor=theme.facecolor,
        )
        try:
            _compose(
                fig,
                data,
                atoms,
                title,
                energy_unit,
                show_height,
                field,
                fade,
                norm,
                palette,
                color_by_id,
                theme,
            )
        except Exception:
            plt.close(fig)
            raise
        please_cite("rmsd_map")
        return fig


def _compose(
    fig, data, atoms, title, unit, height, field, fade, norm, cmap, color_by_id, theme
):
    margin = 0.04
    fig.text(
        margin, 0.952, title, va="center", size=25, family="STIXGeneral", weight="bold"
    )
    count = len(data.positions)
    fig.text(
        1 - margin,
        0.965 if color_by_id else 0.952,
        f"{len(data.samples):,} samples   /   {count} images",
        ha="right",
        va="center",
        size=11,
        color=theme.edgecolor,
    )
    if color_by_id:
        ids, _ = _identity(atoms[0])
        handles = [
            Line2D([], [], marker="o", linestyle="", color=c, label=str(i), markersize=9)
            for i, c in zip(ids, _site_colors(atoms[0]), strict=True)
        ]
        fig.legend(
            handles=handles,
            loc="center right",
            bbox_to_anchor=(1 - margin, 0.932),
            frameon=False,
            ncol=len(ids),
            fontsize=10.4,
            borderaxespad=0,
            handletextpad=0.25,
            handlelength=1,
            columnspacing=0.8,
            borderpad=0,
        )
    if height:
        left, width, key_x, key_w = 0.081, 0.431, 0.539, 0.425
        plane = [left, 0.444, width, 0.442]
        relief = fig.add_axes(
            [0.519, 0.418, 0.443, 0.493],
            projection="3d",
            computed_zorder=False,
            label="Energy relief",
        )
        _draw_height(relief, data, field, fade, norm, cmap, unit, theme)
        # Shared horizontal energy bar sits between views and molecular strip.
        bar = [0.101, 0.329, 0.395, 0.017]
        _figure_key(fig, data, key_x, 0.338, key_w, theme)
    else:
        plane = [0.095, 0.398, 0.664, 0.51]
        bar = [0.808, 0.444, 0.021, 0.42]
        _figure_key(fig, data, 0.077, 0.307, 0.826, theme)
    plan = fig.add_axes(plane, label="RMSD map")
    _draw_plan(plan, data, field, fade, norm, cmap, theme)
    cax = fig.add_axes(bar, label="Relative energy")
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=cax,
        orientation="horizontal" if height else "vertical",
    )
    cb.locator = MaxNLocator(6)
    cb.update_ticks()
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=9.8, length=3)
    if height:
        fig.text(
            bar[0] + bar[2] / 2,
            0.268,
            f"Relative energy  ({unit})",
            ha="center",
            va="center",
            size=11,
        )
    else:
        cb.set_label(f"Relative energy  ({unit})")
    badges = list(_badges(data))
    slot = (1 - 2 * margin) / len(badges)
    molecules = _molecules(data, atoms, color_by_id=color_by_id)
    for k, (badge, molecule) in enumerate(zip(badges, molecules, strict=True)):
        box = (margin + k * slot, 0.033, slot, 0.211 if height else 0.236)
        _panel(fig, box, badge, molecule, data, unit, theme)
