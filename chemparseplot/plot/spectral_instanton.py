"""Plot a spectral instanton orbit: its atoms, bond lengths and energy."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from chemparseplot._numerics import blue_norm2, blue_norm2_rows
from chemparseplot.units import Q_, energy_label

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D

    from chemparseplot.parse.spectral_instanton import OrbitRecord
    from chemparseplot.plot.molecule import MoleculeStyle

_TIME_LABEL = r"Imaginary time $\tau/\beta$"
#: Time of the second turning point, as a fraction of the period.
_HALF = 0.5
#: Off-axis displacement of the moving atom, in Å, that makes a path bent.
_BENT = 0.01
#: Largest turn of a bent path out of its plane, in degrees. It shortens the bend
#: by 6 %.
_TILT = 20
#: Distance of two atoms in the picture, as a share of the sum of their radii,
#: from which on they read as two.
_APART = 0.75
#: Share of its full colour that the earliest image of an atom has.
_FAINTEST = 0.15


def plot_orbit_energy(ax, phase, energy, reference, **kwargs):
    r"""Plot the measured energy above a reference in its declared unit.

    Phase is the imaginary time as a fraction τ/β of the full period, on any
    increasing grid between 0 and 1. A half orbit ends at 1/2. Energy and
    reference are quantities with convertible energy units, and the curve is
    drawn in the unit of ``energy``.
    """
    phase = np.asarray(phase, dtype=float)
    unit = energy_label(energy)
    values = np.asarray((energy - reference).to(energy.units).magnitude, dtype=float)
    if (
        phase.ndim != 1
        or phase.shape != values.shape
        or not (np.diff(phase) > 0).all()
        or not ((phase >= 0) & (phase <= 1)).all()
    ):
        msg = (
            "the imaginary time needs one increasing value between 0 and 1 "
            "for every energy"
        )
        raise ValueError(msg)
    if not np.isfinite(values).all():
        msg = "orbit energies must be finite"
        raise ValueError(msg)
    (line,) = ax.plot(phase, values, **kwargs)
    ax.set_xlabel(r"Fractional imaginary time $\tau/\beta$")
    ax.set_ylabel(f"Energy relative to reference ({unit})")
    return line


def _transfer_rows(record: OrbitRecord, transfer: Sequence[int]) -> tuple[int, int, int]:
    """Rows of the moving atom, the donor and the acceptor."""
    ids = list(record.batch.atom_ids)
    if len(transfer) != 3 or len(set(transfer)) != 3:  # noqa: PLR2004
        msg = "a transfer needs three different atoms: moving, donor, acceptor"
        raise ValueError(msg)
    for atom in transfer:
        if atom not in ids:
            msg = f"atom {atom} is not in the orbit"
            raise ValueError(msg)
    moving, donor, acceptor = (ids.index(atom) for atom in transfer)
    return moving, donor, acceptor


def _whole_positions(record: OrbitRecord, donor: int) -> np.ndarray:
    """Positions in Å without jumps between the periodic images of an atom.

    At the first node every atom is in the image nearest the donor. From there on
    it takes the shortest step to the next node.
    """
    from ase.geometry import cellpar_to_cell, find_mic  # noqa: PLC0415

    batch = record.batch
    positions = batch.positions.to("angstrom").magnitude
    if batch.lattice_vectors is not None:
        cell = batch.lattice_vectors.to("angstrom").magnitude
    else:
        lengths = batch.cell.to("angstrom").magnitude
        if not (lengths > 0).all():
            return positions
        cell = cellpar_to_cell([*lengths, *batch.angles.to("degree").magnitude])
    origin = positions[0, donor]
    offsets = positions - origin
    offsets[1:] = np.diff(positions, axis=0)
    nearest, _ = find_mic(offsets.reshape(-1, 3), cell)
    return origin + nearest.reshape(offsets.shape).cumsum(axis=0)


def _view(
    positions: np.ndarray, rows: tuple[int, int, int], radii: np.ndarray
) -> np.ndarray:
    """Rotation whose first axis runs from the donor to the acceptor.

    A bent path lies in the picture plane, or is turned out of it by the smallest
    angle that shows atoms hidden behind one another. A straight path leaves the
    turn about its axis free, and the turn that keeps the atoms farthest apart is
    taken.
    """
    moving, donor, acceptor = rows
    mean = positions.mean(axis=0)
    along = mean[acceptor] - mean[donor]
    length = blue_norm2(along)
    if not length > 0:
        msg = "the donor and the acceptor are at one place"
        raise ValueError(msg)
    along /= length
    bend = positions[:, moving] - positions[:, donor]
    bend = bend - np.outer(bend @ along, along)
    largest = bend[np.argmax(blue_norm2_rows(bend))]
    size = blue_norm2(largest)
    first, second = np.triu_indices(len(mean), 1)
    if size > _BENT:
        up = largest / size
        turns = np.radians(sorted(range(-_TILT, _TILT + 1), key=abs))
        touching, enough = radii[first] + radii[second], _APART
    else:
        up = np.eye(3)[np.argmin(np.abs(along))]
        up -= (up @ along) * along
        up /= blue_norm2(up)
        turns = np.linspace(0, 2 * math.pi, 360, endpoint=False)
        touching, enough = 1.0, np.inf
    side = np.cross(along, up)
    clearest, best = -np.inf, up
    for angle in turns:
        trial = math.cos(angle) * up + math.sin(angle) * side
        flat = mean @ np.array([along, trial]).T
        gaps = blue_norm2_rows(flat[first] - flat[second]) / touching
        gap = min(gaps.min(), enough)
        # The margin keeps the choice stable when two turns are equally clear.
        if gap > clearest + 1e-6:
            clearest, best = gap, trial
    return np.array([along, best, np.cross(along, best)])


def _time_arrow(ax, start, end, floor) -> list[Artist]:
    """Arrow below the moving atom, from its place at τ = 0 to its place at β/2."""
    import matplotlib as mpl  # noqa: PLC0415
    from matplotlib.transforms import ScaledTranslation  # noqa: PLC0415

    from chemparseplot.plot.journal import bp, cap_height  # noqa: PLC0415

    text = mpl.rcParams["font.size"] * cap_height()
    below = ax.transData + ScaledTranslation(0, -bp(text), ax.figure.dpi_scale_trans)
    color = mpl.rcParams["text.color"]
    arrow = ax.annotate(
        "",
        xy=(end, floor),
        xytext=(start, floor),
        xycoords=below,
        textcoords=below,
        arrowprops={
            "arrowstyle": "->",
            "color": color,
            "linewidth": mpl.rcParams["axes.linewidth"],
            "mutation_scale": text,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    labels = [
        ax.annotate(
            label,
            xy=(place, floor),
            xycoords=below,
            xytext=(side * text / 2, 0),
            textcoords="offset points",
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=mpl.rcParams["legend.fontsize"],
            color=color,
        )
        for label, place, side in (
            (r"$\tau=0$", start, 1 if start >= end else -1),
            (r"$\beta/2$", end, -1 if start >= end else 1),
        )
    ]
    return [arrow, *labels]


def plot_orbit_path(
    ax: Axes,
    record: OrbitRecord,
    transfer: Sequence[int],
    *,
    images: int = 9,
    atoms: Sequence[int] | None = None,
    moving_color: str | None = None,
    style: MoleculeStyle | None = None,
) -> list[Artist]:
    r"""Draw the atoms along the orbit over one another.

    ``transfer`` holds the CON identifiers of the moving atom, the donor and the
    acceptor. The donor is on the left and the acceptor on the right. A bent path
    is drawn in its own plane, or up to 20° out of it where atoms would hide one
    another. A straight path is turned about its axis until the atoms overlap
    least.

    ``images`` nodes, equally spaced in imaginary time, are drawn from faint
    (first) to full colour (last), so atoms crowd where the path spends much of
    its time. The first and the last node also show their covalent bonds. The
    moving atom has the colour ``moving_color``, by default a magenta that stands
    for no element, and an arrow below it points from its place at τ = 0 to its
    place at β/2. An orbit that lacks a turning point has no arrow. ``atoms``
    lists the identifiers to draw when a structure has too many.

    The axes keep their size and get equal scales. Returns the drawn artists.

    ```{versionadded} 1.21.0
    ```
    """
    from matplotlib.colors import to_rgb  # noqa: PLC0415

    from chemparseplot.plot.molecule import (  # noqa: PLC0415
        MoleculeStyle,
        atom_radii,
        draw_discs,
    )
    from chemparseplot.plot.render import covalent_bonds  # noqa: PLC0415
    from chemparseplot.plot.theme import RUHI_COLORS  # noqa: PLC0415

    if images < 2:  # noqa: PLR2004
        msg = "the path needs at least the first and the last image"
        raise ValueError(msg)
    rows = _transfer_rows(record, transfer)
    ids = record.batch.atom_ids
    wanted = set(ids if atoms is None else atoms) | set(transfer)
    if not wanted <= set(ids):
        msg = f"atoms {sorted(wanted - set(ids))} are not in the orbit"
        raise ValueError(msg)
    shown = [row for row, atom in enumerate(ids) if atom in wanted]
    symbols = [record.batch.symbols[row] for row in shown]
    style = style or MoleculeStyle()
    radii = atom_radii(symbols, style.radius_scale)
    mover, donor, acceptor = (shown.index(row) for row in rows)
    points = _whole_positions(record, rows[1])[:, shown]
    points = points - points[:, donor].mean(axis=0)
    points = points @ _view(points, (mover, donor, acceptor), radii).T
    colors = [style.color_of(symbol) for symbol in symbols]
    colors[mover] = moving_color or RUHI_COLORS["magenta"]
    paper = np.array(to_rgb(ax.get_facecolor()))

    def faded(color, share):
        return tuple(share * np.array(to_rgb(color)) + (1 - share) * paper)

    times = np.linspace(record.phase[0], record.phase[-1], images)
    nodes = np.unique(np.abs(record.phase[:, None] - times).argmin(axis=0))
    artists: list[Artist] = []
    for layer, node in enumerate(nodes):
        share = _FAINTEST + (1 - _FAINTEST) * layer / max(len(nodes) - 1, 1)
        edge = faded(style.outline, share)
        if node in (nodes[0], nodes[-1]):
            for i, j in covalent_bonds(symbols, points[node]):
                artists += ax.plot(
                    *points[node][[i, j], :2].T,
                    color=edge,
                    linestyle="-",
                    linewidth=style.bond_width,
                    marker="",
                    solid_capstyle="butt",
                    zorder=2 + layer,
                )
        artists += draw_discs(
            ax,
            points[node, :, :2],
            points[node, :, 2],
            radii,
            facecolors=[faded(color, share) for color in colors],
            edgecolors=[edge] * len(shown),
            linewidths=style.outline_width,
            # Bonds of a layer lie under its atoms and over the earlier layers.
            zorder=2 + layer + 1e-3,
        )
    low = (points[nodes, :, :2] - radii[:, None]).min(axis=(0, 1))
    high = (points[nodes, :, :2] + radii[:, None]).max(axis=(0, 1))
    margin = 0.02 * (high - low).max()
    # Fixed limits make matplotlib warn when it widens one of them.
    ax.set_xlim(low[0] - margin, high[0] + margin, auto=True)
    ax.set_ylim(low[1] - margin, high[1] + margin, auto=True)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    if record.phase[0] != 0 or record.phase[-1] != _HALF:
        return artists
    start, end = points[nodes[[0, -1]], mover, 0]
    floor = points[nodes][:, [mover, acceptor], 1].min()
    return artists + _time_arrow(ax, start, end, floor - radii[mover])


def plot_orbit_distances(
    ax: Axes, record: OrbitRecord, transfer: Sequence[int], **kwargs: Any
) -> list[Line2D]:
    r"""Plot the bond that breaks and the bond that forms against imaginary time.

    ``transfer`` is as in :func:`plot_orbit_path`. The first line is the distance
    from the donor to the moving atom and the second the distance from the moving
    atom to the acceptor, in Å. Each line is labelled with its two elements.

    ```{versionadded} 1.21.0
    ```
    """
    from chemparseplot.plot.journal import series_style  # noqa: PLC0415

    moving, donor, acceptor = _transfer_rows(record, transfer)
    whole = _whole_positions(record, donor)
    symbols = record.batch.symbols
    lines = []
    for index, (i, j) in enumerate(((donor, moving), (moving, acceptor))):
        distance = blue_norm2_rows(whole[:, i] - whole[:, j])
        options = {
            "label": f"{symbols[i]}\N{EN DASH}{symbols[j]}",
            **series_style(index, ax.get_facecolor()),
            **kwargs,
        }
        lines += ax.plot(record.phase, distance, **options)
    ax.set_xlabel(_TIME_LABEL)
    ax.set_ylabel("Distance (Å)")
    return lines


def plot_orbit_figure(
    record: OrbitRecord,
    transfer: Sequence[int],
    *,
    journal: str = "acs",
    columns: str = "double",
    images: int = 9,
    atoms: Sequence[int] | None = None,
    reference_label: str | None = None,
) -> tuple[Figure, np.ndarray]:
    """Journal figure of an orbit: atoms, bond lengths and energy.

    Panel (a) is :func:`plot_orbit_path`, (b) :func:`plot_orbit_distances` and
    (c) :func:`plot_orbit_energy` with a line at the reference energy, which
    ``reference_label`` names. The panels stand side by side, or one below the
    other in a single column. The figure has the exact width and the lettering of
    ``journal``. Save it with :func:`chemparseplot.plot.journal.save_figure`.

    ```{versionadded} 1.21.0
    ```
    """
    import matplotlib as mpl  # noqa: PLC0415
    from matplotlib.text import Annotation  # noqa: PLC0415

    from chemparseplot.plot.journal import (  # noqa: PLC0415
        direct_labels,
        journal_figure,
        label_hline,
        label_panels,
        series_style,
    )

    stacked = columns == "single"
    ratios = {} if stacked else {"width_ratios": (1.3, 1, 1)}
    fig, axes = journal_figure(
        journal,
        columns,
        nrows=3 if stacked else 1,
        ncols=1 if stacked else 3,
        aspect=0.6 if stacked else 0.75,
        **ratios,
    )
    # Room for the labels at the ends of the lines of a panel.
    fig.get_layout_engine().set(wspace=0.05)
    path, distances, energies = axes
    plot_orbit_path(path, record, transfer, images=images, atoms=atoms)
    frame = path.get_xlim(), path.get_ylim()
    plot_orbit_distances(distances, record, transfer)
    energy = record.batch.energy
    largest = abs(energy - record.reference).max()
    if energy_label(energy) == "eV" and largest < Q_(1, "eV"):
        energy = energy.to("meV")
    plot_orbit_energy(
        energies,
        record.phase,
        energy,
        record.reference,
        color=series_style(0)["color"],
    )
    energies.set_xlabel(_TIME_LABEL)
    energies.set_ylabel(f"Energy ({energy_label(energy)})")
    zero = energies.axhline(
        0, color="0.5", linewidth=energies.spines["left"].get_linewidth(), zorder=1
    )
    for ax in (distances, energies):
        ax.set_xticks([0, 0.25, 0.5], ["0", "0.25", "0.5"])
    direct_labels(distances)
    if reference_label:
        label = label_hline(energies, zero, reference_label)
        if isinstance(label, Annotation) and label.get_ha() == "left":
            label.xyann = (mpl.rcParams["ytick.major.size"], label.xyann[1])
    label_panels(fig)
    # An equal scale only ever widens the limits, and the layout above drew the
    # panel at other sizes.
    path.set_xlim(frame[0], auto=True)
    path.set_ylim(frame[1], auto=True)
    return fig, axes
