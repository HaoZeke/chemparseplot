# SPDX-License-Identifier: MIT
"""Relate the cutoff graph at each NEB image to persistent atom identifiers."""

from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np

from chemparseplot import please_cite

Pair = tuple[int, int]


@dataclass(frozen=True)
class ContactStep:
    """Contacts in atom IDs, changes from the preceding bead and ring counts."""

    index: int
    pairs: tuple[Pair, ...]
    entered: tuple[Pair, ...]
    left: tuple[Pair, ...]
    rings: dict[int, int]


def _identity(atoms):
    ids = atoms.arrays.get("atom_id")
    if ids is None:
        ids = np.arange(len(atoms))
    if (
        not len(ids)
        or not np.issubdtype(ids.dtype, np.integer)
        or ids.shape != (len(atoms),)
    ):
        msg = "Expected an integer ID for each atom in a nonempty image"
        raise ValueError(msg)
    if len(set(ids)) != len(atoms):
        msg = "Atom IDs must be unique within an image"
        raise ValueError(msg)
    if not np.isfinite(atoms.positions).all():
        msg = "Contact positions must be finite"
        raise ValueError(msg)
    return tuple(map(int, ids)), tuple(map(int, atoms.numbers))


def _periodic_copy(atoms, cutoff):
    """Enclose free directions with empty space wider than the cutoff."""
    if atoms.pbc.all():
        return atoms
    if atoms.pbc.any() and not atoms.cell.orthorhombic:
        msg = "Mixed periodicity needs an orthorhombic cell"
        raise ValueError(msg)
    copy = atoms.copy()
    lengths = atoms.cell.lengths()
    for axis in np.flatnonzero(~atoms.pbc):
        values = copy.positions[:, axis]
        span = float(np.ptp(values))
        # A separation through an open face always exceeds both the
        # longest direct separation on that axis and the contact radius.
        pad = max(cutoff, span) + 1.0
        values += pad - values.min()
        lengths[axis] = span + 2 * pad
    copy.set_cell(lengths)
    copy.pbc = True
    return copy


def _contact_rows(atoms, cutoff, max_size):
    from pydseams import Frame  # noqa: PLC0415
    from pydseams.band import band_rows, bond_pairs  # noqa: PLC0415

    frames = [
        Frame.from_ase(
            _periodic_copy(a, cutoff), select=None, cutoff=cutoff, bonded="cutoff"
        )
        for a in atoms
    ]
    rows = band_rows(frames, max_ring_size=max_size)
    for frame, row in zip(frames, rows, strict=True):
        pairs = bond_pairs(frame)
        if len(pairs) != row["n_bonds"]:
            msg = "Inconsistent cutoff graph returned by pydseams"
            raise ValueError(msg)
        yield pairs, row["entered"], row["left"], row["rings"]


def band_contacts(
    images, *, cutoff: float, max_ring_size: int = 8
) -> tuple[ContactStep, ...]:
    """Track cutoff contacts and primitive rings along an ordered path.

    Supply the ASE geometries of one ``NebStep`` in bead order. Pairs use
    ``atom_id`` values if present and zero-based atom indices otherwise.
    Every bead must carry the same labels and elements in the same order.
    Distances and the single, species-independent cutoff are in angstrom.
    The cutoff graph is a geometric description of neighbours.

    This operation uses ``pydseams.band.band_rows``. The same graph supplies
    the ring census and the pairs that enter or leave at each image.
    """
    minimum_ring = 3
    if not np.isfinite(cutoff) or cutoff <= 0 or index(max_ring_size) < minimum_ring:
        msg = "Use a finite positive cutoff and a maximum ring size of at least three"
        raise ValueError(msg)
    atoms = tuple(images)
    if not atoms:
        msg = "Expected at least one image"
        raise ValueError(msg)
    identity = _identity(atoms[0])
    has_ids = "atom_id" in atoms[0].arrays
    for a in atoms[1:]:
        if ("atom_id" in a.arrays) != has_ids or _identity(a) != identity:
            msg = "Every image must preserve atom IDs, species and order"
            raise ValueError(msg)
    ids = identity[0]

    def by_id(pairs):
        return tuple(sorted((min(ids[i], ids[j]), max(ids[i], ids[j])) for i, j in pairs))

    try:
        rows = _contact_rows(atoms, float(cutoff), index(max_ring_size))
        result = tuple(
            ContactStep(i, by_id(pairs), by_id(entered), by_id(left), dict(rings))
            for i, (pairs, entered, left, rings) in enumerate(rows)
        )
    except ModuleNotFoundError as exc:
        if exc.name not in {"pydseams", "pydseams.band"}:
            raise
        msg = "Band contacts need pydseamslib with pydseams.band.band_rows"
        raise ImportError(msg) from exc
    please_cite("dseams")
    return result
