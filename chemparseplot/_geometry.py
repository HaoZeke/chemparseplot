"""Lengths of Cartesian displacements and rows of descriptor space."""

from __future__ import annotations

import numpy as np
from rgsafemath import blue_norm2


def row_norms(vectors: np.ndarray) -> np.ndarray:
    """Euclidean lengths along the last axis, including non-contiguous rows."""
    values = np.asarray(vectors, dtype=np.float64)
    shape = values.shape[:-1]
    if not values.shape[-1]:
        return np.zeros(shape)
    rows = np.ascontiguousarray(values).reshape(-1, values.shape[-1])
    return np.fromiter(map(blue_norm2, rows), dtype=float, count=len(rows)).reshape(shape)


def path_distance(positions: np.ndarray, *, rmsd: bool = False) -> np.ndarray:
    """Accumulate distances between images, with an optional per-atom scale.

    A Cartesian band has shape (images, atoms, 3) or (images, 3 * atoms).
    The NEB path uses the full displacement. A stitched path divides each
    displacement by the square root of the number of atoms.
    """
    positions = np.asarray(positions, dtype=np.float64)
    if not len(positions):
        return np.empty(0)
    flat = positions.reshape(len(positions), -1)
    steps = row_norms(np.diff(flat, axis=0))
    if rmsd:
        if not flat.shape[1] or flat.shape[1] % 3:
            msg = "RMSD needs three coordinates for each atom"
            raise ValueError(msg)
        steps /= np.sqrt(flat.shape[1] // 3)
    return np.concatenate(([0.0], np.cumsum(steps, dtype=np.longdouble).astype(float)))
