"""Lengths of Cartesian displacements and rows of descriptor space."""

from __future__ import annotations

import numpy as np
from rgsafemath import blue_norm2_rows as row_norms


def pairwise_distances(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Distances between two sets of points with one row of scratch space.

    Subtract first to retain small separations far from the origin. A
    broadcast over both point axes would also materialise the full tensor
    of pairwise differences, which can dwarf the distance matrix for SOAP.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    distances = np.empty((len(left), len(right)))
    for i, point in enumerate(left):
        distances[i] = row_norms(right - point)
    return distances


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
