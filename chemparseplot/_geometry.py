"""Lengths of displacements, rows of descriptor space and rigid fits."""

from __future__ import annotations

import numpy as np

from chemparseplot._numerics import blue_norm2_rows as row_norms

_MATRIX_NDIM = 2


def pairwise_distances(left: np.ndarray, right: np.ndarray | None = None) -> np.ndarray:
    """Cartesian distances to another point cloud or within one cloud.

    Subtract first to retain small separations far from the origin. A
    broadcast over both point axes would also materialise the full tensor
    of pairwise differences, which can dwarf the distance matrix for SOAP.
    """
    left = np.asarray(left, dtype=float)
    right = left if right is None else np.asarray(right, dtype=float)
    if (
        left.ndim != _MATRIX_NDIM
        or right.ndim != _MATRIX_NDIM
        or left.shape[1] != right.shape[1]
    ):
        msg = "Point clouds need two axes and matching coordinate dimensions"
        raise ValueError(msg)
    distances = np.empty((len(left), len(right)))
    # Batch small molecules in one call. Bound the difference tensor to
    # one MiB or one row of neighbours, whichever is larger.
    rows = max(1, (1 << 20) // max(1, right.nbytes))
    for i in range(0, len(left), rows):
        block = left[i : i + rows, None, :]
        distances[i : i + rows] = row_norms(right - block)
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


def rigid_fit(
    positions: np.ndarray, target: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """``positions`` after the rigid motion that fits them best to ``target``.

    Rows are atoms in one order. The weighted centroids coincide afterwards
    and the weighted sum of squared distances is the least that a translation
    and a proper rotation reach. Atoms of weight zero follow the others.

    The singular vectors of the covariance give the best orthogonal matrix.
    If that is a mirror, reversing the weakest direction gives the best
    rotation (Umeyama, IEEE Trans. Pattern Anal. Mach. Intell. 13, 376 (1991),
    doi:10.1109/34.88573).
    """
    weights = np.ones(len(target)) if weights is None else np.asarray(weights)
    centre = np.average(positions, axis=0, weights=weights)
    goal = np.average(target, axis=0, weights=weights)
    moving = positions - centre
    left, _, right = np.linalg.svd((weights[:, None] * moving).T @ (target - goal))
    if np.linalg.det(left @ right) < 0:
        left[:, -1] *= -1
    return moving @ (left @ right) + goal
