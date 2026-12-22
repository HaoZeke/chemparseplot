# SPDX-License-Identifier: MIT
"""Rigid fits against known motions and an independent optimum."""

import numpy as np
import pytest
from ase import Atoms

from chemparseplot._geometry import rigid_fit
from chemparseplot.parse.eon.neb_history import native_rmsd

UNIT = 2.0**-53  # Largest relative error of one rounded binary64 operation.


def _rotation(quaternion):
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _least_misfit(moving, target, weights):
    """Least weighted sum of squared distances over all proper rigid motions.

    The largest eigenvalue of Horn's matrix for unit quaternions is the
    largest overlap of the centred clouds (J. Opt. Soc. Am. A 4, 629 (1987),
    doi:10.1364/JOSAA.4.000629).
    """
    w = weights[:, None]
    a = moving - (w * moving).sum(axis=0) / weights.sum()
    b = target - (w * target).sum(axis=0) / weights.sum()
    m = (w * a).T @ b
    horn = np.empty((4, 4))
    horn[0, 0] = np.trace(m)
    horn[0, 1:] = horn[1:, 0] = [
        m[1, 2] - m[2, 1],
        m[2, 0] - m[0, 2],
        m[0, 1] - m[1, 0],
    ]
    horn[1:, 1:] = m + m.T - np.trace(m) * np.eye(3)
    size = np.sum(w * a**2) + np.sum(w * b**2)
    return size - 2 * np.linalg.eigvalsh(horn)[-1], size


@pytest.mark.parametrize("weighted", [False, True])
def test_rigid_fit_undoes_a_motion(weighted):
    rng = np.random.default_rng(31)
    atoms = 9
    for _ in range(100):
        target = 3 * rng.standard_normal((atoms, 3))
        weights = rng.uniform(1, 60, atoms) if weighted else np.ones(atoms)
        if weighted:
            weights[:2] = 0.0  # These atoms only follow the motion.
        moved = target @ _rotation(rng.standard_normal(4)) + rng.standard_normal(3)
        fitted = rigid_fit(moved, target, weights if weighted else None)
        centred = target - np.average(target, axis=0, weights=weights)
        covariance = (weights[:, None] * centred).T @ centred
        size, second, third = np.linalg.svd(covariance, compute_uv=False)
        # An error E in the covariance P S Q^T turns the rotation by W with
        # (s_i + s_j) W_ij = E_ij - E_ji, so |W| <= 2 |E| / (s_2 + s_3). The
        # products round E by atoms units of the trace, the moved cloud by 8
        # and the decomposition by about 30. The rotation, the centroids and
        # the final product and sum add 40 units.
        trace = size + second + third
        turn = 2 * (atoms + 38) * trace / (second + third) + 40
        reach = np.linalg.norm(centred, axis=1).max() + np.linalg.norm(target).max()
        assert np.abs(fitted - target).max() <= turn * UNIT * reach


@pytest.mark.parametrize("shape", ["mirrored", "planar", "unrelated"])
def test_rigid_fit_reaches_the_least_misfit(shape):
    rng = np.random.default_rng(32)
    for _ in range(100):
        moving, target = rng.standard_normal((2, 7, 3))
        turn = _rotation(rng.standard_normal(4))
        if shape == "mirrored":
            target = moving @ np.diag([1.0, 1.0, -1.0]) @ turn + 1.0
        elif shape == "planar":
            moving[:, 2] = 0.0
            target = moving @ turn + 0.1 * target
        weights = rng.uniform(1, 60, 7)
        fitted = rigid_fit(moving, target, weights)
        # The misfit is stationary at the best motion, so errors of the motion
        # enter squared. Each of the two sums of squares and the eigenvalue
        # round by fewer than 30 units of their total size.
        least, size = _least_misfit(moving, target, weights)
        misfit = np.sum(weights[:, None] * (fitted - target) ** 2)
        assert misfit == pytest.approx(least, rel=0, abs=100 * UNIT * size)
        # A mirror image would keep the distances and fail this sign.
        triple = np.linalg.det(np.diff(moving[[0, 1, 2, 3]], axis=0))
        kept = np.linalg.det(np.diff(fitted[[0, 1, 2, 3]], axis=0))
        assert kept == pytest.approx(triple, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("periodic", [False, True])
def test_a_structure_without_atoms_has_no_rmsd(periodic):
    empty = Atoms(cell=[5.0, 5.0, 5.0], pbc=periodic)
    with pytest.raises(ValueError, match="at least one atom"):
        native_rmsd([empty], (empty, empty))
