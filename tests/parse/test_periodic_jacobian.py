# SPDX-License-Identifier: MIT
"""Fixed-image derivatives of both coordinates on a periodic NEB map."""

import numpy as np
from ase import Atoms

from chemparseplot.parse.eon.neb_history import _aligned_delta, native_rmsd


def test_displacements_straddle_the_half_box():
    frame = Atoms("H5", positions=np.zeros((5, 3)), cell=[10] * 3, pbc=True)
    ref = frame.copy()
    ref.positions[:, 0] = [-4.99, 4.99, 4.99, 4.99, 4.99]

    # The five closest images have mean displacement -2.994 along x.
    distance, delta = _aligned_delta(frame, ref)
    np.testing.assert_allclose(distance, 3.992, atol=1e-12, rtol=0)
    np.testing.assert_allclose(delta[:, 0], [7.984] + [-1.996] * 4, atol=1e-12, rtol=0)
    np.testing.assert_allclose(delta.sum(axis=0), 0, atol=1e-12)
    start, end = native_rmsd([frame, ref], (frame, ref))
    np.testing.assert_allclose(start, [0, 3.992], atol=1e-12, rtol=0)
    np.testing.assert_allclose(end, [3.992, 0], atol=1e-12, rtol=0)

    h = 1e-5
    gradient = delta / (len(frame) * distance)
    for i in range(len(frame)):
        plus, minus = frame.copy(), frame.copy()
        plus.positions[i, 0] += h
        minus.positions[i, 0] -= h
        upper, lower = native_rmsd([plus, minus], (ref, ref))[0]
        np.testing.assert_allclose(
            gradient[i, 0], (upper - lower) / (2 * h), atol=1e-9, rtol=0
        )

    ref.positions[2, 0] += 20
    shifted_distance, shifted_delta = _aligned_delta(frame, ref)
    np.testing.assert_allclose(shifted_distance, distance, atol=1e-12, rtol=0)
    np.testing.assert_allclose(shifted_delta, delta, atol=1e-12, rtol=0)
