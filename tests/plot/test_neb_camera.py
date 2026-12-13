# SPDX-License-Identifier: MIT
"""Geometry strips keep a common viewing direction."""

import numpy as np
from ase import Atoms

from chemparseplot.plot.neb_map import _geometry_view


def test_diatomic_flip_preserves_atom_order_and_view():
    first = Atoms("CO", positions=[[0, 0, 0], [1.4, 0, 0]])
    second = Atoms("CO", positions=[[0, 0, 0], [-1.4, 0, 0]])
    for index in (0, 1):
        (start, end), *_ = _geometry_view([first, second], reference=index)
        np.testing.assert_allclose(start.positions, -end.positions, atol=1e-14)
        np.testing.assert_allclose(abs(start.positions[:, 0]), 0.7, atol=1e-14)
        np.testing.assert_array_equal(end.numbers, first.numbers)
    np.testing.assert_array_equal(first.positions[0], [0, 0, 0])
