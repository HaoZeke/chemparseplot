# SPDX-License-Identifier: MIT
"""Fixed-ID path geometry with both isolated molecules and open slab axes."""

import sys

import numpy as np
import pytest
from ase import Atoms

from chemparseplot.parse.eon.neb_history import native_rmsd


@pytest.mark.parametrize("backend", ["installed", "numpy"])
def test_endpoint_correspondence(monkeypatch, backend):
    if backend == "numpy":
        monkeypatch.setitem(sys.modules, "readcon_ops", None)

    start = Atoms("COFH", positions=np.eye(4, 3))
    moved = start.copy()
    moved.rotate(70, (1, 2, 1))
    moved.translate((2, 3, 5))
    mirror = start.copy()
    mirror.positions[:, 0] *= -1
    r, p = native_rmsd([start, moved, mirror], (start, mirror))
    # For this tetrahedron the smallest singular value of the centred
    # position matrix is 1/2. A proper rotation leaves twice this residual.
    np.testing.assert_allclose(r, [0, 0, 0.5], atol=1e-12)
    np.testing.assert_allclose(p, [0.5, 0.5, 0], atol=1e-12)

    slab = Atoms(
        "OH", positions=[[1, 0, 0], [2, 0, 0]], cell=[8, 8, 8], pbc=(True, True, False)
    )
    jump = slab.copy()
    jump.pbc = False
    jump.positions[0] += (8, -8, 6)
    jump.translate((0.3, 0.2, 1))
    r, p = native_rmsd([slab, jump], (slab, jump))
    np.testing.assert_allclose(r, [0, 3], atol=1e-12)
    np.testing.assert_allclose(p, [3, 0], atol=1e-12)
