# SPDX-License-Identifier: MIT
"""Recover the local derivative at unequally spaced path samples."""

import numpy as np

from chemparseplot.parse.neb_utils import compute_synthetic_gradients
from chemparseplot.plot.optimization import estimate_parallel_force


def test_local_quadratic_on_an_uneven_path():
    s = np.array([0.0, 0.1, 0.2, 0.45, 1.0])
    x, y = 0.6 * s, 0.8 * s
    energy = 3 * s**2 - 2 * s + 5
    force = estimate_parallel_force(x, y, energy)
    np.testing.assert_allclose(force[1:-1], 2 - 6 * s[1:-1], atol=1e-12, rtol=0)
    np.testing.assert_allclose(force[[0, -1]], [1.7, -2.35], atol=1e-12, rtol=0)
    reversed_energy = 2.5 * s[::-1] - 5
    measured = estimate_parallel_force(x, y, reversed_energy)
    np.testing.assert_allclose(measured, -np.gradient(reversed_energy, s), atol=1e-12)
    np.testing.assert_allclose(measured[2], 4.75, atol=1e-12, rtol=0)


def test_tangent_and_repeated_segments():
    # The tangent at the corner is the weighted sum of the adjacent secants.
    x = np.array([0.0, 1.0, 1.0])
    y = np.array([0.0, 0.0, 2.0])
    gx, gy = compute_synthetic_gradients(x, y, np.full(3, -1.0))
    np.testing.assert_allclose([gx[1], gy[1]], np.array([2.0, 1.0]) / np.sqrt(5))

    s = np.array([0.0, 1.0, 1.0, 1.0, 3.0])
    force = estimate_parallel_force(s, np.zeros_like(s), s**2)
    np.testing.assert_allclose(force, [-1, -1, 0, -4, -4], rtol=0, atol=1e-12)
