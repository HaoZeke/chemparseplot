# SPDX-License-Identifier: MIT
"""Cross-check PLUMED hills against direct, pointwise summation."""

import numpy as np
import pytest

from chemparseplot.parse.plumed import calculate_fes_from_hills


def test_separable_hills_cross_block_and_periodic_seam():
    rng = np.random.default_rng(42)
    rows = rng.uniform(0.1, 0.9, (523, 7))
    rows[:, 1] += 1
    rows[:, 3:5] *= 0.3
    result = calculate_fes_from_hills(
        {"hillsfile": rows, "per": [True, False], "pcv1": [1.0, 2.0]},
        npoints=47,
        imin=3,
        imax=521,
    )
    x, y = np.meshgrid(result.x, result.y, indexing="ij")
    direct = np.zeros_like(x)
    for _, cx, cy, sx, sy, height, _ in rows[2:521]:
        dx = (x - cx + 0.5) % 1.0 - 0.5
        direct -= height * np.exp(-0.5 * ((dx / sx) ** 2 + ((y - cy) / sy) ** 2))
    np.testing.assert_allclose(result.fes, direct, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(result.fes[0], result.fes[-1], atol=1e-12)


def test_lone_hill_has_visible_tails():
    result = calculate_fes_from_hills(
        {"hillsfile": [[0, 3.0, 0.5, 2.0, 0]], "per": [False]},
        npoints=65,
    )
    np.testing.assert_allclose(result.x[[0, 32, -1]], [1.5, 3.0, 4.5])
    np.testing.assert_allclose(result.fes[[0, 32, -1]], -2 * np.exp([-4.5, 0.0, -4.5]))


@pytest.mark.parametrize("sigma", [0.0, -1.0, np.nan, np.inf])
def test_bad_hill_width(sigma):
    with pytest.raises(ValueError, match="positive|finite"):
        calculate_fes_from_hills({"hillsfile": [[1, 0, sigma, 1, 0]], "per": [False]})
