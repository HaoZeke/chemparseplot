# SPDX-License-Identifier: MIT
"""Cell support, thermodynamic scale and mass in direct Landfold plots."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.parse.types import LandfoldFesResult
from chemparseplot.plot.fes import grid_values, marginal_masses, plot_fes_grid

pytestmark = pytest.mark.pure


def sparse():
    return LandfoldFesResult.from_mapping(
        {
            "x": [0.0, 1.0, 4.0],
            "y": [-1.0, 1.0],
            "free_energy": [[0, np.nan, 2], [np.nan, 1, np.nan]],
            "density": [[1.0, 0, 0.25], [0, 0.5, 0]],
            "kt": 0.168,
        }
    )


def test_marginals_integrate_the_area_of_unequal_cells():
    px, py = marginal_masses(sparse())
    np.testing.assert_allclose(px, np.array([4, 4, 3]) / 11)
    np.testing.assert_allclose(py, np.array([7, 4]) / 11)


def test_cells_survive_without_fabricated_neighbors(tmp_path):
    grid = sparse()
    initial = plt.rcParams.copy()
    fig = plot_fes_grid(grid, title="Measured cells")
    try:
        display = fig.axes[0].collections[0].get_array().reshape(2, 3)
        np.testing.assert_array_equal(display.mask, grid.density == 0)
        np.testing.assert_allclose(display.compressed(), 0.168 * np.log([1, 4, 2]))
        assert plt.rcParams["figure.dpi"] == initial["figure.dpi"]
        for suffix in ("svg", "pdf", "png"):
            out = tmp_path / f"cells.{suffix}"
            fig.savefig(out)
            assert out.stat().st_size > 1000
    finally:
        plt.close(fig)


def test_threshold_does_not_change_the_source():
    result = sparse()
    values = grid_values(result, on="free-energy", floor=0, fmax=2)
    assert np.isnan(values[0, 2])
    assert result.free_energy[0, 2] == 2


def test_extreme_ratio_uses_the_log_difference():
    result = sparse()
    result.density[0, 0] = 1e100
    result.density[0, 2] = 1e-250
    values = grid_values(result, on="density", floor=0, fmax=None)
    assert values[0, 2] == pytest.approx(0.168 * 350 * np.log(10))
