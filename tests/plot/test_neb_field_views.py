# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Map and height views use the same fitted field and coordinate basis."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

from chemparseplot.parse.projection import compute_projection_basis, project_to_sd
from chemparseplot.plot.neb import plot_landscape_surface


def test_numerical_view_matches_rendered_grid_without_creating_a_figure():
    r = np.array([0.0, 0.4, 0.8, 1.0])
    p = np.array([1.0, 0.9, 0.55, 0.0])
    values = np.array([0.1, 0.4, 0.2, 0.0])
    options = {"method": "rbf", "project_path": True}
    initial = plt.get_fignums()
    result = plot_landscape_surface(None, r, p, None, None, values, **options)
    assert plt.get_fignums() == initial
    x, y = project_to_sd(r, p, compute_projection_basis(r, p))
    grid = np.column_stack((result.x.ravel(), result.y.ravel()))
    distances = cdist(grid, np.column_stack((x, y))).min(axis=1)
    np.testing.assert_allclose(result.distance.ravel(), distances)
    fig, ax = plt.subplots()
    try:
        shown = plot_landscape_surface(ax, r, p, None, None, values, **options)
        np.testing.assert_array_equal(result.x, shown.x)
        np.testing.assert_array_equal(result.y, shown.y)
        np.testing.assert_allclose(result.values, shown.values)
        assert result.norm.vmin == shown.norm.vmin
        assert result.norm.vmax == shown.norm.vmax
    finally:
        plt.close(fig)
