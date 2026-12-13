# SPDX-License-Identifier: MIT
"""Path projection changes the display axes while the fit stays in endpoint space."""

import numpy as np

from chemparseplot.parse.projection import compute_projection_basis, inverse_sd_to_ab
from chemparseplot.plot.neb import plot_landscape_surface


def test_projected_grid_and_residuals_use_the_same_model(monkeypatch):
    from rgpycrumbs import surfaces

    r = np.linspace(0.0, 3.0, 12)
    p = (3.0 - r) ** 2 / 3.0
    z = 2 * r - p + np.arange(12) * 0.1

    class Plane:
        def __init__(self, x_obs, **options):
            np.testing.assert_array_equal(x_obs, np.column_stack((r, p)))

        def __call__(self, xy):
            return 2 * xy[:, 0] - xy[:, 1]

    monkeypatch.setattr(surfaces, "get_surface_model", lambda method: Plane)
    basis = compute_projection_basis(r, p)
    field = plot_landscape_surface(
        None,
        r,
        p,
        None,
        None,
        z,
        method="rbf",
        basis=basis,
        project_path=True,
        surface_fit={"optimize": False},
        evaluate_observations=True,
    )
    a, b = inverse_sd_to_ab(field.x.ravel(), field.y.ravel(), basis)
    np.testing.assert_allclose(field.values.ravel(), 2 * a - b, atol=1e-14)
    np.testing.assert_allclose(field.residuals, -0.1 * np.arange(12), atol=1e-14)
