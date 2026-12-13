"""Inspect the actual fit independently of plot colours and grid resolution."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.parse.types import EnergyRepresentation
from chemparseplot.plot.landfold import plot_fes
from chemparseplot.plot.representation import plot_energy


@pytest.mark.parametrize("kind", ["energy", "occupancy"])
def test_full_residuals_and_distance_under_thinning(kind, monkeypatch):
    from rgpycrumbs import surfaces

    class Plane:
        def __init__(self, x_obs, **options):
            assert len(x_obs) == 4

        def __call__(self, xy):
            return 2 * xy[:, 0] - xy[:, 1]

    monkeypatch.setattr(surfaces, "get_surface_model", lambda method: Plane)
    x = np.arange(12.0)
    y = np.sin(x)
    z = 2 * x - y + np.arange(12) * 0.1
    options = {
        "surface_fit": {"auto_thin": True, "max_surface_points": 4},
        "method": "rbf",
        "return_surface": True,
    }
    if kind == "energy":
        fig, field = plot_energy(
            EnergyRepresentation(x=x, y=y, energy=z), project_path=False, **options
        )
    else:
        fig, field = plot_fes(cloud=(x, y, z), **options)
    try:
        assert field.method == "rbf"
        np.testing.assert_allclose(field.residuals, -0.1 * np.arange(12))
        np.testing.assert_allclose(field.values, 2 * field.x - field.y)
        distance = np.hypot(field.x[..., None] - x, field.y[..., None] - y)
        np.testing.assert_allclose(field.distance, distance.min(axis=2))
    finally:
        plt.close(fig)
