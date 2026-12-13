"""The measured values share a scale with the model, including off-grid extrema."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.parse.types import EnergyRepresentation
from chemparseplot.plot.landfold import plot_fes
from chemparseplot.plot.representation import plot_energy


@pytest.mark.parametrize("kind", ["energy", "occupancy"])
def test_surface_scale_covers_observations(kind, monkeypatch):
    from rgpycrumbs import surfaces

    class Smooth:
        def __init__(self, x_obs, **options):
            self.x_obs = x_obs

        def __call__(self, xy):
            return 0.1 * np.sin(xy[:, 0])

    monkeypatch.setattr(surfaces, "get_surface_model", lambda method: Smooth)
    x = np.arange(12.0)
    y = np.sin(x)
    z = np.zeros_like(x)
    z[[1, 8]] = [-1.948471, 0.787659]
    options = {
        "method": "rbf",
        "show_pts": True,
        "support_radius": 0.4,
        "surface_fit": {"auto_thin": True, "max_surface_points": 4},
    }
    with mpl.rc_context({"axes.linewidth": 3.125}):
        if kind == "energy":
            fig = plot_energy(
                EnergyRepresentation(x=x, y=y, energy=z, frame="rmsd"), **options
            )
        else:
            fig = plot_fes(cloud=(x, y, z), **options)
        assert mpl.rcParams["axes.linewidth"] == 3.125
    try:
        main, bar = fig.axes
        field, markers = main.collections[0], main.collections[-1]
        assert field.norm is markers.norm
        np.testing.assert_array_equal(np.sort(markers.get_array()), np.sort(z))
        np.testing.assert_allclose(bar.get_ylim(), [z.min(), z.max()])
        np.testing.assert_allclose(markers.norm(z[[1, 8]]), [0, 1])
    finally:
        plt.close(fig)
