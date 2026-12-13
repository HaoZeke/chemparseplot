"""Check that the requested length and regularization reach the predictor."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.plot.neb import SurfaceFitConfig, plot_landscape_surface


@pytest.mark.parametrize("method", ["grad_imq", "matern"])
def test_fixed_fit_uses_only_the_requested_kernel(monkeypatch, method):
    from rgpycrumbs import surfaces

    calls = []

    class Kernel:
        def __init__(self, *, length_scale, optimize, smoothing, **kw):
            calls.append((length_scale, optimize, smoothing))

        def __call__(self, points):
            return points[:, 0] + points[:, 1]

    monkeypatch.setattr(surfaces, "get_surface_model", lambda name: Kernel)
    x = np.arange(6.0)
    fig, ax = plt.subplots()
    try:
        plot_landscape_surface(
            ax,
            x,
            x**2,
            x,
            x,
            x,
            project_path=False,
            method=method,
            rbf_smooth=0.16,
            surface_fit={"optimize": False, "smoothing": 1e-4},
        )
        assert calls == [(0.16, False, 1e-4)]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("variance", [np.nan, np.inf, -0.5])
def test_invalid_variance(variance):
    with pytest.raises(ValueError, match="smoothing"):
        SurfaceFitConfig(smoothing=variance)


def test_optimizer_switch_is_a_boolean():
    with pytest.raises(TypeError, match="optimize"):
        SurfaceFitConfig.from_mapping({"optimize": "false"})
