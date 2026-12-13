"""The learned kernel scale must be the one used to predict the grid."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.plot.neb import plot_landscape_surface


@pytest.mark.parametrize(
    ("method", "parameter", "fit", "expected"),
    [
        ("matern", "ls", 0.17, 0.17),
        ("imq", "epsilon", 0.04, 0.04),
        ("grad_matern", "ls", 0.23, 0.23),
        ("grad_imq", "epsilon", np.nan, 0.12),
    ],
)
def test_scale_handoff(monkeypatch, method, parameter, fit, expected):
    from rgpycrumbs import surfaces

    calls = []

    class Kernel:
        def __init__(self, *, length_scale, optimize, smoothing, **kw):
            calls.append((length_scale, optimize, smoothing))
            setattr(self, parameter, fit)
            self.noise = 0.002

        def __call__(self, points):
            return points[:, 0] + points[:, 1]

    monkeypatch.setattr(surfaces, "get_surface_model", lambda name: Kernel)
    x = np.arange(6.0)
    fig, ax = plt.subplots()
    try:
        plot_landscape_surface(
            ax, x, x**2, x, x, x, project_path=False, method=method, rbf_smooth=0.12
        )
        assert calls == [(0.12, True, 0.01), (expected, False, 0.002)]
    finally:
        plt.close(fig)
