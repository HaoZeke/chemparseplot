"""Reference structures change the viewport without changing the measured data."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from chemparseplot.plot.landfold import plot_fes


@pytest.mark.parametrize("grouped", [False, True])
def test_full_landfold_surface_includes_distant_references(monkeypatch, grouped):
    from rgpycrumbs import surfaces

    measured = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    references = np.array([[-3.5, 2.0], [4.0, -2.5]])
    points = {"A": references[0], "B": references[1]}
    if grouped:
        points = {"Minima": references.T}

    class Plane:
        def __init__(self, x_obs, y_obs, **options):
            assert set(map(tuple, x_obs)) == set(map(tuple, measured))
            np.testing.assert_array_equal(y_obs, x_obs[:, 0] + x_obs[:, 1])

        def __call__(self, xy):
            return xy[:, 0] + xy[:, 1]

        def predict_var(self, xy):
            return xy[:, 0] ** 2 + xy[:, 1] ** 2

    monkeypatch.setattr(surfaces, "get_surface_model", lambda method: Plane)
    x, y = measured.T
    fig, field = plot_fes(
        cloud=(x, y, x + y), points=points, method="imq", return_surface=True
    )
    try:
        ax = fig.axes[0]
        for grid, coords, limits in (
            (field.x, references[:, 0], ax.get_xlim()),
            (field.y, references[:, 1], ax.get_ylim()),
        ):
            assert grid.min() < coords.min() < coords.max() < grid.max()
            np.testing.assert_allclose(limits, [grid.min(), grid.max()])
        np.testing.assert_allclose(field.values, field.x + field.y)
        np.testing.assert_array_equal(field.residuals, np.zeros(len(measured)))
        distance = np.hypot(field.x[..., None] - x, field.y[..., None] - y)
        np.testing.assert_allclose(field.distance, distance.min(axis=2))
        assert field.relative_variance.shape == field.values.shape
        assert {t.get_text() for t in ax.texts} >= {
            "rel. variance 0.05",
            "rel. variance 0.5",
            "rel. variance 0.95",
        }
        if grouped:
            names = [text.get_text() for text in ax.get_legend().get_texts()]
            assert names == ["Minima"]
        else:
            labels = {t.get_text(): t.xy for t in ax.texts if t.get_text() in points}
            for name, pair in points.items():
                np.testing.assert_array_equal(labels[name], pair)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("ref", [([1.0, 2.0], [0.0]), (np.nan, 2.0)])
def test_landfold_rejects_unpaired_or_nonfinite_references(ref):
    with pytest.raises(ValueError, match="Reference A"):
        plot_fes(cloud=([0, 1], [1, 0], [0, 1]), points={"A": ref})
