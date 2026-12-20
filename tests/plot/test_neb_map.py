# SPDX-License-Identifier: MIT
"""Measured beads, reconstructed energy field and comparison points stay separate."""

import io

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms

from chemparseplot.plot.neb_map import MapReference, fit_neb_map, plot_neb_map


def _positions():
    return [
        Atoms("HCO", positions=[[-0.8, 0, 0], [0, h, 0], [1.1, 0, 0]])
        for h in (0.4, 0.6, 0.7, 0.45, 0.05)
    ]


def _view(*, project_path=False):
    atoms = _positions()
    return fit_neb_map(
        [0.2, 0, 0.1, 0.35, 0.44, 0.5],
        [0.4, 0.5, 0.47, 0.31, 0.19, 0],
        [-9.0, -10.0, -9.93, -9.54, -9.99, -10.3],
        steps=[-1, 8, 8, 8, 8, 8],
        references=[MapReference("Other method", 0.36, 0.32, atoms[2])],
        project_path=project_path,
        fit_last=True,
        rbf_smooth=0.25,
        surface_fit={"optimize": False, "smoothing": 0.01},
    )


@pytest.mark.parametrize("project_path", [False, True])
def test_measured_heights_and_one_zero_survive_a_smoothed_fit(project_path):
    data = _view(project_path=project_path)
    assert data.highest == 2
    assert len(data.samples) == 6
    assert data.field.residuals.shape == (5,)
    assert np.abs(data.field.residuals).max() > 0
    np.testing.assert_allclose(data.energy, [0, 0.07, 0.46, 0.01, -0.3])
    if project_path:
        np.testing.assert_allclose(
            data.positions[[0, -1]], [[0, 0], [np.sqrt(0.5), 0]], atol=1e-14
        )
    else:
        np.testing.assert_allclose(data.reference_xy[0], [0.36, 0.32])
        np.testing.assert_allclose(data.positions[[0, -1]], [[0, 0.5], [0.5, 0]])
    assert np.ptp(data.field.x) / np.ptp(data.field.y) == pytest.approx(0.62 / 0.435)
    fig = plot_neb_map(data, _positions(), show_height=True)
    try:
        geometry = [ax for ax in fig.axes if ax.get_label().startswith("Geometry ")]
        assert len(geometry) == 4
        widths = [np.ptp(ax.get_xlim()) for ax in geometry]
        np.testing.assert_allclose(widths, widths[0], rtol=1e-14)
        height = next(ax for ax in fig.axes if ax.name == "3d")
        line = next(
            line for line in height.lines if line.get_label() == "Measured energy"
        )
        x, y, z = line.get_data_3d()
        np.testing.assert_allclose(np.column_stack([x, y]), data.positions)
        np.testing.assert_array_equal(z, data.energy)
        stream = io.BytesIO()
        fig.savefig(stream, format="pdf", dpi=65)
        assert stream.getvalue().startswith(b"%PDF-")
    finally:
        plt.close(fig)


def test_required_measurements_and_unsampled_molecular_panels():
    with pytest.raises(ValueError, match="finite"):
        fit_neb_map([0, 1, 2], [2, 1, 0], [0, np.nan, 0])
    with pytest.raises(ValueError, match="support_radius"):
        fit_neb_map([0, 1, 2], [2, 1, 0], [0, 1, 0], support_radius=-1)
    data = _view()
    atoms = _positions()
    atoms[1] = atoms[1][[1, 0, 2]]
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="atom identities"):
        plot_neb_map(data, atoms)
    assert plt.get_fignums() == before


def test_display_theme_keeps_measured_heights_and_field_limits():
    data = _view()
    limits = []
    backgrounds = []
    for theme in ("ruhi", "ruhi-dark"):
        fig = plot_neb_map(data, _positions(), show_height=True, theme=theme)
        try:
            height = next(ax for ax in fig.axes if ax.name == "3d")
            line = next(
                item for item in height.lines if item.get_label() == "Measured energy"
            )
            x, y, z = line.get_data_3d()
            np.testing.assert_array_equal(np.column_stack((x, y)), data.positions)
            np.testing.assert_array_equal(z, data.energy)
            colourbar = next(
                ax for ax in fig.axes if ax.get_label() == "Relative energy"
            )
            limits.append((colourbar.get_xlim(), colourbar.get_ylim()))
            backgrounds.append(fig.get_facecolor())
        finally:
            plt.close(fig)
    assert limits[0] == limits[1]
    assert backgrounds[0] != backgrounds[1]
