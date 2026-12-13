# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Tests for surface fit thinning (auto_thin)."""

from __future__ import annotations

import sys
import types

import matplotlib.pyplot as plt
import numpy as np
import pytest


class TestSurfaceFitIndices:
    def test_short_cloud_unchanged(self):
        from chemparseplot.plot.neb import surface_fit_indices

        idx = surface_fit_indices(10, 64)
        assert idx.tolist() == list(range(10))

    def test_dense_cloud_preserves_endpoints_and_cap(self):
        from chemparseplot.plot.neb import surface_fit_indices

        n, max_pts = 194, 64
        idx = surface_fit_indices(n, max_pts)
        assert idx[0] == 0
        assert idx[-1] == n - 1
        assert len(idx) <= max_pts
        assert len(idx) == len(np.unique(idx))
        assert np.all(np.diff(idx) > 0)

    def test_max_points_too_small(self):
        from chemparseplot.plot.neb import surface_fit_indices

        with pytest.raises(ValueError, match="max_points"):
            surface_fit_indices(10, 1)


def _install_dummy_surfaces(seen: dict, monkeypatch):
    class DummyModel:
        def __init__(self, **kwargs):
            x = kwargs.get("x", kwargs.get("x_obs"))
            seen["n"] = len(x)
            self.ls = 0.5
            self.noise = 1e-2

        def __call__(self, pts):
            return np.zeros(len(pts))

        def predict_var(self, pts):
            return np.ones(len(pts)) * 0.01

    fake = types.ModuleType("rgpycrumbs.surfaces")
    fake.NYSTROM_N_INDUCING_DEFAULT = 300
    fake.NYSTROM_THRESHOLD = 1000
    fake.get_surface_model = lambda method: DummyModel
    fake.nystrom_paths_needed = lambda *a, **k: 1
    # Installed through monkeypatch so the real package returns after the test.
    if "rgpycrumbs" not in sys.modules:
        monkeypatch.setitem(sys.modules, "rgpycrumbs", types.ModuleType("rgpycrumbs"))
    monkeypatch.setitem(sys.modules, "rgpycrumbs.surfaces", fake)
    return DummyModel


class TestPlotLandscapeSurfaceAutoThin:
    def test_auto_thin_false_by_default_uses_all_points(self, monkeypatch):
        from chemparseplot.plot import neb as neb_mod

        seen: dict = {}
        _install_dummy_surfaces(seen, monkeypatch)

        n = 100
        r = np.linspace(0.0, 1.0, n)
        p = np.linspace(1.0, 0.0, n)
        z = np.linspace(0.0, 0.2, n)
        gr = np.zeros(n)
        gp = np.zeros(n)
        fig, ax = plt.subplots()
        neb_mod.plot_landscape_surface(
            ax, r, p, gr, gp, z, method="rbf", project_path=False, show_pts=False
        )
        assert seen["n"] == n
        plt.close(fig)

    def test_auto_thin_reduces_fit_points(self, monkeypatch):
        from chemparseplot.plot import neb as neb_mod

        seen: dict = {}
        _install_dummy_surfaces(seen, monkeypatch)

        n = 194
        r = np.linspace(0.0, 1.0, n)
        p = np.linspace(1.0, 0.0, n)
        z = np.linspace(0.0, 0.2, n)
        gr = np.zeros(n)
        gp = np.zeros(n)
        fig, ax = plt.subplots()
        neb_mod.plot_landscape_surface(
            ax,
            r,
            p,
            gr,
            gp,
            z,
            method="rbf",
            project_path=False,
            show_pts=False,
            auto_thin=True,
            max_surface_points=64,
        )
        assert seen["n"] <= 64
        assert seen["n"] < n
        plt.close(fig)


class TestSurfaceFitConfig:
    def test_from_mapping_defaults(self):
        from chemparseplot.plot.neb import SurfaceFitConfig

        cfg = SurfaceFitConfig.from_mapping(None)
        assert cfg.auto_thin is False
        assert cfg.max_surface_points == 64

    def test_from_mapping_overrides(self):
        from chemparseplot.plot.neb import SurfaceFitConfig

        cfg = SurfaceFitConfig.from_mapping(
            {"auto_thin": True, "max_surface_points": 48, "noise": "ignored"}
        )
        assert cfg.auto_thin is True
        assert cfg.max_surface_points == 48

    def test_surface_fit_kwarg_overrides_scalars(self, monkeypatch):
        import sys
        import types

        import matplotlib.pyplot as plt
        import numpy as np

        from chemparseplot.plot import neb as neb_mod
        from chemparseplot.plot.neb import SurfaceFitConfig

        seen: dict = {}

        class DummyModel:
            def __init__(self, **kwargs):
                x = kwargs.get("x", kwargs.get("x_obs"))
                seen["n"] = len(x)
                self.ls = 0.5
                self.noise = 1e-2

            def __call__(self, pts):
                return np.zeros(len(pts))

            def predict_var(self, pts):
                return np.ones(len(pts)) * 0.01

        fake = types.ModuleType("rgpycrumbs.surfaces")
        fake.NYSTROM_N_INDUCING_DEFAULT = 300
        fake.NYSTROM_THRESHOLD = 1000
        fake.get_surface_model = lambda method: DummyModel
        fake.nystrom_paths_needed = lambda *a, **k: 1
        if "rgpycrumbs" not in sys.modules:
            monkeypatch.setitem(sys.modules, "rgpycrumbs", types.ModuleType("rgpycrumbs"))
        monkeypatch.setitem(sys.modules, "rgpycrumbs.surfaces", fake)

        n = 100
        r = np.linspace(0.0, 1.0, n)
        p = np.linspace(1.0, 0.0, n)
        z = np.linspace(0.0, 0.2, n)
        fig, ax = plt.subplots()
        neb_mod.plot_landscape_surface(
            ax,
            r,
            p,
            np.zeros(n),
            np.zeros(n),
            z,
            method="rbf",
            project_path=False,
            show_pts=False,
            auto_thin=False,
            max_surface_points=64,
            surface_fit=SurfaceFitConfig(auto_thin=True, max_surface_points=20),
        )
        assert seen["n"] <= 20
        plt.close(fig)


def test_surface_fit_config_importable():
    """Regression: class body return annotations need future annotations (Py3.11+)."""
    from chemparseplot.plot.neb import SurfaceFitConfig

    cfg = SurfaceFitConfig.from_mapping({"auto_thin": True, "max_surface_points": 32})
    assert cfg.auto_thin is True
    assert cfg.max_surface_points == 32


def test_path_and_grid_share_limits_and_relative_variance(monkeypatch):
    from chemparseplot.plot.neb import (
        plot_landscape_path_overlay,
        plot_landscape_surface,
    )

    model = _install_dummy_surfaces({}, monkeypatch)
    monkeypatch.setattr(model, "predict_var", lambda self, xy: 13.0 + 8.0 * xy[:, 0])
    x = np.array([0.0, 0.3, 0.7, 1.0])
    y = np.array([0.1, 0.2, 0.3, 0.1])
    z = np.array([-3.0, -0.5, 1.5, 4.0])
    fig, ax = plt.subplots()
    try:
        grid = plot_landscape_surface(
            ax,
            x,
            y,
            x,
            y,
            z,
            method="rbf",
            project_path=False,
            variance_threshold=0.35,
            fade_distance_above=0.05,
        )
        bar = plot_landscape_path_overlay(
            ax, x, y, z, "viridis", "E", project_path=False, norm=grid.norm
        )
        assert grid.norm is bar.norm is ax.collections[0].norm
        assert (bar.vmin, bar.vmax) == (-3.0, 4.0)
        assert grid.relative_variance.min() == 0
        assert grid.relative_variance.max() == 1
        assert "rel. variance 0.35" in [text.get_text() for text in ax.texts]
    finally:
        plt.close(fig)


def test_all_iterations_set_the_colour_bar_extent():
    from chemparseplot.plot.neb import plot_landscape_path_overlay

    fig, ax = plt.subplots()
    try:
        x = np.array([0, 1, 2, 1])
        y = np.array([0, 1, 0, 2])
        z = np.array([0, 1, 0, -7])
        bar = plot_landscape_path_overlay(
            ax,
            x[:3],
            y[:3],
            z[:3],
            "viridis",
            "E",
            project_path=False,
            all_r=x,
            all_p=y,
            all_z=z,
        )
        assert bar.norm is ax.collections[0].norm is ax.collections[-1].norm
        assert (bar.vmin, bar.vmax) == (-7, 1)
    finally:
        plt.close(fig)
