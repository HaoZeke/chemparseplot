# SPDX-License-Identifier: MIT
"""Reproduce every map output from a single fit and check the recorded measurements."""

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms

from chemparseplot.plot.neb_map import fit_neb_map
from chemparseplot.plot.neb_viewer import write_neb_atlas


def test_atlas_uses_one_measured_profile_and_one_grid(tmp_path):
    atoms = [
        Atoms("COH", positions=[[0, 0, 0], [1.2, 0, 0], [x, 1, 0]]) for x in (0, 0.6, 1.2)
    ]
    data = fit_neb_map(
        [0, 0.4, 0.6],
        [0.6, 0.5, 0],
        [2, 2.67, 1.93],
        rbf_smooth=0.25,
        surface_fit={"optimize": False, "smoothing": 0.01},
    )
    before = plt.get_fignums()
    root = write_neb_atlas(tmp_path / "atlas", data, atoms, title="Crossover")
    assert plt.get_fignums() == before
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["highest_interior_image"] == 1
    assert manifest["images"] == manifest["samples"] == 3
    assert manifest["energy_unit"] == "eV"
    for filename, digest in manifest["sha256"].items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == digest
    for stem in ("plan", "height"):
        assert (root / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
        assert (root / f"{stem}.png").read_bytes().startswith(b"\x89PNG")
        assert (root / f"{stem}-web.png").read_bytes().startswith(b"\x89PNG")
        dark = f"{stem}-web-dark.png"
        assert dark in manifest["sha256"]
        day = plt.imread(root / f"{stem}-web.png")
        night = plt.imread(root / dark)
        assert day.shape == night.shape
        assert np.mean(night[0, 0, :3]) < 0.2
        assert np.mean(day[0, 0, :3]) > 0.9
    entries = np.loadtxt(root / "path.csv", delimiter=",", skiprows=1)
    np.testing.assert_array_equal(entries[:, 0], np.arange(3))
    np.testing.assert_array_equal(entries[:, 1:3], data.positions)
    np.testing.assert_array_equal(entries[:, 3], data.energy)
    with np.load(root / "field.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["prediction"], data.field.values)
        np.testing.assert_array_equal(arrays["samples"], data.samples)
        np.testing.assert_array_equal(arrays["x"], data.field.x)
        np.testing.assert_array_equal(arrays["y"], data.field.y)
    assert "Crossover" in (root / "index.html").read_text()
    assert "10.1016/j.mex.2026.103851" in (root / "references.bib").read_text()
    with pytest.raises(FileExistsError):
        write_neb_atlas(root, data, atoms)
    assert json.loads((root / "manifest.json").read_text()) == manifest


def test_invalid_band_leaves_no_publication(tmp_path):
    target = tmp_path / "atlas"
    data = fit_neb_map(
        [0, 0.4, 0.6],
        [0.6, 0.5, 0],
        [2, 2.67, 1.93],
        rbf_smooth=0.25,
        surface_fit={"optimize": False, "smoothing": 0.01},
    )
    with pytest.raises(ValueError, match="one geometry"):
        write_neb_atlas(target, data, [Atoms("O2")])
    assert not target.exists()
