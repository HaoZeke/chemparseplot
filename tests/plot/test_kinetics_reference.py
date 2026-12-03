"""An orbit inset must preserve motion relative to its equilibrium geometry."""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from chemparseplot.plot.kinetics import render_path_ensemble


def test_reference_overlay_keeps_a_translated_replica(monkeypatch):
    reference = Atoms("HH", positions=[[0, 0, 0], [1, 0, 0]])
    replica = reference.copy()
    replica.translate([3, 0, 0])
    captured = {}

    def load(path, **options):
        captured.update(options)
        frames = read(path, index=":")
        np.testing.assert_allclose(frames[0].positions, reference.positions)
        np.testing.assert_allclose(frames[1].positions, replica.positions)
        return frames

    monkeypatch.setattr(
        "chemparseplot.plot.neb._import_xyzrender",
        lambda: SimpleNamespace(load=load, render=lambda *args, **kwargs: None),
    )
    monkeypatch.setattr("matplotlib.pyplot.imread", lambda _: np.zeros((1, 1, 4)))
    image = render_path_ensemble([replica], reference=reference)
    assert image.shape == (1, 1, 4)
    assert captured["reference_frame"] == 0
    assert captured["auto_align"] is False


def test_reference_overlay_requires_matching_elements():
    with pytest.raises(ValueError, match="atom identities"):
        render_path_ensemble([Atoms("He")], reference=Atoms("H"))
