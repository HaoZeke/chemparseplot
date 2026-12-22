# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
# SPDX-License-Identifier: MIT
"""Chemfiles bridge and unified load_trajectory."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from chemparseplot.parse.con.chemfiles import chemfiles_available
from chemparseplot.parse.con.trajectory import load_trajectory


def test_chemfiles_available_bool():
    assert isinstance(chemfiles_available(), bool)


def test_load_trajectory_con_path(tmp_path):
    pytest.importorskip("readcon")
    from tests.parse._con_fixtures import write_band

    cand = write_band(tmp_path / "reactant.con", [(1.5, 0.0)])
    traj = load_trajectory(cand)
    assert traj.n_frames >= 1
    assert traj.source == "readcon"


def test_load_trajectory_chemfiles_unavailable(tmp_path, monkeypatch):
    xyz = tmp_path / "h2.xyz"
    xyz.write_text("2\n\nH 0 0 0\nH 0 0 0.74\n")
    monkeypatch.setattr(
        "chemparseplot.parse.con.chemfiles.chemfiles_available", lambda: False
    )
    with pytest.raises(ImportError, match="chemfiles"):
        load_trajectory(xyz)


def test_load_chemfiles_mocked(tmp_path, monkeypatch):
    from chemparseplot.parse.con import chemfiles as ch
    from chemparseplot.parse.con.trajectory import frames_to_table

    class Fr:
        def __init__(self):
            self.energy = -1.0
            self.frame_index = 0
            self.neb_bead = None
            self.neb_band = None
            self.time = None
            self.timestep = None
            self.potential_type = None
            self.spec_version = 2
            self.atoms = [0]
            self.has_forces = False
            self.has_velocities = False
            self.metadata = {}

        def forces_array(self):
            return None

        def to_ase(self):
            return SimpleNamespace(n=1)

    monkeypatch.setattr(ch, "chemfiles_available", lambda: True)
    monkeypatch.setattr(ch, "read_chemfiles_frames", lambda p: [Fr()])
    # bypass _require_chemfiles by patching load path
    monkeypatch.setattr(
        "chemparseplot.parse.con.chemfiles.read_chemfiles_frames",
        lambda p: [Fr()],
    )
    monkeypatch.setattr(ch, "chemfiles_available", lambda: True)

    def fake_require():
        return SimpleNamespace(read_chemfiles=lambda p: [Fr()])

    monkeypatch.setattr(ch, "_require_chemfiles", fake_require)
    monkeypatch.setattr(
        ch,
        "read_chemfiles_frames",
        lambda path: list(fake_require().read_chemfiles(str(path))),
    )
    traj = ch.load_chemfiles_trajectory(tmp_path / "x.xyz")
    assert traj.source == "chemfiles"
    assert traj.n_frames == 1
