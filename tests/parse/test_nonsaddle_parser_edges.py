"""Edge cases for non-saddle parsers."""

import math
from pathlib import Path

import numpy as np
import pytest

from chemparseplot.parse.benchmark import paired_costs
from chemparseplot.parse.chemgp_hdf5 import _as_column
from chemparseplot.parse.chemgp_jsonl import (
    parse_comparison_jsonl,
    parse_gp_quality_jsonl,
)
from chemparseplot.parse.con.trajectory import _force_stats
from chemparseplot.parse.descriptor import _frame_forces_ev_ang
from chemparseplot.parse.eon import con_trajectory as con_traj
from chemparseplot.parse.eon.con_io import _lattice, frame_energy_ev


class _Frame:
    def __init__(self, energy=1.0, units=None, forces=None, frc=None):
        self.energy = energy
        self.metadata = {"energy": energy, "units": units or {}}
        self.frc = frc
        self._forces = forces

    def forces_array(self):
        return self._forces


def _row(method, label, calls, *, accepted=True):
    return {
        "set": "p",
        "method": method,
        "label": label,
        "accepted": accepted,
        "search_calls": calls,
        "search_wall_s": 1.0,
    }


def test_paired_zero_reference_is_rejected():
    rows = [_row("gpridge", "r", 0.0), _row("neb", "r", 2.0)]
    with pytest.raises(ValueError, match="positive"):
        paired_costs(rows, "p", "neb")


def test_paired_no_accepted_overlap_skips_ratio():
    rows = [
        _row("gpridge", "r", 0.0, accepted=False),
        _row("neb", "r", 0.0, accepted=False),
    ]
    assert paired_costs(rows, "p", "neb")["search_calls"]["ratio"] is None


def test_jsonl_blank_lines_and_energy_alignment(tmp_path: Path):
    path = tmp_path / "c.jsonl"
    path.write_text(
        "\n"
        '{"method":"neb","oracle_calls":1,"step":0}\n'
        '{"method":"neb","oracle_calls":2,"step":1,"energy":1.25}\n',
        encoding="utf-8",
    )
    energies = parse_comparison_jsonl(path).traces["neb"].energies
    assert math.isnan(energies[0]) and energies[1] == 1.25


def test_jsonl_rejects_non_object(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        parse_comparison_jsonl(path)


def test_gp_grid_without_meta(tmp_path: Path):
    path = tmp_path / "g.jsonl"
    path.write_text(
        '{"type":"grid","n_train":1,"ix":0,"iy":0,"x":0,"y":0,'
        '"true_e":1,"gp_e":1,"gp_var":0}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="nx/ny"):
        parse_gp_quality_jsonl(path)


def test_hdf5_byte_strings_drop_nulls():
    assert _as_column(np.array([b"OH\x00", b"H"])) == ["OH", "H"]


def test_degenerate_gamma():
    with pytest.raises(ValueError, match="gamma"):
        _lattice((1.0, 1.0, 1.0), (90.0, 90.0, 180.0))


def test_energy_ev_identity_and_bad_units():
    assert frame_energy_ev(_Frame(energy=2.5)) == 2.5
    frame = _Frame(energy=1.0)
    frame.metadata["units"] = "hartree"
    with pytest.raises(ValueError, match="units"):
        frame_energy_ev(frame)


def test_force_stats_invokes_method():
    frame = _Frame(forces=np.array([[0.0, 3.0, 4.0]]))
    frame.has_forces = True
    fmax, frms = _force_stats(frame)
    assert fmax == 5.0 and frms == 5.0


def test_forces_honor_unit_scales(monkeypatch):
    monkeypatch.setattr(
        "chemparseplot.parse.eon.con_io._unit_factor",
        lambda source, target: {("hartree", "eV"): 4.0, ("bohr", "angstrom"): 2.0}[
            (source, target)
        ],
    )
    frame = _Frame(units={"length": "bohr", "energy": "hartree"}, forces=np.ones((1, 3)))
    assert np.allclose(_frame_forces_ev_ang(frame), 2.0)


def test_con_load_reports_ev(monkeypatch):
    frame = _Frame(energy=1.0, frc=np.array([3.0, 0.0, 4.0]))
    monkeypatch.setattr(con_traj, "read_con_frames", lambda path: [frame])
    monkeypatch.setattr(con_traj, "frame_energy_ev", lambda frame: 9.0)
    monkeypatch.setattr(con_traj, "_table", lambda energies, fmax: {"fmax": fmax})
    loaded = con_traj._load_con(Path("movie.con"))
    assert loaded.energies == [9.0]
    assert loaded.table["fmax"] == [5.0]
