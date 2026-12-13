# SPDX-License-Identifier: MIT
"""An archive step is a one-to-one join on the band and bead numbers."""

import numpy as np
import pytest
import readcon

from chemparseplot.parse.eon.con_io import write_con_frames
from chemparseplot.parse.eon.legacy_band import read_legacy_neb_history
from chemparseplot.parse.eon.neb_history import read_neb_history, write_neb_corpus

_HEADER = "img rxn_coord energy f_para\n"
_ROWS = "2 1.7 -0.5 0.1\n0 0 0 0.2\n1 0.6 0.87 -0.4\n"


def _step(root, name):
    frames = [
        readcon.ConFrame(
            [25] * 3,
            [90] * 3,
            [
                readcon.Atom("H", 1.0, 0, 0, atom_id=7),
                readcon.Atom("H", 2 + i, 0, 0, atom_id=8),
            ],
        )
        for i in range(3)
    ]
    write_con_frames(root / f"neb_path_{name}.con", frames)
    table = root / f"neb_{int(name):03}.dat"
    table.write_text(_HEADER + _ROWS, encoding="utf-8")
    return table


def test_numbered_steps_recover_the_matching_geometry_and_force(tmp_path):
    _step(tmp_path, "13")
    _step(tmp_path, "2")
    (tmp_path / "results.dat").write_text(
        "-52.12 energy_reference\n0.937 image1_energy\n", encoding="utf-8"
    )
    (tmp_path / "neb.con").write_text("independent final path", encoding="utf-8")
    steps = read_legacy_neb_history(tmp_path, pbc=False)
    path = write_neb_corpus(tmp_path / "readcon.db", steps)
    copy = read_neb_history(path)
    for history in (steps, copy):
        assert [step.band for step in history] == [2, 13]
        step = history[0]
        assert step.source == "neb_path_2.con"
        assert step.metadata == {"table": "neb_002.dat", "energy_reference_eV": -52.12}
        np.testing.assert_array_equal(step.distance, [0, 0.6, 1.7])
        np.testing.assert_array_equal(step.relative, [0, 0.87, -0.5])
        np.testing.assert_array_equal(step.parallel_force, [0.2, -0.4, 0.1])
        np.testing.assert_allclose(
            step.energy, [-52.12, -51.25, -52.62], atol=1e-13, rtol=0
        )
        np.testing.assert_array_equal(step.atoms[1].positions[:, 0], [1, 3])
        np.testing.assert_array_equal(step.atoms[1].arrays["atom_id"], [7, 8])
        assert not step.atoms[1].pbc.any()


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        (_HEADER + _ROWS.replace("2 1.7", "1 1.7"), "indices"),
        (_HEADER + _ROWS.replace("0.87", "nan"), "finite"),
        (_HEADER + _ROWS.splitlines()[0], "row per geometry"),
        (_HEADER.replace("energy", "force") + _ROWS, "columns"),
    ],
)
def test_incomplete_or_ambiguous_measurements_are_rejected(tmp_path, content, problem):
    table = _step(tmp_path, "0")
    table.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=problem):
        read_legacy_neb_history(tmp_path, energy_reference=-3.0)


def test_archive_requires_a_unique_pair_and_an_energy_zero(tmp_path):
    table = _step(tmp_path, "3")
    with pytest.raises(ValueError, match="energy_reference"):
        read_legacy_neb_history(tmp_path)
    (tmp_path / "neb_3.dat").write_bytes(table.read_bytes())
    with pytest.raises(ValueError, match="Duplicate step"):
        read_legacy_neb_history(tmp_path, energy_reference=-3.0)
    root = tmp_path / "other"
    root.mkdir()
    (root / table.name).write_bytes(table.read_bytes())
    with pytest.raises(ValueError, match="matching numbered"):
        read_legacy_neb_history(root, energy_reference=-3.0)
