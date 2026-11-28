# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""The trajectory.hdf5 readers on a gpridge band.h5.

The files come from the writers in ``tests/parse/test_band_h5.py``. Set
``CHEMPARSEPLOT_GPRIDGE_BAND`` to a copy of a gpridge ``band.h5`` (with its
``obs-archive`` and ``band.con`` beside it) to run the real-file test.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("neb")

from chemparseplot.parse.trajectory import hdf5
from chemparseplot.parse.trajectory.band_h5 import (
    CHEMGP,
    GPRIDGE,
    band_frames,
    convert_layout,
    detect_layout,
    read_band,
    read_observations,
    write_observation_archive,
)
from tests.parse.test_band_h5 import (
    N_ATOMS,
    N_IMAGES,
    N_ROWS,
    Z,
    _band_arrays,
    write_chemgp,
    write_gpridge,
)

pytestmark = pytest.mark.neb


@pytest.fixture
def gpridge_file(tmp_path):
    return write_gpridge(tmp_path / "band.h5")


@pytest.fixture
def chemgp_file(tmp_path):
    return write_chemgp(tmp_path / "neb_result.h5")


def test_hdf5_readers_take_gpridge(gpridge_file):
    data = hdf5.result_to_profile_dat(str(gpridge_file))
    assert data.shape == (5, N_IMAGES)
    np.testing.assert_allclose(data[2], _band_arrays()[1])
    assert len(hdf5.load_neb_history(str(gpridge_file))) == 1
    dats = hdf5.history_to_profile_dats(str(gpridge_file))
    np.testing.assert_allclose(dats[-1], data)
    atoms = hdf5.result_to_atoms_list(str(gpridge_file), atomic_numbers=Z)
    assert atoms[0].get_chemical_symbols() == ["H", "O", "H"]
    np.testing.assert_allclose(atoms[1].get_forces(), -_band_arrays()[2][1])


def test_chemgp_reader_unchanged_with_override(chemgp_file):
    result = hdf5.load_neb_result(str(chemgp_file), atomic_numbers=[6, 6, 6])
    np.testing.assert_array_equal(result.metadata["atomic_numbers"], [6, 6, 6])
    np.testing.assert_allclose(result.path.f_para, np.zeros(N_IMAGES))


def test_rmsd_gradient_projection_recovers_linear_energy():
    rng = np.random.default_rng(3)
    ref = rng.random((N_ATOMS, 3))
    prod = ref + rng.random((N_ATOMS, 3))
    x = ref[None] + rng.random((4, N_ATOMS, 3))

    def rmsd(a, b):
        return np.sqrt(((a - b) ** 2).sum(axis=(-1, -2)) / N_ATOMS)

    r, p = rmsd(x, ref[None]), rmsd(x, prod[None])
    a, b = 0.7, -1.3
    g = a * (x - ref) / (N_ATOMS * r[:, None, None]) + b * (x - prod) / (
        N_ATOMS * p[:, None, None]
    )
    gr, gp = hdf5._rmsd_gradient_projection(x, g, ref=ref, prod=prod, rmsd_r=r, rmsd_p=p)
    np.testing.assert_allclose(gr, a)
    np.testing.assert_allclose(gp, b)


def test_landscape_with_observations(gpridge_file, monkeypatch):
    pytest.importorskip("polars")

    def plain_rmsd(atoms_list, ira_instance, ira_kmax, ref_a=None, ref_b=None):
        ref_a = atoms_list[0] if ref_a is None else ref_a
        ref_b = atoms_list[-1] if ref_b is None else ref_b

        def one(ref):
            return np.array(
                [
                    np.sqrt(((a.positions - ref.positions) ** 2).sum(1).mean())
                    for a in atoms_list
                ]
            )

        return one(ref_a), one(ref_b)

    monkeypatch.setattr(hdf5, "calculate_landscape_coords", plain_rmsd)
    df = hdf5.history_to_landscape_df(str(gpridge_file), atomic_numbers=Z)
    assert df.height == N_IMAGES
    df = hdf5.history_to_landscape_df(
        str(gpridge_file), atomic_numbers=Z, observations=True
    )
    assert df.height == N_IMAGES + N_ROWS - 1
    assert df.filter(df["step"] == hdf5.OBSERVATION_STEP).height == N_ROWS - 1
    assert df["step"].max() == 0
    assert np.isfinite(df["grad_r"].to_numpy()).all()


# --- A real gpridge run ---


@pytest.mark.skipif(
    not os.environ.get("CHEMPARSEPLOT_GPRIDGE_BAND"),
    reason="set CHEMPARSEPLOT_GPRIDGE_BAND to a copy of a gpridge band.h5",
)
def test_real_gpridge_band(tmp_path):
    pytest.importorskip("readcon")
    src = Path(os.environ["CHEMPARSEPLOT_GPRIDGE_BAND"])
    assert detect_layout(src) == GPRIDGE
    band = read_band(src)
    assert band.atomic_numbers is not None, "keep obs-archive or band.con beside band.h5"
    assert len(band_frames(band)) == band.n_images
    obs = read_observations(src)
    assert obs.positions.shape[1:] == (band.natoms, 3)
    data = hdf5.result_to_profile_dat(str(src))
    assert data.shape == (5, band.n_images)
    imax = int(np.argmax(band.energies))
    assert data[2][imax] - data[2][0] == pytest.approx(
        band.summary["barrier_eV"], abs=1e-6
    )
    dst = convert_layout(src, tmp_path / "neb_result.h5", CHEMGP)
    assert np.array_equal(
        hdf5.load_neb_result(str(dst)).metadata["atomic_numbers"], band.atomic_numbers
    )
    readcon_db = pytest.importorskip("readcon_db")
    if hasattr(readcon_db, "ObservationArchive"):
        n = write_observation_archive(obs, tmp_path / "obs-archive")
        assert n == int(np.isfinite(obs.energies).sum())
        with readcon_db.ArchiveReader(str(tmp_path / "obs-archive")) as reader:
            assert len(reader) == n
