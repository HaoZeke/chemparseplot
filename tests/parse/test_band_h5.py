# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Tests for the ChemGP and gpridge NEB band HDF5 layouts.

The files are written here with h5py in the shape each program writes. Set
``CHEMPARSEPLOT_GPRIDGE_BAND`` to a copy of a gpridge ``band.h5`` (with its
``obs-archive`` and ``band.con`` beside it) to run the real-file test.
"""

import os
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import skip_if_not_env

skip_if_not_env("neb")

import h5py

from chemparseplot.parse.trajectory import band_h5, hdf5
from chemparseplot.parse.trajectory.band_h5 import (
    CHEMGP,
    GPRIDGE,
    READCON,
    band_frames,
    convert_layout,
    detect_layout,
    discover_structure,
    observation_frames,
    read_band,
    read_observations,
    write_band_con,
    write_observation_archive,
)

pytestmark = pytest.mark.neb

N_IMAGES = 5
Z = np.array([1, 8, 1])  # not grouped by element, so CON storage permutes it
N_ATOMS = Z.size
NDOF = 3 * N_ATOMS
N_ROWS = 7


def _band_arrays():
    rng = np.random.default_rng(7)
    base = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [1.2, 0.9, 0.0]])
    t = np.linspace(0.0, 1.0, N_IMAGES)[:, None, None]
    positions = base[None] + t * np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-2.0, 0.4, 0.3]]
    )
    positions = positions + 1e-3 * rng.standard_normal(positions.shape)
    energies = -10.0 + 0.8 * np.sin(np.pi * t.reshape(-1))
    gradients = 0.1 * rng.standard_normal((N_IMAGES, N_ATOMS, 3))
    return positions, energies, gradients


def _training_arrays():
    rng = np.random.default_rng(11)
    positions, _, _ = _band_arrays()
    rows = positions[rng.integers(0, N_IMAGES, N_ROWS)]
    rows = rows + 0.05 * rng.standard_normal(rows.shape)
    energies = -10.0 + rng.random(N_ROWS)
    energies[3] = np.nan  # gpridge writes NaN for a row without an energy
    gradients = 0.2 * rng.standard_normal((N_ROWS, N_ATOMS, 3))
    return rows, energies, gradients


def write_gpridge(path: Path, *, training=True) -> Path:
    """A ``band.h5`` as ``gprn`` writes it: flat float64 datasets."""
    positions, energies, gradients = _band_arrays()
    with h5py.File(path, "w") as f:
        if training:
            rows, e, g = _training_arrays()
            f["training/n_rows"] = np.array([float(N_ROWS)])
            f["training/dof"] = np.array([float(NDOF)])
            f["training/positions"] = rows.reshape(-1)
            f["training/gradients"] = g.reshape(-1)
            f["training/energies"] = e
        for i in range(N_IMAGES):
            f[f"converged/{i}/positions"] = positions[i].reshape(-1)
            f[f"converged/{i}/gradient"] = gradients[i].reshape(-1)
            f[f"converged/{i}/energy"] = np.array([energies[i]])
        imax = int(np.argmax(energies))
        f["summary/barrier_eV"] = np.array([energies[imax] - energies[0]])
        f["summary/barrier_reverse_eV"] = np.array([energies[imax] - energies[-1]])
        f["summary/oracle_calls"] = np.array([42.0])
        f["summary/converged"] = np.array([1.0])
        f["summary/max_energy_image"] = np.array([float(imax)])
    return path


def write_chemgp(path: Path) -> Path:
    positions, energies, gradients = _band_arrays()
    with h5py.File(path, "w") as f:
        g = f.create_group("path")
        g["images"] = positions.reshape(N_IMAGES, -1)
        g["energies"] = energies
        g["gradients"] = gradients.reshape(N_IMAGES, -1)
        g["f_para"] = np.zeros(N_IMAGES)
        g["rxn_coord"] = np.linspace(0.0, 1.0, N_IMAGES)
        m = f.create_group("metadata")
        m["atomic_numbers"] = Z.astype(np.int32)
        m["cell"] = np.diag([12.0, 13.0, 14.0]).reshape(9)
        m["converged"] = True
        m["oracle_calls"] = 9
        m["max_energy_image"] = 2
        f["convergence/max_force"] = np.array([1.0, 0.5, 0.1])
    return path


@pytest.fixture
def gpridge_file(tmp_path):
    return write_gpridge(tmp_path / "band.h5")


@pytest.fixture
def chemgp_file(tmp_path):
    return write_chemgp(tmp_path / "neb_result.h5")


# --- Layout detection ---


def test_detect_layout(gpridge_file, chemgp_file, tmp_path):
    assert detect_layout(gpridge_file) == GPRIDGE
    assert detect_layout(chemgp_file) == CHEMGP
    other = tmp_path / "other.h5"
    with h5py.File(other, "w") as f:
        f["grids/x"] = np.zeros(3)
    with pytest.raises(ValueError, match="not a NEB band file"):
        detect_layout(other)


def test_gpridge_without_band_is_rejected(tmp_path):
    path = tmp_path / "band.h5"
    with h5py.File(path, "w") as f:
        f["training/n_rows"] = np.array([0.0])
    with pytest.raises(ValueError, match="no /converged"):
        read_band(path)


# --- Readers ---


def test_read_gpridge_band(gpridge_file):
    positions, energies, gradients = _band_arrays()
    band = read_band(gpridge_file)
    assert band.layout == GPRIDGE
    assert band.positions.shape == (N_IMAGES, N_ATOMS, 3)
    np.testing.assert_allclose(band.positions, positions)
    np.testing.assert_allclose(band.energies, energies)
    np.testing.assert_allclose(band.forces, -gradients)
    assert band.atomic_numbers is None
    assert band.cell is None
    assert band.summary["oracle_calls"] == 42.0


def test_read_chemgp_band(chemgp_file):
    band = read_band(chemgp_file)
    assert band.layout == CHEMGP
    np.testing.assert_array_equal(band.atomic_numbers, Z)
    np.testing.assert_allclose(band.cell, np.diag([12.0, 13.0, 14.0]))
    assert band.summary["oracle_calls"] == 9
    np.testing.assert_allclose(band.summary["convergence/max_force"], [1.0, 0.5, 0.1])


def test_caller_structure_wins(chemgp_file):
    band = read_band(chemgp_file, atomic_numbers=[6, 6, 6], cell=[5.0, 6.0, 7.0])
    np.testing.assert_array_equal(band.atomic_numbers, [6, 6, 6])
    np.testing.assert_allclose(band.cell, np.diag([5.0, 6.0, 7.0]))
    with pytest.raises(ValueError, match="2 atomic numbers for 3 atoms"):
        read_band(chemgp_file, atomic_numbers=[1, 1])


def test_read_observations(gpridge_file):
    rows, energies, gradients = _training_arrays()
    obs = read_observations(gpridge_file, atomic_numbers=Z)
    assert len(obs) == N_ROWS
    np.testing.assert_allclose(obs.positions, rows)
    np.testing.assert_allclose(obs.forces, -gradients)
    assert np.isnan(obs.energies[3])
    np.testing.assert_allclose(np.delete(obs.energies, 3), np.delete(energies, 3))


def test_chemgp_has_no_observations(chemgp_file):
    with pytest.raises(ValueError, match="no /training"):
        read_observations(chemgp_file)


# --- Frames and archives ---


def test_band_frames(gpridge_file):
    readcon = pytest.importorskip("readcon")
    band = read_band(gpridge_file, atomic_numbers=Z)
    frames = band_frames(band)
    assert len(frames) == N_IMAGES
    text = readcon.write_con_string(frames)
    back = readcon.read_con_string(text)
    for i, frame in enumerate(back):
        order = np.argsort([a.atom_id for a in frame.atoms])
        np.testing.assert_allclose(
            frame.coords_array()[order], band.positions[i], atol=1e-6
        )
        np.testing.assert_allclose(frame.forces_array()[order], band.forces[i], atol=1e-6)
        assert frame.metadata["energy"] == pytest.approx(band.energies[i])
        assert frame.metadata["neb_bead"] == i
        assert frame.metadata["pbc"] == [False, False, False]
        symbols = [frame.atoms[j].symbol for j in order]
        assert symbols == ["H", "O", "H"]


def test_frames_need_atomic_numbers(gpridge_file):
    pytest.importorskip("readcon")
    with pytest.raises(ValueError, match="atomic numbers are needed"):
        band_frames(read_band(gpridge_file))


def test_observation_frames_keep_missing_energy_out(gpridge_file):
    pytest.importorskip("readcon")
    frames = observation_frames(read_observations(gpridge_file, atomic_numbers=Z))
    assert len(frames) == N_ROWS
    assert "energy" not in frames[3].metadata
    assert "energy" in frames[0].metadata


def test_observation_archive_round_trip(gpridge_file, tmp_path):
    readcon_db = pytest.importorskip("readcon_db")
    if not hasattr(readcon_db, "ObservationArchive"):
        pytest.skip("readcon-db without the Python archive writer")
    obs = read_observations(gpridge_file, atomic_numbers=Z, cell=[20.0, 20.0, 20.0])
    archive = tmp_path / "obs-archive"
    assert write_observation_archive(obs, archive) == N_ROWS - 1
    keep = np.flatnonzero(np.isfinite(obs.energies))
    with readcon_db.ArchiveReader(str(archive)) as reader:
        assert len(reader) == keep.size
        for stored, row in zip(reader, keep, strict=True):
            order = stored.caller_order
            np.testing.assert_allclose(
                stored.frame.coords_array()[order], obs.positions[row], atol=1e-9
            )
            np.testing.assert_allclose(
                stored.frame.forces_array()[order], obs.forces[row], atol=1e-9
            )
            assert stored.energy == pytest.approx(obs.energies[row])


def test_archive_refuses_skewed_cell(gpridge_file, tmp_path):
    readcon_db = pytest.importorskip("readcon_db")
    if not hasattr(readcon_db, "ObservationArchive"):
        pytest.skip("readcon-db without the Python archive writer")
    skew = np.array([[10.0, 0.0, 0.0], [2.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    obs = read_observations(gpridge_file, atomic_numbers=Z, cell=skew)
    with pytest.raises(ValueError, match="orthorhombic"):
        write_observation_archive(obs, tmp_path / "a")


def test_discover_from_archive(gpridge_file):
    readcon_db = pytest.importorskip("readcon_db")
    if not hasattr(readcon_db, "ObservationArchive"):
        pytest.skip("readcon-db without the Python archive writer")
    obs = read_observations(gpridge_file, atomic_numbers=Z, cell=[20.0, 21.0, 22.0])
    write_observation_archive(obs, gpridge_file.parent / "obs-archive")
    z, cell = discover_structure(gpridge_file)
    np.testing.assert_array_equal(z, Z)
    np.testing.assert_allclose(np.diag(cell), [20.0, 21.0, 22.0], atol=1e-9)
    band = read_band(gpridge_file)
    np.testing.assert_array_equal(band.atomic_numbers, Z)


def test_discover_from_con(gpridge_file):
    readcon = pytest.importorskip("readcon")
    band = read_band(gpridge_file, atomic_numbers=Z, cell=[15.0, 15.0, 15.0])
    readcon.write_con(str(gpridge_file.with_suffix(".con")), band_frames(band))
    assert discover_structure(gpridge_file) is not None
    found = read_band(gpridge_file)
    np.testing.assert_array_equal(found.atomic_numbers, Z)
    np.testing.assert_allclose(found.cell, np.diag([15.0, 15.0, 15.0]), atol=1e-9)


def test_discover_nothing(gpridge_file):
    assert discover_structure(gpridge_file) is None


# --- Layout conversion ---


def test_gpridge_to_chemgp(gpridge_file, tmp_path):
    dst = convert_layout(
        gpridge_file, tmp_path / "neb_result.h5", CHEMGP, atomic_numbers=Z
    )
    assert detect_layout(dst) == CHEMGP
    result = hdf5.load_neb_result(str(dst))
    band = read_band(gpridge_file)
    np.testing.assert_allclose(result.path.energies, band.energies)
    np.testing.assert_allclose(result.path.images, band.positions.reshape(N_IMAGES, -1))
    np.testing.assert_array_equal(result.metadata["atomic_numbers"], Z)
    assert result.metadata["oracle_calls"] == 42
    assert result.path.rxn_coord[0] == 0.0
    assert np.all(np.diff(result.path.rxn_coord) > 0)
    assert result.path.f_para[0] == 0.0
    assert result.path.f_para[-1] == 0.0
    obs = read_observations(dst)
    assert len(obs) == N_ROWS
    with pytest.raises(FileExistsError):
        convert_layout(gpridge_file, dst, CHEMGP)


def test_chemgp_to_gpridge_round_trip(chemgp_file, tmp_path):
    dst = convert_layout(chemgp_file, tmp_path / "band.h5", GPRIDGE)
    assert detect_layout(dst) == GPRIDGE
    a, b = read_band(chemgp_file), read_band(dst, atomic_numbers=Z)
    np.testing.assert_allclose(b.positions, a.positions)
    np.testing.assert_allclose(b.gradients, a.gradients)
    np.testing.assert_allclose(b.energies, a.energies)
    assert b.summary["max_energy_image"] == 2
    assert b.summary["barrier_eV"] == pytest.approx(a.energies[2] - a.energies[0])
    with pytest.raises(ValueError, match="unknown layout"):
        convert_layout(chemgp_file, tmp_path / "x.h5", "eon")


# --- The trajectory.hdf5 readers on a gpridge file ---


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


def test_module_exports():
    assert set(band_h5.__all__) <= set(dir(band_h5))


# --- gpridge readcon output and the newer HDF5 schemas ---


def _band_with_summary(path):
    band = read_band(path, atomic_numbers=Z, cell=[15.0, 15.0, 15.0])
    return band


def test_band_con_round_trip_with_summary(gpridge_file, tmp_path):
    pytest.importorskip("readcon")
    band = _band_with_summary(gpridge_file)
    con = write_band_con(band, tmp_path / "band.con")
    assert detect_layout(con) == READCON
    back = read_band(con)
    assert back.layout == READCON
    np.testing.assert_allclose(back.positions, band.positions, atol=1e-9)
    np.testing.assert_allclose(back.energies, band.energies)
    np.testing.assert_allclose(back.forces, band.forces, atol=1e-9)
    np.testing.assert_array_equal(back.atomic_numbers, Z)
    np.testing.assert_allclose(back.cell, np.diag([15.0, 15.0, 15.0]), atol=1e-9)
    assert back.summary["oracle_calls"] == 42
    assert back.summary["max_energy_image"] == band.summary["max_energy_image"]
    assert back.moving.all()


def test_band_con_keeps_fixed_atoms(gpridge_file, tmp_path):
    readcon = pytest.importorskip("readcon")
    band = _band_with_summary(gpridge_file)
    pinned = band_h5.NebBand(
        layout=band.layout,
        positions=band.positions,
        energies=band.energies,
        gradients=band.gradients,
        atomic_numbers=band.atomic_numbers,
        cell=band.cell,
        summary=band.summary,
        moving=np.array([True, False, True]),
    )
    con = write_band_con(pinned, tmp_path / "band.con")
    frames = readcon.read_con(str(con))
    roles = [f.metadata["role"] for f in frames]
    assert roles[0] == "reactant" and roles[-1] == "product"
    assert roles.count("climbing") == 1
    assert "neb_summary" in frames[0].metadata
    assert all("neb_summary" not in f.metadata for f in frames[1:])
    np.testing.assert_array_equal(read_band(con).moving, [True, False, True])


def test_band_from_corpus_and_trajectory_metadata(gpridge_file, tmp_path):
    readcon = pytest.importorskip("readcon")
    readcon_db = pytest.importorskip("readcon_db")
    if not hasattr(readcon_db, "ArchiveReader"):
        pytest.skip("readcon-db without ArchiveReader (0.2.5)")
    band = _band_with_summary(gpridge_file)
    con = write_band_con(band, tmp_path / "band.con")
    corpus = tmp_path / "band.con.corpus"
    db = readcon_db.ConCorpus(str(corpus))
    db.append_trajectory_frames(1, list(readcon.read_con(str(con))))
    has_meta = hasattr(db, "set_trajectory_metadata")
    if has_meta:
        db.set_trajectory_metadata(1, {"run": "corpus"})
    del db
    back = read_band(corpus)
    np.testing.assert_allclose(back.positions, band.positions, atol=1e-9)
    assert back.summary["oracle_calls"] == 42
    if has_meta:
        assert back.summary["run"] == "corpus"


def test_observations_from_an_archive(gpridge_file, tmp_path):
    readcon_db = pytest.importorskip("readcon_db")
    if not hasattr(readcon_db, "ObservationArchive"):
        pytest.skip("readcon-db without the Python archive writer")
    obs = read_observations(gpridge_file, atomic_numbers=Z, cell=[20.0, 20.0, 20.0])
    write_observation_archive(obs, tmp_path / "obs-archive")
    back = read_observations(tmp_path / "obs-archive")
    keep = np.isfinite(obs.energies)
    np.testing.assert_allclose(back.positions, obs.positions[keep], atol=1e-9)
    np.testing.assert_allclose(back.gradients, obs.gradients[keep], atol=1e-9)
    np.testing.assert_allclose(back.energies, obs.energies[keep])
    np.testing.assert_array_equal(back.atomic_numbers, Z)


def write_full_h5(path: Path) -> Path:
    """gprn --full-h5: the ChemGP layout plus 2-D /training and /summary."""
    positions, energies, gradients = _band_arrays()
    rows, e, g = _training_arrays()
    with h5py.File(path, "w") as f:
        f.attrs["schema"] = band_h5.NEB_BAND_SCHEMA
        f["path/images"] = positions.reshape(N_IMAGES, -1)
        f["path/energies"] = energies
        f["path/gradients"] = gradients.reshape(N_IMAGES, -1)
        f["path/f_para"] = np.zeros(N_IMAGES)
        f["path/rxn_coord"] = np.linspace(0.0, 1.0, N_IMAGES)
        f["metadata/atomic_numbers"] = Z.astype(np.int32)
        f["metadata/converged"] = np.array([1], dtype=np.int32)
        f["metadata/oracle_calls"] = np.array([42], dtype=np.int32)
        f["metadata/max_energy_image"] = np.array([2], dtype=np.int32)
        f["training/positions"] = rows.reshape(N_ROWS, -1)
        f["training/gradients"] = g.reshape(N_ROWS, -1)
        f["training/energies"] = e
        f["summary/barrier_eV"] = np.array([energies.max() - energies[0]])
        f["trace/n_records"] = np.array([0.0])
    return path


def test_full_h5_schema(tmp_path):
    path = write_full_h5(tmp_path / "band.h5")
    assert detect_layout(path) == CHEMGP
    band = read_band(path)
    np.testing.assert_array_equal(band.atomic_numbers, Z)
    assert band.summary["oracle_calls"] == 42
    assert band.summary["barrier_eV"] == pytest.approx(
        band.energies.max() - band.energies[0]
    )
    obs = read_observations(path)
    assert len(obs) == N_ROWS
    np.testing.assert_allclose(obs.positions, _training_arrays()[0])


def test_gp_trace_file_points_to_the_readcon_band(tmp_path):
    path = tmp_path / "band.h5"
    with h5py.File(path, "w") as f:
        f.attrs["schema"] = band_h5.GP_TRACE_SCHEMA
        f["trace/n_records"] = np.array([0.0])
    with pytest.raises(ValueError, match="band.con"):
        detect_layout(path)


def test_load_trajectory_reads_band_con(gpridge_file, tmp_path):
    pytest.importorskip("readcon")
    from chemparseplot.parse.trajectory.neb import load_trajectory

    band = _band_with_summary(gpridge_file)
    con = write_band_con(band, tmp_path / "band.con")
    atoms = load_trajectory(str(con))
    assert len(atoms) == N_IMAGES
    assert atoms[0].get_chemical_symbols() == ["H", "O", "H"]
    np.testing.assert_allclose(atoms[2].get_forces(), band.forces[2], atol=1e-9)
    assert atoms[2].get_potential_energy() == pytest.approx(band.energies[2])


def test_older_gprn_band_con_holds_gradients(gpridge_file, tmp_path):
    """gprn wrote gradients into the forces section before it wrote the
    run summary; such a file reads back with the physical forces."""
    readcon = pytest.importorskip("readcon")
    band = _band_with_summary(gpridge_file)
    frames = band_frames(band)
    for frame, grad in zip(frames, band.gradients, strict=True):
        meta = dict(frame.metadata)
        frame.metadata = meta
        for atom, g in zip(frame.atoms, grad, strict=True):
            atom.fx, atom.fy, atom.fz = (float(v) for v in g)
    legacy = [
        readcon.ConFrame(
            f.cell,
            f.angles,
            list(f.atoms),
            ["Generated by gprn", ""],
            None,
            dict(f.metadata),
        )
        for f in frames
    ]
    con = tmp_path / "band.con"
    readcon.write_con(str(con), legacy)
    back = read_band(con, atomic_numbers=Z)
    np.testing.assert_allclose(back.forces, band.forces, atol=1e-9)


@pytest.mark.parametrize("layout", [CHEMGP, GPRIDGE])
def test_computed_band_is_self_contained(layout, gpridge_file, tmp_path):
    from dataclasses import replace

    band = read_band(gpridge_file, atomic_numbers=Z, cell=[7, 8, 9])
    band = replace(band, moving=np.array([True, False, True]))
    obs = read_observations(gpridge_file, atomic_numbers=Z, cell=[7, 8, 9])
    out = tmp_path / "computed.h5"
    bad = replace(obs, atomic_numbers=np.array([8, 1, 1]))
    with pytest.raises(ValueError, match="atom identities"):
        band_h5.write_band_h5(band, out, observations=bad)
    assert not out.exists()
    band_h5.write_band_h5(band, out, layout=layout, observations=obs)
    back = read_band(out)
    np.testing.assert_array_equal(back.atomic_numbers, Z)
    np.testing.assert_array_equal(back.cell, band.cell)
    np.testing.assert_array_equal(back.moving, band.moving)
    np.testing.assert_array_equal(back.forces, band.forces)
    np.testing.assert_array_equal(read_observations(out).energies, obs.energies)
    with pytest.raises(FileExistsError):
        band_h5.write_band_h5(band, out)


def test_convert_readcon_band_to_hdf5(gpridge_file, tmp_path):
    band = _band_with_summary(gpridge_file)
    con = write_band_con(band, tmp_path / "reaction.con")
    out = convert_layout(con, tmp_path / "converted.h5", CHEMGP)
    np.testing.assert_allclose(read_band(out).energies, band.energies)
