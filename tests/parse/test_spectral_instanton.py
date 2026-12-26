import dataclasses
import json
from pathlib import Path

import numpy as np
import pint
import pytest

from chemparseplot.parse.con.io import read_con_frames, write_con_frames
from chemparseplot.parse.eon.con_io import write_corpus_trajectory
from chemparseplot.parse.spectral_instanton import (
    REPORT_KEY,
    OrbitRecord,
    OrbitResidual,
    read_oracle_batch,
    read_orbit,
    read_orbit_corpus,
    write_orbit,
)
from chemparseplot.units import Q_

readcon = pytest.importorskip("readcon")

REPORT = Path(__file__).parents[1] / "fixtures/spectral_instanton/eckart-report.json"

SOURCE = """spectral-instanton test
generated coordinates
12 12 12
90 90 90


1
2
1.0
H
Coordinates of Component 1
1 2 3 0 9
4 5 6 1 10
"""


def store_node(directory, index, *, geometry=SOURCE, result="1\n1 2 3\n4 5 6\n"):
    (directory / f"geom-{index}.con").write_text(geometry)
    (directory / f"result-{index}.txt").write_text(result)


def test_reads_sidecars_with_numeric_indices_and_fixed_mask(tmp_path):
    for i in range(11):
        store_node(tmp_path, i, result=f"{i}\n1 2 3\n4 5 6\n")
    batch = read_oracle_batch(tmp_path)
    np.testing.assert_array_equal(batch.energy.magnitude, np.arange(11))
    np.testing.assert_array_equal(batch.mobile, [True, False])
    np.testing.assert_array_equal(batch.positions.shape, (11, 2, 3))
    np.testing.assert_array_equal(batch.forces.magnitude[0, 1], [4, 5, 6])
    assert batch.atom_ids == (9, 10)
    assert batch.symbols == ("H", "H")
    (tmp_path / "result-2.txt").unlink()
    with pytest.raises(ValueError, match="2"):
        read_oracle_batch(tmp_path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"geometry": SOURCE.replace("3 0 9", "3 0 8")}, "atom identities.*node 1"),
        ({"geometry": SOURCE.replace("1.0\nH", "1.0\nHe")}, "atom identities.*node 1"),
        ({"geometry": SOURCE.replace("1.0\nH", "2.0\nH")}, "atom identities.*node 1"),
        ({"geometry": SOURCE.replace("6 1 10", "6 0 10")}, "atom identities.*node 1"),
        ({"geometry": SOURCE.replace("12 12 12", "12 12 13")}, "cell differs at node 1"),
        ({"geometry": SOURCE.replace("90 90 90", "90 90 80")}, "cell differs at node 1"),
        ({"result": "1\n1 2 3\n"}, "invalid energy/force record at node 1"),
        ({"result": "1\n1 2 3\n4 5\n"}, "invalid energy/force record at node 1"),
        ({"result": "1 2\n1 2 3\n4 5 6\n"}, "invalid energy/force record at node 1"),
        ({"result": ""}, "invalid energy/force record at node 1"),
        ({"result": "nan\n1 2 3\n4 5 6\n"}, "nonfinite.*node 1"),
        ({"result": "1\n1 2 inf\n4 5 6\n"}, "nonfinite.*node 1"),
    ],
)
def test_names_the_node_that_breaks_a_batch(tmp_path, change, message):
    store_node(tmp_path, 0)
    store_node(tmp_path, 1, **change)
    with pytest.raises(ValueError, match=message):
        read_oracle_batch(tmp_path)


def test_refuses_an_empty_directory_and_a_repeated_node(tmp_path):
    with pytest.raises(ValueError, match="no oracle geometry files"):
        read_oracle_batch(tmp_path)
    store_node(tmp_path, 1)
    (tmp_path / "geom-01.con").write_text(SOURCE)
    with pytest.raises(ValueError, match="duplicate node 1"):
        read_oracle_batch(tmp_path)


def test_refuses_a_gap_in_the_geometry_sequence(tmp_path):
    store_node(tmp_path, 0)
    store_node(tmp_path, 2)
    with pytest.raises(ValueError, match=r"missing \[1\], unexpected \[2\]"):
        read_oracle_batch(tmp_path)


def test_refuses_an_atom_that_is_fixed_in_one_direction(tmp_path):
    frame = readcon.ConFrame(
        [12.0] * 3,
        [90.0] * 3,
        [readcon.Atom("H", 1.0, 2.0, 3.0, fixed=[True, False, False], mass=1.0)],
    )
    write_con_frames(tmp_path / "geom-0.con", [frame])
    (tmp_path / "result-0.txt").write_text("1\n1 2 3\n")
    with pytest.raises(ValueError, match="whole-atom fixed masks"):
        read_oracle_batch(tmp_path)


def test_converts_the_declared_length_and_mass_units(tmp_path):
    atom = readcon.Atom("H", 1.0, 2.0, 3.0, atom_id=5, mass=1.66053906660e-27)
    units = {"length": "bohr", "energy": "eV", "mass": "kg"}
    frame = readcon.ConFrame([10.0] * 3, [90.0] * 3, [atom], metadata={"units": units})
    write_con_frames(tmp_path / "geom-0.con", [frame])
    (tmp_path / "result-0.txt").write_text("1\n1 2 3\n")
    batch = read_oracle_batch(tmp_path)
    # CODATA 2018: one dalton is 1.66053906660(50)e-27 kg, and one bohr is
    # 0.529177210903(80) angstrom.
    assert batch.masses.to("amu").magnitude == pytest.approx([1], rel=1e-10, abs=0)
    assert batch.cell.to("angstrom").magnitude == pytest.approx([5.29177210903] * 3)
    np.testing.assert_allclose(
        batch.positions.to("angstrom").magnitude[0, 0],
        0.529177210903 * np.array([1, 2, 3]),
        rtol=1e-10,
    )


def test_refuses_a_massless_atom(tmp_path):
    store_node(tmp_path, 0, geometry=SOURCE.replace("1.0\nH", "0.0\nH"))
    with pytest.raises(ValueError, match="masses must be positive"):
        read_oracle_batch(tmp_path)


# Three oxygens and hydrogens in an order that a CON writer regroups by species.
IDS = (9, 4, 7)
NODES = 9


@pytest.fixture
def record(tmp_path):
    rng = np.random.default_rng(20261213)
    symbols = ("H", "O", "H")
    for i in range(NODES):
        xyz = rng.normal(size=(3, 3)) / 3
        atoms = [
            readcon.Atom(
                symbol,
                *map(float, row),
                fixed=[symbol == "O"] * 3,
                atom_id=atom_id,
                mass={"H": 1.00784, "O": 15.999}[symbol],
            )
            for symbol, atom_id, row in zip(symbols, IDS, xyz, strict=True)
        ]
        frame = readcon.ConFrame([11.0, 12.0, 13.0], [90.0, 90.0, 80.0], atoms)
        write_con_frames(tmp_path / f"geom-{i}.con", [frame])
        rows = "\n".join(
            " ".join(map(repr, map(float, r))) for r in rng.normal(size=(3, 3))
        )
        (tmp_path / f"result-{i}.txt").write_text(f"{float(rng.normal())!r}\n{rows}\n")
    return OrbitRecord(
        read_oracle_batch(tmp_path),
        node=np.arange(NODES),
        phase=np.linspace(0, 0.5, NODES),
        temperature=Q_(200.0, "kelvin"),
        reference=Q_(-1 / 3, "eV"),
        nodes=NODES,
        cosines=4,
        converged=True,
        residual=OrbitResidual(2.5e-7, "maximum", "hartree**0.5"),
        fluctuation_nodes=128,
        producer="solver 1.2.3",
    )


def rows_of(batch, nodes):
    """The same batch with only some of its nodes."""
    return dataclasses.replace(
        batch,
        positions=batch.positions[nodes],
        energy=batch.energy[nodes],
        forces=batch.forces[nodes],
    )


def test_an_orbit_file_returns_every_number_and_label(tmp_path, record):
    path = write_orbit(tmp_path / "orbit.con", record)
    again = read_orbit(path)
    order = [again.batch.atom_ids.index(i) for i in record.batch.atom_ids]
    assert sorted(again.batch.atom_ids) == sorted(IDS)
    for name in ("positions", "forces"):
        stored, given = getattr(again.batch, name), getattr(record.batch, name)
        assert stored.units == given.units
        np.testing.assert_array_equal(stored.magnitude[:, order], given.magnitude)
    for name in ("energy", "cell", "angles"):
        stored, given = getattr(again.batch, name), getattr(record.batch, name)
        assert stored.units == given.units
        np.testing.assert_array_equal(stored.magnitude, given.magnitude)
    np.testing.assert_array_equal(
        again.batch.masses.magnitude[order], record.batch.masses.magnitude
    )
    np.testing.assert_array_equal(again.batch.mobile[order], record.batch.mobile)
    assert [again.batch.symbols[i] for i in order] == list(record.batch.symbols)
    np.testing.assert_array_equal(again.node, record.node)
    np.testing.assert_array_equal(again.phase, record.phase)
    assert again.temperature == record.temperature
    assert again.reference == record.reference
    for name in (
        "nodes",
        "cosines",
        "converged",
        "basis",
        "coefficient_unit",
        "residual",
        "fluctuation_nodes",
        "producer",
    ):
        assert getattr(again, name) == getattr(record, name)
    assert again.missing == ()


def test_an_orbit_keeps_the_orientation_of_its_cell(tmp_path, record):
    assert record.batch.lattice_vectors is None
    turned = [[0.0, 11.0, 0.0], [-12.0, 2.0, 0.0], [0.0, 0.0, 13.0]]
    for i in range(NODES):
        path = tmp_path / f"geom-{i}.con"
        frame = read_con_frames(path)[0]
        frame.metadata = {**frame.metadata, "lattice_vectors": turned}
        write_con_frames(path, [frame])
    batch = read_oracle_batch(tmp_path)
    np.testing.assert_array_equal(batch.lattice_vectors.to("angstrom").magnitude, turned)
    path = write_orbit(tmp_path / "orbit.con", dataclasses.replace(record, batch=batch))
    again = read_orbit(path).batch
    np.testing.assert_array_equal(again.lattice_vectors.to("angstrom").magnitude, turned)

    straight = [[11.0, 0.0, 0.0], [2.0, 12.0, 0.0], [0.0, 0.0, 13.0]]
    frame.metadata = {**frame.metadata, "lattice_vectors": straight}
    write_con_frames(tmp_path / "geom-4.con", [frame])
    with pytest.raises(ValueError, match="cell differs at node 4"):
        read_oracle_batch(tmp_path)


def test_the_frames_of_an_orbit_file_are_ordinary_con_frames(tmp_path, record):
    frames = read_con_frames(write_orbit(tmp_path / "orbit.con", record))
    assert [frame.frame_index for frame in frames] == list(range(NODES))
    np.testing.assert_array_equal(
        [frame.energy for frame in frames], record.batch.energy.magnitude
    )
    assert all(frame.has_forces for frame in frames)
    assert frames[3].metadata["tau_over_beta"] == 3 / 16
    assert {frame.metadata["temperature_K"] for frame in frames} == {200.0}


def test_a_partial_orbit_names_its_missing_nodes(tmp_path, record):
    kept = np.array([0, 1, 4, 8])
    partial = dataclasses.replace(
        record,
        batch=rows_of(record.batch, kept),
        node=kept,
        phase=record.phase[kept],
        converged=False,
        residual=None,
        fluctuation_nodes=None,
        producer=None,
    )
    again = read_orbit(write_orbit(tmp_path / "trial.con", partial))
    assert again.missing == (2, 3, 5, 6, 7)
    assert not again.converged
    assert (again.residual, again.fluctuation_nodes, again.producer) == (None,) * 3
    np.testing.assert_array_equal(again.phase, record.phase[kept])
    with pytest.raises(ValueError, match=r"lacks nodes \[2, 3, 5, 6, 7\]"):
        dataclasses.replace(partial, converged=True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"node": np.arange(NODES)[::-1]}, "node indices"),
        ({"node": np.arange(NODES) + 1}, "node indices"),
        ({"node": np.arange(NODES) / 1.0}, "node indices"),
        ({"node": np.arange(NODES - 1)}, "node indices"),
        ({"phase": np.linspace(0, 1, NODES)}, "imaginary times"),
        ({"phase": np.linspace(0.5, 0, NODES)}, "imaginary times"),
        ({"phase": np.full(NODES, np.nan)}, "imaginary times"),
        ({"phase": np.linspace(0.01, 0.5, NODES)}, "turning points"),
        ({"phase": np.linspace(0, 0.49, NODES)}, "turning points"),
        ({"temperature": Q_(0.0, "kelvin")}, "temperature"),
        ({"temperature": Q_(np.inf, "kelvin")}, "temperature"),
        ({"reference": Q_(np.nan, "eV")}, "reference"),
        ({"cosines": 0}, "cosine coefficients"),
        ({"cosines": NODES + 1}, "cosine coefficients"),
        ({"cosines": 4.0}, "cosine coefficients"),
        ({"basis": "sine"}, "basis"),
        ({"coefficient_unit": "eV"}, "coefficient unit"),
        ({"fluctuation_nodes": 0}, "fluctuation"),
        ({"residual": OrbitResidual(-1.0, "maximum", "")}, "residual"),
        ({"residual": OrbitResidual(np.nan, "maximum", "")}, "residual"),
    ],
)
def test_a_record_cannot_hold_contradictory_settings(record, change, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(record, **change)


@pytest.mark.parametrize("name", ["temperature", "reference"])
def test_a_record_checks_the_dimension_of_its_quantities(record, name):
    with pytest.raises(pint.DimensionalityError):
        dataclasses.replace(record, **{name: Q_(1.0, "angstrom")})


def rewrite(path, *, first=None, every=None, drop=()):
    """Store the frames of an orbit file again with changed metadata."""
    frames = read_con_frames(path)
    for i, frame in enumerate(frames):
        meta = {**frame.metadata, **(every or {})}
        if i == 0:
            meta["spectral_orbit"] = {**meta["spectral_orbit"], **(first or {})}
            for key in drop:
                meta["spectral_orbit"].pop(key)
        frame.metadata = meta
    return write_con_frames(path, frames)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"first": {"version": 2}}, "version 2"),
        ({"first": {"status": "done"}}, "status 'done'"),
        ({"first": {"basis": "sine"}}, "basis"),
        ({"drop": ("cosines", "reference_energy_eV")}, "cosines, reference_energy_eV"),
        ({"every": {"tau_over_beta": 0.25}}, "imaginary times"),
        ({"every": {"temperature_K": None}}, "temperature_K"),
    ],
)
def test_a_reader_refuses_a_record_it_cannot_interpret(tmp_path, record, change, message):
    path = write_orbit(tmp_path / "orbit.con", record)
    with pytest.raises(ValueError, match=message):
        read_orbit(rewrite(path, **change))


def test_a_reader_ignores_keys_that_version_one_does_not_define(tmp_path, record):
    path = write_orbit(tmp_path / "orbit.con", record)
    assert read_orbit(rewrite(path, first={"commit": "abc"})).cosines == 4


def test_a_reader_refuses_a_plain_trajectory_and_unequal_temperatures(tmp_path, record):
    frames = read_con_frames(write_orbit(tmp_path / "orbit.con", record))
    frames[2].metadata = {**frames[2].metadata, "temperature_K": 210.0}
    with pytest.raises(ValueError, match="temperature"):
        read_orbit(write_con_frames(tmp_path / "mixed.con", frames))
    with pytest.raises(ValueError, match="no spectral_orbit record"):
        read_orbit(write_con_frames(tmp_path / "plain.con", frames[1:]))


def test_a_reader_refuses_a_node_without_energy_or_forces(tmp_path, record):
    frames = read_con_frames(write_orbit(tmp_path / "orbit.con", record))
    source = frames[1]
    bare = readcon.ConFrame(
        source.cell,
        source.angles,
        [
            readcon.Atom(a.symbol, a.x, a.y, a.z, a.fixed, a.atom_id, a.mass)
            for a in source.atoms
        ],
        metadata=source.metadata,
    )
    with pytest.raises(ValueError, match="node 1 has no energy or no forces"):
        read_orbit(write_con_frames(tmp_path / "bare.con", [frames[0], bare]))


def test_a_reader_converts_atomic_units(tmp_path, record):
    frames = read_con_frames(write_orbit(tmp_path / "orbit.con", record))
    atomic = []
    for frame in frames:
        meta = dict(frame.metadata)
        meta["units"] = {"length": "bohr", "energy": "hartree"}
        atomic.append(
            readcon.ConFrame(frame.cell, frame.angles, frame.atoms, metadata=meta)
        )
    batch = read_orbit(write_con_frames(tmp_path / "atomic.con", atomic)).batch
    # CODATA 2018 values, the constants the CON format fixes.
    bohr, hartree = 0.529177210903, 27.211386245988
    np.testing.assert_allclose(
        batch.positions.to("angstrom").magnitude,
        [bohr * np.asarray(frame.xyz) for frame in frames],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        batch.forces.to("eV/angstrom").magnitude,
        [hartree / bohr * np.asarray(frame.forces_array()) for frame in frames],
        rtol=1e-10,
    )
    np.testing.assert_allclose(
        batch.energy.to("eV").magnitude,
        [hartree * frame.energy for frame in frames],
        rtol=1e-10,
    )


def same_orbit(got, want):
    """Both records hold the same numbers, atom for atom."""
    for name in ("positions", "forces", "energy", "masses", "cell", "angles"):
        np.testing.assert_array_equal(
            getattr(got.batch, name).magnitude, getattr(want.batch, name).magnitude
        )
    assert got.batch.atom_ids == want.batch.atom_ids
    assert got.batch.symbols == want.batch.symbols
    np.testing.assert_array_equal(got.node, want.node)
    np.testing.assert_array_equal(got.phase, want.phase)
    for name in (
        "temperature",
        "reference",
        "nodes",
        "cosines",
        "converged",
        "residual",
        "producer",
    ):
        assert getattr(got, name) == getattr(want, name)


@pytest.fixture
def corpus(tmp_path, record):
    """Orbits at 200 K and 150 K as trajectories 4 and 9, and a plain trajectory 12.

    The orbit at 200 K has the report of its temperature beside it.
    """
    pytest.importorskip("readcon_db")
    document = json.loads(REPORT.read_text(encoding="utf-8"))
    path = tmp_path / "orbits.db"
    files = {}
    for trajectory, kelvin, reported in ((4, 200.0, True), (9, 150.0, False)):
        orbit = dataclasses.replace(record, temperature=Q_(kelvin, "kelvin"))
        files[trajectory] = write_orbit(tmp_path / f"orbit-{trajectory}.con", orbit)
        row = {**document["results"][0], "temperature_k": kelvin}
        metadata = {REPORT_KEY: {**document, "results": [row]}} if reported else None
        write_corpus_trajectory(
            path,
            trajectory,
            read_con_frames(files[trajectory]),
            source=f"solver at {kelvin:g} K",
            metadata=metadata,
        )
    write_corpus_trajectory(path, 12, readcon.read_con_string(SOURCE), source="plain")
    return path, files


def test_a_corpus_returns_the_orbit_of_a_trajectory(corpus):
    path, files = corpus
    for trajectory, file in files.items():
        same_orbit(read_orbit(path, trajectory=trajectory), read_orbit(file))


def test_a_corpus_of_several_trajectories_needs_a_name(corpus):
    path, _ = corpus
    with pytest.raises(ValueError, match="3 trajectories, 4 to 12; name one"):
        read_orbit(path)
    with pytest.raises(KeyError):
        read_orbit(path, trajectory=77)
    with pytest.raises(ValueError, match="no spectral_orbit record in trajectory 12"):
        read_orbit(path, trajectory=12)


def test_a_corpus_of_one_orbit_needs_no_name(tmp_path, record):
    pytest.importorskip("readcon_db")
    file = write_orbit(tmp_path / "orbit.con", record)
    write_corpus_trajectory(tmp_path / "one.db", 41, read_con_frames(file))
    same_orbit(read_orbit(tmp_path / "one.db"), read_orbit(file))


def test_an_orbit_file_has_no_trajectories(tmp_path, record):
    file = write_orbit(tmp_path / "orbit.con", record)
    with pytest.raises(ValueError, match="has no trajectories"):
        read_orbit(file, trajectory=1)


def test_a_corpus_lists_its_orbits_with_their_reports(corpus):
    path, files = corpus
    first, second = read_orbit_corpus(path)
    assert (first.trajectory, second.trajectory) == (4, 9)
    assert (first.source, second.source) == ("solver at 200 K", "solver at 150 K")
    same_orbit(first.orbit, read_orbit(files[4]))
    same_orbit(second.orbit, read_orbit(files[9]))
    (row,) = first.report.rows
    assert row.temperature == Q_(200.0, "kelvin")
    assert second.report is None
