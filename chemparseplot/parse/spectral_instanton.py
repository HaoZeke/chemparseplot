"""Read and write the evaluated nodes of a spectral instanton orbit.

:func:`read_oracle_batch` reads what a solver leaves on disk for one batch: a
CON geometry and an energy/force sidecar for every node. Those files do not say
where on the orbit a node lies. :func:`write_orbit` and :func:`read_orbit` keep
the same data as CON frames with typed energies and forces, and add the
imaginary times, the temperature, the energy zero and the state of the solve.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pint import Quantity

from chemparseplot.parse.con.io import (
    _readcon,
    frame_energy_ev,
    frame_forces_ev_angstrom,
    frame_masses_amu,
    frame_positions_angstrom,
    read_con_frames,
    read_first_frame,
    write_con_frames,
)
from chemparseplot.parse.eon.con_io import (
    corpus_trajectory_ids,
    frame_unit_scales,
    iter_corpus_trajectories,
    read_corpus_trajectory,
)
from chemparseplot.parse.spectral_rate import RateReport, read_rate_report
from chemparseplot.units import Q_

_CARTESIAN_DIMENSIONS = 3

#: Version of the ``spectral_orbit`` record that this module reads and writes.
ORBIT_VERSION = 1

#: Cosine series of an orbit coordinate, with k counted from zero.
#: ``cosine`` is x(τ) = Σ c_k cos(2πkτ/β). ``orthonormal-cosine`` multiplies
#: every function with k > 0 by √2, so its coefficients are smaller by √2.
ORBIT_BASES = ("cosine", "orthonormal-cosine")

#: Key of the rate report in the metadata of a corpus trajectory that holds an
#: orbit.
REPORT_KEY = "spectral_rate_report"

_HALF_PERIOD = 0.5
_STATES = {"converged": True, "incomplete": False}
_HEADER_KEYS = (
    "status",
    "nodes",
    "cosines",
    "basis",
    "coefficient_unit",
    "reference_energy_eV",
)
_FRAME_KEYS = ("frame_index", "tau_over_beta", "temperature_K")


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class OracleBatch:
    """Trajectory and energies/forces in numeric node order.

    ``lattice_vectors`` holds the cell vectors as rows if the geometries store
    them. Without it, ``cell`` and ``angles`` describe a cell whose first vector
    lies along x.
    """

    positions: Quantity
    energy: Quantity
    forces: Quantity
    masses: Quantity
    mobile: np.ndarray
    cell: Quantity
    angles: Quantity
    atom_ids: tuple[int, ...]
    symbols: tuple[str, ...]
    lattice_vectors: Quantity | None = None


@dataclass(frozen=True)
class OrbitResidual:
    """Size of the stationarity residual, in the norm and unit the solver used."""

    value: float
    norm: str
    unit: str


def _is_count(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


@dataclass(frozen=True)
class OrbitRecord:
    """Evaluated nodes of a half orbit with the grid and settings they belong to.

    Row ``i`` of ``batch`` is node ``node[i]`` of an orbit grid with ``nodes``
    points. Its imaginary time is ``phase[i]``, a fraction of the full period,
    so the grid runs from 0 to 1/2 between the two turning points. ``cosines``
    counts the cosine coefficients per coordinate. ``basis`` and
    ``coefficient_unit`` state the convention of those coefficients (see
    :data:`ORBIT_BASES`). ``fluctuation_nodes`` counts the points of the separate
    grid on which the fluctuation determinant was evaluated.

    An orbit that is ``converged`` holds every node. Any other record is a
    trial, and ``missing`` lists the nodes it lacks.
    """

    batch: OracleBatch
    node: np.ndarray
    phase: np.ndarray
    temperature: Quantity
    reference: Quantity
    nodes: int
    cosines: int
    converged: bool
    basis: str = "cosine"
    coefficient_unit: str = "angstrom"
    residual: OrbitResidual | None = None
    fluctuation_nodes: int | None = None
    producer: str | None = None

    def __post_init__(self):
        node, phase = np.asarray(self.node), np.asarray(self.phase, dtype=float)
        object.__setattr__(self, "node", node)
        object.__setattr__(self, "phase", phase)
        rows = np.shape(self.batch.energy.magnitude)
        _require(
            node.dtype.kind in "iu"
            and node.shape == phase.shape == rows
            and (np.diff(node) > 0).all()
            and 0 <= node[0]
            and node[-1] < self.nodes,
            "node indices must be increasing integers of the orbit grid, one per row",
        )
        _require(
            (np.diff(phase) > 0).all() and 0 <= phase[0] and phase[-1] <= _HALF_PERIOD,
            "imaginary times must increase within half a period, from 0 to 1/2",
        )
        _require(
            (node[0] != 0 or phase[0] == 0)
            and (node[-1] != self.nodes - 1 or phase[-1] == _HALF_PERIOD),
            "the first and last node of the grid are the turning points at 0 and 1/2",
        )
        _require(
            0 < self.temperature.to("kelvin").magnitude < np.inf,
            "the temperature must be positive and finite",
        )
        _require(
            np.isfinite(self.reference.to("eV").magnitude),
            "the reference energy must be finite",
        )
        _require(
            _is_count(self.cosines) and 1 <= self.cosines <= self.nodes,
            f"{self.nodes} nodes determine 1 to {self.nodes} cosine coefficients, "
            f"not {self.cosines!r}",
        )
        _require(
            self.basis in ORBIT_BASES,
            f"basis {self.basis!r} is not one of {', '.join(ORBIT_BASES)}",
        )
        _require(
            Q_(1.0, self.coefficient_unit).check("[length]"),
            f"coefficient unit {self.coefficient_unit!r} is not a length",
        )
        _require(
            self.fluctuation_nodes is None
            or (_is_count(self.fluctuation_nodes) and self.fluctuation_nodes > 0),
            "the fluctuation grid needs a positive number of nodes",
        )
        _require(
            self.residual is None or 0 <= self.residual.value < np.inf,
            "the residual must be a finite nonnegative number",
        )
        _require(
            not (self.converged and self.missing),
            f"a converged orbit lacks nodes {list(self.missing)}",
        )

    @property
    def missing(self) -> tuple[int, ...]:
        """Nodes of the orbit grid that have no evaluation in this record."""
        return tuple(sorted(set(range(self.nodes)) - set(self.node.tolist())))


def _indexed(directory: Path, pattern: str) -> dict[int, Path]:
    paths = {}
    for path in directory.iterdir():
        if match := re.fullmatch(pattern, path.name):
            index = int(match[1])
            _require(index not in paths, f"duplicate node {index} in {directory}")
            paths[index] = path
    return paths


def _join_nodes(nodes: Iterable[tuple[int, Any, float, np.ndarray]]) -> OracleBatch:
    """Stack nodes that share their atoms, masses, fixed flags and cell.

    Each item holds the node index, its CON frame, the energy in eV and the
    forces in eV/Å in the row order of that frame.
    """
    positions, energy, forces = [], [], []
    identity = cell = None
    for index, frame, e, f in nodes:
        atoms = tuple(
            (atom.atom_id, atom.symbol, mass, tuple(atom.fixed))
            for atom, mass in zip(
                frame.atoms, frame_masses_amu(frame).tolist(), strict=True
            )
        )
        length_scale, _ = frame_unit_scales(frame)
        vectors = frame.metadata.get("lattice_vectors")
        box = (
            (np.asarray(frame.cell) * length_scale).tolist(),
            list(frame.angles),
            None if vectors is None else (np.asarray(vectors) * length_scale).tolist(),
        )
        if identity is None:
            identity, cell = atoms, box
        _require(
            identity == atoms,
            f"atom identities, masses, or fixed masks differ at node {index}",
        )
        _require(cell == box, f"cell differs at node {index}")
        xyz = frame_positions_angstrom(frame)
        _require(f.shape == xyz.shape, f"invalid energy/force record at node {index}")
        _require(
            np.isfinite(e) and np.isfinite(f).all() and np.isfinite(xyz).all(),
            f"nonfinite energy, forces or coordinates at node {index}",
        )
        positions.append(xyz)
        energy.append(e)
        forces.append(f)
    _require(identity, "a spectral orbit needs at least one node and one atom")
    atom_ids, symbols, masses, fixed = zip(*identity, strict=True)
    _require(len(set(atom_ids)) == len(atom_ids), "atom identifiers must be unique")
    _require(min(masses) > 0, "masses must be positive")
    _require(
        all(any(flags) == all(flags) for flags in fixed),
        "spectral oracle batches require whole-atom fixed masks",
    )
    lengths, angles, vectors = cell
    return OracleBatch(
        Q_(np.asarray(positions), "angstrom"),
        Q_(np.asarray(energy), "eV"),
        Q_(np.asarray(forces), "eV / angstrom"),
        Q_(np.asarray(masses), "amu"),
        np.asarray([not any(flags) for flags in fixed]),
        Q_(np.asarray(lengths), "angstrom"),
        Q_(np.asarray(angles), "degree"),
        atom_ids,
        symbols,
        None if vectors is None else Q_(np.asarray(vectors), "angstrom"),
    )


def read_oracle_batch(directory: str | Path) -> OracleBatch:
    """Read one complete spectral-instanton Slurm oracle batch.

    The spectral host writes one CON geometry and one scalar eV energy followed
    by Cartesian eV/Å force rows for each node. This reader checks node and
    atom order, masses, and fixed flags across frames. CON input uses readcon,
    and lengths and masses follow the units each frame declares.

    The caller supplies the sampling grid, temperature, and energy reference:
    the sidecars describe surface evaluations and may represent any trial.
    :class:`OrbitRecord` joins a batch with those settings.
    """
    directory = Path(directory)
    geometries = _indexed(directory, r"geom-(\d+)\.con")
    results = _indexed(directory, r"result-(\d+)\.txt")
    _require(geometries, f"no oracle geometry files in {directory}")
    expected = set(range(len(geometries)))
    for name, files in (("geometry", geometries), ("result", results)):
        _require(
            files.keys() == expected,
            f"{name} nodes differ from the geometry sequence: "
            f"missing {sorted(expected - files.keys())}, "
            f"unexpected {sorted(files.keys() - expected)}",
        )

    def nodes():
        for index in range(len(geometries)):
            text = results[index].read_text(encoding="utf-8")
            rows = [line.split() for line in text.splitlines()]
            _require(
                [len(row) for row in rows]
                == [1] + [_CARTESIAN_DIMENSIONS] * (len(rows) - 1),
                f"invalid energy/force record at node {index}",
            )
            forces = np.asarray(rows[1:], dtype=float)
            yield index, read_first_frame(geometries[index]), float(rows[0][0]), forces

    return _join_nodes(nodes())


def write_orbit(path: str | Path, record: OrbitRecord) -> Path:
    """Write an orbit record as one CON file with a frame per evaluated node.

    Each frame carries the energy and forces of its node, the atom identifiers,
    masses and fixed flags, and the keys ``frame_index``, ``tau_over_beta`` and
    ``temperature_K``. The first frame also holds the ``spectral_orbit`` record.
    The writer groups atoms by element, so compare atoms by identifier.
    """
    readcon = _readcon()
    batch = record.batch
    temperature = float(record.temperature.to("kelvin").magnitude)
    header = {
        "version": ORBIT_VERSION,
        "status": "converged" if record.converged else "incomplete",
        "nodes": int(record.nodes),
        "cosines": int(record.cosines),
        "basis": record.basis,
        "coefficient_unit": record.coefficient_unit,
        "reference_energy_eV": float(record.reference.to("eV").magnitude),
        "residual": None if record.residual is None else asdict(record.residual),
        "fluctuation_nodes": record.fluctuation_nodes,
        "producer": record.producer,
    }
    positions = batch.positions.to("angstrom").magnitude
    energy = batch.energy.to("eV").magnitude
    forces = batch.forces.to("eV / angstrom").magnitude
    masses = batch.masses.to("amu").magnitude
    lattice = {}
    if batch.lattice_vectors is not None:
        vectors = batch.lattice_vectors.to("angstrom").magnitude
        lattice["lattice_vectors"] = vectors.tolist()
    frames = []
    for row, (node, phase) in enumerate(zip(record.node, record.phase, strict=True)):
        atoms = [
            readcon.Atom(
                symbol,
                *xyz,
                fixed=[not mobile] * _CARTESIAN_DIMENSIONS,
                atom_id=atom_id,
                mass=mass,
                **dict(zip(("fx", "fy", "fz"), force, strict=True)),
            )
            for symbol, xyz, mobile, atom_id, mass, force in zip(
                batch.symbols,
                positions[row].tolist(),
                batch.mobile.tolist(),
                batch.atom_ids,
                masses.tolist(),
                forces[row].tolist(),
                strict=True,
            )
        ]
        frame = readcon.ConFrame(
            batch.cell.to("angstrom").magnitude.tolist(),
            batch.angles.to("degree").magnitude.tolist(),
            atoms,
            metadata={
                "units": {"length": "angstrom", "energy": "eV", "mass": "amu"},
                "tau_over_beta": float(phase),
                "temperature_K": temperature,
                **lattice,
                **({} if frames else {"spectral_orbit": header}),
            },
        )
        frame.set_energy(float(energy[row]))
        frame.set_frame_index(int(node))
        frames.append(frame)
    return write_con_frames(path, frames)


def read_orbit(path: str | Path, *, trajectory: int | None = None) -> OrbitRecord:
    """Read the orbit file of :func:`write_orbit` or of a solver that writes one.

    A directory is a readcon-db corpus of orbits, as ``spectral-instanton``
    writes one with ``--orbit-corpus``. ``trajectory`` names the orbit to read
    from it. A corpus with one trajectory needs no name.

    Lengths, energies, forces and masses are converted from the units each frame
    declares. A record with another version, without a required key or with
    contradictory settings is refused. Keys that version 1 does not define are
    ignored.

    ```{versionchanged} 1.21.0
    Reads one trajectory of a corpus.
    ```
    """
    path = Path(path)
    if not path.is_dir():
        _require(trajectory is None, f"{path} is one orbit and has no trajectories")
        return _orbit(read_con_frames(path), str(path))
    if trajectory is None:
        ids = corpus_trajectory_ids(path)
        _require(ids, f"{path} holds no trajectory")
        _require(
            len(ids) == 1,
            f"{path} holds {len(ids)} trajectories, {ids[0]} to {ids[-1]}; name one",
        )
        trajectory = ids[0]
    frames, _ = read_corpus_trajectory(path, trajectory)
    return _orbit(frames, f"trajectory {trajectory} of {path}")


def _orbit(frames: Sequence[Any], path: str) -> OrbitRecord:
    """The orbit in ``frames``. ``path`` names their source in a refusal."""
    header = frames[0].metadata.get("spectral_orbit") if frames else None
    _require(isinstance(header, Mapping), f"no spectral_orbit record in {path}")
    version = header.get("version")
    _require(
        version == ORBIT_VERSION,
        f"{path} holds a spectral_orbit record of version {version}; "
        f"this reader knows version {ORBIT_VERSION}",
    )
    for keys, source in (
        (_HEADER_KEYS, header),
        *((_FRAME_KEYS, f.metadata) for f in frames),
    ):
        absent = [key for key in keys if source.get(key) is None]
        _require(not absent, f"{path} lacks {', '.join(absent)}")
    status = header["status"]
    _require(status in _STATES, f"{path} has the unknown status {status!r}")
    temperatures = {frame.metadata["temperature_K"] for frame in frames}
    _require(len(temperatures) == 1, "every node must have the same temperature")

    def nodes():
        for frame in frames:
            index = frame.metadata["frame_index"]
            energy = frame_energy_ev(frame)
            forces = frame_forces_ev_angstrom(frame)
            _require(
                energy is not None and forces is not None,
                f"node {index} has no energy or no forces",
            )
            yield index, frame, energy, forces

    residual = header.get("residual")
    return OrbitRecord(
        batch=_join_nodes(nodes()),
        node=np.asarray([frame.metadata["frame_index"] for frame in frames]),
        phase=np.asarray([frame.metadata["tau_over_beta"] for frame in frames]),
        temperature=Q_(temperatures.pop(), "kelvin"),
        reference=Q_(header["reference_energy_eV"], "eV"),
        nodes=header["nodes"],
        cosines=header["cosines"],
        converged=_STATES[status],
        basis=header["basis"],
        coefficient_unit=header["coefficient_unit"],
        residual=None if residual is None else OrbitResidual(**residual),
        fluctuation_nodes=header.get("fluctuation_nodes"),
        producer=header.get("producer"),
    )


@dataclass(frozen=True)
class StoredOrbit:
    """One orbit of a corpus.

    ``trajectory`` is its trajectory there and ``source`` the label that its
    writer gave it. ``report`` is the rate report that the solver stored beside
    the orbit, with the row of this orbit alone, or ``None`` where it stored
    none.

    ```{versionadded} 1.21.0
    ```
    """

    trajectory: int
    source: str
    orbit: OrbitRecord
    report: RateReport | None


def read_orbit_corpus(path: str | Path) -> tuple[StoredOrbit, ...]:
    """Read every orbit of a readcon-db corpus, in the order of its trajectories.

    ``spectral-instanton`` appends one trajectory for each temperature of a run
    that names ``--orbit-corpus``. It stores the report of that temperature in
    the metadata of the trajectory, under :data:`REPORT_KEY`. A trajectory whose
    first frame has no ``spectral_orbit`` record holds other data and is left
    out. An orbit that :func:`read_orbit` refuses is refused here as well.

    ```{versionadded} 1.21.0
    ```
    """
    stored = []
    for trajectory, source, metadata, frames in iter_corpus_trajectories(path):
        if not frames or frames[0].metadata.get("spectral_orbit") is None:
            continue
        report = metadata.get(REPORT_KEY)
        stored.append(
            StoredOrbit(
                trajectory=int(trajectory),
                source=source,
                orbit=_orbit(frames, f"trajectory {trajectory} of {path}"),
                report=None if report is None else read_rate_report(report),
            )
        )
    return tuple(stored)
