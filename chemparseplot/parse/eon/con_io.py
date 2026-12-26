# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Public readcon-backed CON/convel helpers for eOn parsers.

All ``.con`` / ``.convel`` I/O in chemparseplot goes through this module.
``readcon`` stays an optional extra (``chemparseplot[neb]``). Import errors
surface only when these helpers are called. Writers omit precision and leave
canonical off, which is RoundTrip on ``readcon>=0.25.0``. Corpus selection
opens stores read-only and decodes selected frames as they are consumed.

```{versionadded} 1.8.1
```
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from chemparseplot import please_cite
from chemparseplot._geometry import row_norms

__all__ = [
    "CON_SUFFIXES",
    "corpus_trajectory_ids",
    "find_job_corpus",
    "frame_cell_angstrom",
    "frame_energy_ev",
    "frame_force_scale",
    "frame_forces_ev_angstrom",
    "frame_masses_amu",
    "frame_positions_angstrom",
    "frame_unit_scales",
    "frame_with_energy",
    "frame_with_positions",
    "is_con_path",
    "iter_band_trajectories",
    "iter_con_frames",
    "iter_corpus_frames",
    "observation_archive_writer",
    "read_con_as_ase",
    "read_con_frames",
    "read_corpus_trajectory",
    "read_first_atoms",
    "read_first_frame",
    "read_observation_frame",
    "read_observation_rows",
    "write_atoms_as_con",
    "write_con_frames",
    "write_corpus_trajectory",
]

CON_SUFFIXES = (".con", ".convel")

# Volume over the product of the edge lengths. The rounding error of that
# quotient is about 1e-15.
_FLAT_CELL = 1e-12

_READCON_HINT = (
    "readcon is required for CON I/O. Install with: "
    "pip install 'chemparseplot[neb]' (readcon>=0.25.0)"
)


def is_con_path(path: str | Path) -> bool:
    """Return True when *path* looks like an eOn CON/convel file."""
    return Path(path).suffix.lower() in CON_SUFFIXES


def _readcon():
    try:
        import readcon
    except ImportError as exc:  # pragma: no cover - exercised when extra missing
        raise ImportError(_READCON_HINT) from exc
    please_cite("readcon")
    return readcon


def _metadata_dict(frame: Any) -> dict[str, Any]:
    metadata = deepcopy(frame.metadata)
    if hasattr(metadata, "items"):
        return {str(key): value for key, value in metadata.items()}
    return dict(metadata or {})


def _clone_frame(frame: Any, *, metadata: dict | None = None) -> Any:
    """Keep row order and per-atom sections on a copy, including signed spreads."""
    readcon = _readcon()
    atoms = list(frame.atoms)
    signed = any(atom.has_spread and min(atom.sx, atom.sy, atom.sz) < 0 for atom in atoms)
    if not signed and metadata is None and hasattr(readcon, "subframe"):
        return readcon.subframe(frame, list(range(len(atoms))))
    # A legacy signed section can exist in memory even though the CON writer
    # requires nonnegative spreads. Preserve every bit on a translated copy.
    if signed:
        fields = (
            "symbol x y z fixed atom_id mass vx vy vz fx fy fz energy "
            "charge spin mx my mz dx dy dz"
        ).split()
        atoms = [
            readcon.Atom(**{k: getattr(atom, k) for k in fields if hasattr(atom, k)})
            for atom in atoms
        ]
    clone = readcon.ConFrame(
        frame.cell,
        frame.angles,
        atoms,
        frame.prebox_header,
        frame.postbox_header,
        _metadata_dict(frame) if metadata is None else metadata,
    )
    if hasattr(readcon, "subframe"):
        rows = {atom.atom_id: i for i, atom in enumerate(clone.atoms)}
        if len(rows) == len(atoms):
            clone = readcon.subframe(clone, [rows[a.atom_id] for a in atoms])
    if signed:
        for src, dst in zip(frame.atoms, clone.atoms, strict=True):
            dst.sx, dst.sy, dst.sz = src.sx, src.sy, src.sz
    return clone


def read_con_frames(path: str | Path) -> list[Any]:
    """Read all frames from a CON/convel file as ``readcon.ConFrame`` objects."""
    readcon = _readcon()
    return list(readcon.read_con(str(path)))


def iter_con_frames(path: str | Path) -> Iterator[Any]:
    """Yield CON frames without retaining the complete trajectory."""
    yield from _readcon().iter_con(str(path))


def find_job_corpus(directory: str | Path = ".") -> Path | None:
    """Locate eOn's job corpus without creating or opening a database.

    A single band archive or another database in the job directory must
    be selected explicitly. The trajectory reader verifies the contents.
    """
    path = Path(directory) / "readcon.db"
    return path if path.is_dir() else None


def iter_corpus_frames(
    path: str | Path,
    *,
    trajectory: int | None = None,
    require_energy: bool = False,
    require_forces: bool = False,
) -> Iterator[Any]:
    """Yield selected stored frames in trajectory and frame-index order.

    The corpus is opened read-only. Frame decoding is lazy; selection retains
    only the trajectory and frame keys, including for compressed stores.
    """
    from readcon_db import ConCorpus

    corpus = ConCorpus(str(path), readonly=True)
    try:
        please_cite("readcon_db")
        readcon = _readcon()
        keys = sorted(
            corpus.select(
                traj_id=trajectory,
                require_energy=require_energy,
                require_forces=require_forces,
            )
        )
        for trajectory_id, frame_index in keys:
            # get_frame may return a geometry-only StoredFrame. Decode one
            # selected record at a time to retain units, energy, forces and IDs.
            if hasattr(corpus, "get_frame_text"):
                record = corpus.get_frame_text(trajectory_id, frame_index)
                decoded = readcon.read_con_string(record)
                if not decoded:
                    msg = (
                        "Empty CON record for trajectory "
                        f"{trajectory_id} frame {frame_index}"
                    )
                    raise ValueError(msg)
                yield decoded[0]
            else:
                yield corpus.get_frame(trajectory_id, frame_index)
    finally:
        close = getattr(corpus, "close", None)
        if callable(close):
            close()


def observation_archive_writer(
    directory: str | Path, atomic_numbers: Sequence[int], cell: Sequence[float]
) -> Any:
    """Open (or create) a readcon-db observation archive for writing.

    Returns ``readcon_db.ObservationArchive`` for one fixed composition:
    *atomic_numbers* in caller order and *cell* the three orthorhombic box
    lengths. Rows are appended with ``append(positions, forces, energy)``.

    ```{versionadded} 1.15.0
    ```
    """
    from readcon_db import ObservationArchive

    archive = ObservationArchive(
        str(directory),
        atomic_numbers=[int(z) for z in atomic_numbers],
        cell=[float(x) for x in cell],
    )
    please_cite("readcon_db")
    return archive


def read_observation_frame(directory: str | Path, index: int = 0) -> Any | None:
    """Stored frame *index* of an observation archive, or ``None`` past the end.

    *directory* is the archive directory or its ``observations.rdb``. The
    frame is in stored (type-grouped) order; its atom ids are the writer's
    atom order. The archive is opened read-only and closed again.

    ```{versionadded} 1.15.0
    ```
    """
    from readcon_db import ArchiveReader

    with ArchiveReader(str(directory)) as reader:
        please_cite("readcon_db")
        if index >= len(reader):
            return None
        return reader[index].frame


def iter_band_trajectories(
    path: str | Path, trajectory_ids: Sequence[int] | None = None
) -> Iterator[tuple[int, str, dict, list[Any]]]:
    """Read NEB trajectories from a mixed, read-only job corpus.

    Trajectory ids can be hashes. They identify records, not the order of
    optimization steps. Inspect just the first frame of unrelated records.
    A supplied id selects a specific trajectory and must identify a band.
    """
    from readcon_db import ArchiveReader

    with ArchiveReader(str(path)) as reader:
        please_cite("readcon_db")
        ids = set(reader.trajectory_ids())
        selected = sorted(ids) if trajectory_ids is None else list(trajectory_ids)
        if len(set(selected)) != len(selected):
            msg = "Each trajectory id may be selected only once"
            raise ValueError(msg)
        for tid in selected:
            if tid not in ids:
                msg = f"No trajectory {tid} in {path}"
                raise KeyError(msg)
            count = reader.n_frames(tid)
            first = reader.frame(tid, 0) if count else None
            source = reader.source(tid) or ""
            # eOn's maximum-image movie collects one bead from each band.
            meta = getattr(first, "metadata", None) if first is not None else None
            if not hasattr(meta, "get"):
                meta = {}
            bead = meta.get("neb_bead")
            movie = meta.get("movie_kind")
            if movie == "neb_maximage" or bead is None:
                if trajectory_ids is not None:
                    msg = f"Trajectory {tid} is not a stamped NEB band"
                    raise ValueError(msg)
                continue
            frames = [first, *(reader.frame(tid, i) for i in range(1, count))]
            yield tid, source, reader.trajectory_metadata(tid) or {}, frames


def corpus_trajectory_ids(path: str | Path) -> list[int]:
    """Trajectory ids of a corpus in ascending order.

    The corpus is opened read-only and no frame is decoded.

    ```{versionadded} 1.21.0
    ```
    """
    from readcon_db import ArchiveReader

    with ArchiveReader(str(path)) as reader:
        please_cite("readcon_db")
        return [int(tid) for tid in reader.trajectory_ids()]


def iter_corpus_trajectories(
    path: str | Path,
) -> Iterator[tuple[int, str, dict[str, Any], list[Any]]]:
    """Yield ``(traj_id, source, metadata, frames)`` for every trajectory in a corpus.

    The corpus is opened read-only through ``readcon-db`` and yields trajectories
    in sorted trajectory-id order without filtering for NEB bead stamps.

    ```{versionadded} 1.17.0
    ```
    """
    from readcon_db import ArchiveReader

    with ArchiveReader(str(path)) as reader:
        please_cite("readcon_db")
        for tid in sorted(reader.trajectory_ids()):
            count = reader.n_frames(tid)
            frames = [reader.frame(tid, i) for i in range(count)]
            source = reader.source(tid) or f"traj_{tid}"
            meta = dict(reader.trajectory_metadata(tid) or {})
            yield tid, source, meta, frames


def write_corpus_trajectory(
    path: str | Path,
    trajectory: int,
    frames: Sequence[Any],
    *,
    source: str = "memory",
    metadata: dict | None = None,
) -> None:
    """Append one named, nonempty sequence without replacing a trajectory."""
    from readcon_db import ConCorpus

    if not frames:
        msg = "Cannot store an empty trajectory"
        raise ValueError(msg)
    store = ConCorpus(str(path))
    try:
        please_cite("readcon_db")
        store.append_trajectory_frames(trajectory, list(frames), source=source)
        if metadata is not None:
            store.set_trajectory_metadata(trajectory, metadata)
    finally:
        close = getattr(store, "close", None)
        if callable(close):
            close()


def frame_unit_scales(frame: Any) -> tuple[float, float]:
    """Factors converting a native length to angstrom and energy to eV."""
    units = _units(frame)
    return (
        _unit_factor(units.get("length", "angstrom"), "angstrom"),
        _unit_factor(units.get("energy", "eV"), "eV"),
    )


def frame_force_scale(frame: Any) -> float:
    """Factor converting a stored force to eV/Å.

    A frame that declares no force unit stores forces in its energy unit
    divided by its length unit.
    """
    unit = _units(frame).get("force")
    if unit is not None:
        return _unit_factor(unit, "eV/angstrom")
    length_scale, energy_scale = frame_unit_scales(frame)
    if not length_scale:
        msg = "length unit scale must be nonzero"
        raise ValueError(msg)
    return energy_scale / length_scale


def frame_forces_ev_angstrom(frame: Any) -> np.ndarray | None:
    """Return the stored forces in eV/Å, or None without a forces section."""
    forces = frame.forces_array()
    if forces is None:
        return None
    return np.asarray(forces, dtype=float) * frame_force_scale(frame)


def frame_masses_amu(frame: Any) -> np.ndarray:
    """Return atomic masses in amu using the declared mass unit."""
    source = _units(frame).get("mass", "amu")
    masses = np.array([atom.mass for atom in frame.atoms], dtype=float)
    return masses * _unit_factor(source, "amu")


def read_corpus_trajectory(
    path: str | Path, trajectory: int | None = None
) -> tuple[list[Any], dict[str, Any] | None]:
    """Frames of one trajectory of a corpus and its trajectory metadata.

    *trajectory* defaults to the lowest trajectory id, which is the band in
    gpridge's ``band.con.corpus``. The metadata is the dict
    ``set_trajectory_metadata`` stored, or ``None`` when none was stored or the
    installed readcon-db predates trajectory metadata.

    ```{versionadded} 1.15.0
    ```
    """
    from readcon_db import ArchiveReader

    with ArchiveReader(str(path)) as reader:
        please_cite("readcon_db")
        ids = list(reader.trajectory_ids())
        if not ids:
            return [], None
        traj = min(ids) if trajectory is None else int(trajectory)
        if traj not in ids:
            msg = f"No trajectory {traj} in {path}"
            raise KeyError(msg)
        frames = [reader.frame(traj, i) for i in range(reader.n_frames(traj))]
        getter = getattr(reader, "trajectory_metadata", None)
        meta = getter(traj) if callable(getter) else None
    return frames, meta


def read_observation_rows(directory: str | Path) -> dict[str, Any]:
    """Every observation of an archive as arrays in the writer's atom order.

    Returns ``positions`` (Å) and ``forces`` (eV/Å) of shape ``(n, natoms, 3)``,
    ``energies`` (eV), ``atomic_numbers`` and ``cell``: the lattice vectors (Å)
    of the first row, or ``None`` for a free molecule. A row without an energy
    or without forces holds NaN there. *directory* is the archive directory or
    its ``observations.rdb``.

    ```{versionadded} 1.15.0
    ```
    """
    import readcon
    from readcon_db import ArchiveReader

    positions, forces, energies = [], [], []
    z = cell = None
    with ArchiveReader(str(directory)) as reader:
        please_cite("readcon_db")
        for obs in reader:
            order = obs.caller_order
            frame = obs.frame
            positions.append(frame_positions_angstrom(frame)[order])
            frc = frame_forces_ev_angstrom(frame)
            forces.append(
                np.full_like(positions[-1], np.nan) if frc is None else frc[order]
            )
            energy = np.nan if obs.energy is None else float(obs.energy)
            energies.append(energy * frame_unit_scales(frame)[1])
            if z is None:
                atoms = list(frame.atoms)
                z = np.array(
                    [readcon.symbol_to_atomic_number(atoms[i].symbol) for i in order],
                    dtype=int,
                )
                cell = frame_cell_angstrom(frame)
    if not positions:
        msg = f"observation archive {directory} is empty"
        raise ValueError(msg)
    return {
        "positions": np.stack(positions),
        "forces": np.stack(forces),
        "energies": np.array(energies),
        "atomic_numbers": z,
        "cell": cell,
    }


def _units(frame: Any):
    metadata = getattr(frame, "metadata", None)
    if metadata is None:
        metadata = {}
    elif not hasattr(metadata, "get"):
        msg = f"frame metadata must be a mapping, got {metadata!r}"
        raise ValueError(msg)
    units = metadata.get("units", {})
    if units is None:
        return {}
    if not hasattr(units, "get"):
        msg = f"frame units must be a mapping, got {units!r}"
        raise ValueError(msg)
    return units


def _energy_unit(frame: Any) -> str:
    return _units(frame).get("energy", "eV")


def _unit_factor(source: str, target: str) -> float:
    if source == target:
        return 1.0
    from readcon_db import unit_conversion_factor

    return unit_conversion_factor(source, target)


def frame_energy_ev(frame: Any) -> float | None:
    """Return the stored total energy in eV without evaluating a potential."""
    value = frame.metadata.get("energy")
    if value is None:
        value = getattr(frame, "energy", None)
    if value is None:
        return None
    return float(value) * _unit_factor(_energy_unit(frame), "eV")


def read_con_as_ase(path: str | Path) -> list:
    """Read all frames from a CON/convel file as ASE ``Atoms`` objects."""
    readcon = _readcon()
    return list(readcon.read_con_as_ase(str(path)))


def read_first_frame(path: str | Path) -> Any:
    """Read the first CON frame and stop. Later frames are not parsed."""
    readcon = _readcon()
    return readcon.read_first_frame(str(path))


def read_first_atoms(path: str | Path):
    """Read the first frame of a CON file as an ASE ``Atoms`` object."""
    return read_first_frame(path).to_ase()


def frame_positions_angstrom(frame: Any) -> np.ndarray:
    """Return Cartesian positions in Angstrom using the declared length unit."""
    source = _units(frame).get("length", "angstrom")
    return np.asarray(frame.xyz, dtype=float) * _unit_factor(source, "angstrom")


def frame_cell_angstrom(frame: Any) -> np.ndarray | None:
    """Return the lattice vectors as rows in Angstrom, or None without a lattice.

    A stored ``lattice_vectors`` matrix keeps the orientation that belongs to the
    positions. It takes precedence over the lengths and angles, which put the
    first vector along x. A frame has no lattice when ``pbc`` is false on every
    axis, or when it has neither key and three zero lengths.
    """
    metadata = frame.metadata
    periodic = metadata.get("pbc")
    if periodic is None and metadata.get("lattice_vectors") is None:
        periodic = frame.cell
    if periodic is not None and not any(periodic):
        return None
    cell = np.asarray(frame.cell_matrix, dtype=float) * frame_unit_scales(frame)[0]
    if not abs(np.linalg.det(cell)) > _FLAT_CELL * np.prod(row_norms(cell)):
        msg = f"cell {frame.cell} with angles {frame.angles} encloses no volume"
        raise ValueError(msg)
    return cell


def frame_with_energy(frame: Any, energy: float) -> Any:
    """Return a ``ConFrame`` copy with the supplied total energy in eV.

    The stored number uses the frame's declared energy unit. Geometry, atom
    sections, and their unit declarations are retained. ``ConFrame.set_energy``
    validates that the stored value is finite.
    """
    clone = _clone_frame(frame)
    value = float(energy) * _unit_factor("eV", _energy_unit(frame))
    setter = getattr(clone, "set_energy", None)
    if not callable(setter):
        raise ImportError(_READCON_HINT)
    setter(value)
    return clone


def frame_with_positions(frame: Any, positions: Any) -> Any:
    """Return a ``ConFrame`` copy with Cartesian positions replaced.

    Each ``Atom`` row is copied and only ``x`` / ``y`` / ``z`` are written.
    ``fixed``, ``atom_id``, ``mass``, velocities, forces, displacements, and
    spreads stay. That is correct for an unmoved slice or a pure translation.
    It is the wrong helper for ``displacement.con``: a rotation or a reorder
    must drop those sections and let eOn recompute them.
    """
    coords = np.asarray(positions, dtype=np.float64)
    n_atoms = len(frame.atoms)
    if coords.shape != (n_atoms, 3):
        msg = f"positions must have shape ({n_atoms}, 3), got {tuple(coords.shape)}"
        raise ValueError(msg)
    clone = _clone_frame(frame)
    for atom, xyz in zip(clone.atoms, coords, strict=True):
        atom.x = xyz[0].item()
        atom.y = xyz[1].item()
        atom.z = xyz[2].item()
    return clone


def _normalize_box_headers(frame: Any) -> Any:
    """Fill empty ASE box headers so a multi-frame file re-parses.

    ``ConFrame.from_ase`` often yields empty header lines. A single frame
    still reads, but a later frame then stops at the velocity section.
    Frames that already have a non-empty header are returned unchanged, so
    a restart rewrite stays byte-identical.
    """
    pre = list(getattr(frame, "prebox_header", None) or [])
    post = list(getattr(frame, "postbox_header", None) or [])
    pre_ok = bool(pre) and any(str(line).strip() for line in pre)
    post_ok = bool(post) and any(str(line).strip() for line in post)
    if pre_ok and post_ok:
        return frame
    if not pre_ok:
        pre = ["Generated by chemparseplot", "preBox_header_2"]
    if not post_ok:
        post = ["postBox_header_1", "postBox_header_2"]
    readcon = _readcon()
    clone = readcon.ConFrame(
        frame.cell,
        frame.angles,
        list(frame.atoms),
        pre,
        post,
        _metadata_dict(frame),
    )
    energy = getattr(frame, "energy", None)
    setter = getattr(clone, "set_energy", None)
    if energy is not None and callable(setter):
        setter(float(energy))
    index = getattr(frame, "frame_index", None)
    set_index = getattr(clone, "set_frame_index", None)
    if index is not None and callable(set_index):
        set_index(int(index))
    return clone


def _with_integer_indices(frame: Any) -> Any:
    """Generic scalar setters store floats even for integral CON indices."""
    meta = frame.metadata
    updates = {}
    for key in ("neb_bead", "neb_band", "frame_index"):
        value = meta.get(key)
        if isinstance(value, float) and value.is_integer() and value >= 0:
            updates[key] = int(value)
    if updates:
        return _clone_frame(frame, metadata={**_metadata_dict(frame), **updates})
    return frame


def write_con_frames(path: str | Path, frames: Sequence[Any]) -> Path:
    """Write ``ConFrame`` objects to *path* via ``readcon.write_con``.

    Precision is omitted and canonical stays off. There is no corpus write.
    """
    readcon = _readcon()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    readcon.write_con(str(out), [_with_integer_indices(frame) for frame in frames])
    return out


def write_atoms_as_con(
    path: str | Path,
    atoms_list: Sequence[Any],
    *,
    energies: Sequence[float | None] | None = None,
) -> Path:
    """Convert ASE ``Atoms`` that were never a ``ConFrame`` and write CON.

    Optional *energies* (eV) hold one entry per structure, None for a frame
    without an energy, and are attached with :func:`frame_with_energy`. A
    list of another length raises ``ValueError``.
    ``from_ase`` drops displacements and spreads.
    ASE tags become atom ids only when they are distinct and non-negative;
    otherwise ids are sequential. Two atoms of one symbol whose masses
    disagree past the reader tolerance fail at ``build``. Precision is
    omitted and canonical stays off. Empty box headers are filled so a
    multi-frame file re-parses.
    """
    readcon = _readcon()
    if energies is not None and len(energies) != len(atoms_list):
        msg = f"{len(energies)} energies for {len(atoms_list)} structures"
        raise ValueError(msg)
    frames = []
    for idx, atoms in enumerate(atoms_list):
        frame = readcon.ConFrame.from_ase(atoms)
        if energies is not None and energies[idx] is not None:
            frame = frame_with_energy(frame, float(energies[idx]))
        set_index = getattr(frame, "set_frame_index", None)
        if callable(set_index):
            set_index(idx)
        frames.append(_normalize_box_headers(frame))
    return write_con_frames(path, frames)
