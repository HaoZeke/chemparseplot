# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""NEB bands from gpridge's readcon output and from HDF5 band files.

```{versionadded} 1.15.0
```

gpridge (``gprn``) writes its band as readcon files: ``--write-con band.con``
(one frame per image with energy and forces, the run summary on the first
frame under ``neb_summary``), the same frames in the corpus
``band.con.corpus``, and every oracle evaluation in the observation archive
(``obs-archive``, the active training set in ``obs-archive/training``).
:func:`read_band` and :func:`read_observations` read those first.

The HDF5 readers here are for files that hold the band in HDF5: ChemGP's
files, gpridge's optional ``--full-h5`` output (schema ``neb-band/1``, the
ChemGP layout plus 2-D ``/training``, ``/summary`` and ``/trace``), and
``band.h5`` files of older gpridge runs. The default gpridge ``band.h5``
(schema ``gprn-gp-trace/1``) holds only the GP trace, not the band.

Two programs wrote a NEB band to HDF5 with different groups.

ChemGP (``neb_result.h5``, ``neb_history.h5``)
    ``/path/{images, gradients}`` of shape ``(n_images, 3N)``,
    ``/path/{energies, f_para, rxn_coord}`` of shape ``(n_images,)``,
    ``/metadata/{atomic_numbers, cell, converged, oracle_calls,
    max_energy_image}``, ``/convergence/<series>``, and in a history file
    ``/steps/<NNN>/`` groups shaped like ``/path``.

gpridge (``gprn`` ``band.h5``)
    ``/converged/<i>/{positions, gradient}`` of shape ``(3N,)`` and
    ``/converged/<i>/energy`` of shape ``(1,)``, ``/summary/<name>`` scalars
    of shape ``(1,)``, and ``/training/{n_rows, dof, positions, gradients,
    energies}``: the training set of the run, row-major. Older gpridge runs
    only; the file stores no atomic numbers and no cell.

:func:`read_band` reads either layout into a :class:`NebBand` and
:func:`read_observations` reads the gpridge training set into
:class:`Observations`. Both convert to ``readcon.ConFrame`` objects
(:func:`band_frames`, :func:`observation_frames`) and the observations go into
a readcon-db observation archive with :func:`write_observation_archive`, the
same store gpridge writes during a run. :func:`convert_layout` writes one
layout from the other.

When a gpridge file is read without ``atomic_numbers``,
:func:`discover_structure` looks beside it for the observation archive
(``obs-archive``) and then for a CON file with the same stem (``band.con``).
Units are those of the file: angstrom and eV.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from chemparseplot import please_cite
from chemparseplot._geometry import path_distance, row_norms
from chemparseplot._numerics import angle_rad

log = logging.getLogger(__name__)

__all__ = [
    "CHEMGP",
    "GPRIDGE",
    "READCON",
    "NebBand",
    "Observations",
    "band_frames",
    "convert_layout",
    "detect_layout",
    "discover_structure",
    "observation_frames",
    "path_coordinates",
    "read_band",
    "read_observations",
    "write_band_con",
    "write_band_h5",
    "write_observation_archive",
]

CHEMGP = "chemgp"
GPRIDGE = "gpridge"
READCON = "readcon"
# Root ``schema`` attributes gpridge writes.
NEB_BAND_SCHEMA = "neb-band/1"
GP_TRACE_SCHEMA = "gprn-gp-trace/1"
Layout = Literal["chemgp", "gpridge"]

# Padding (angstrom) around the atoms of a frame that has no cell.
_FREE_PADDING = 10.0
_ORTHO_TOL = 1e-8
# /training rows stored as a (n_rows, dof) matrix (neb-band/1).
_MATRIX_NDIM = 2
_BAND_NDIM = 3
_CARTESIAN = 3


@dataclass(frozen=True)
class NebBand:
    """One band: positions, energies and gradients of every image.

    ``positions`` and ``gradients`` have shape ``(n_images, natoms, 3)``.
    ``cell`` is a ``(3, 3)`` matrix of lattice vectors (rows), or ``None``
    for a free molecule. ``atomic_numbers`` is ``None`` when neither the file
    nor the caller gave them. ``summary`` holds the scalar results the file
    records (barrier, oracle calls, convergence).
    """

    layout: str
    positions: np.ndarray
    energies: np.ndarray
    gradients: np.ndarray | None
    atomic_numbers: np.ndarray | None = None
    cell: np.ndarray | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    # Per atom, False where the CON marks the atom fixed; None when unknown.
    moving: np.ndarray | None = None

    @property
    def n_images(self) -> int:
        return int(self.positions.shape[0])

    @property
    def natoms(self) -> int:
        return int(self.positions.shape[1])

    @property
    def forces(self) -> np.ndarray | None:
        """``-gradients``, or ``None`` when the file has no gradients."""
        return None if self.gradients is None else -self.gradients


@dataclass(frozen=True)
class Observations:
    """Oracle evaluations: one row per evaluated configuration.

    ``positions`` and ``gradients`` have shape ``(n_rows, natoms, 3)`` and
    ``energies`` shape ``(n_rows,)``. A row whose energy or gradient the writer
    did not record holds NaN there.
    """

    positions: np.ndarray
    energies: np.ndarray
    gradients: np.ndarray
    atomic_numbers: np.ndarray | None = None
    cell: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.energies.shape[0])

    @property
    def forces(self) -> np.ndarray:
        return -self.gradients


# --- Layout detection -------------------------------------------------------


def _h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        msg = "h5py is required for NEB HDF5 files: pip install 'chemparseplot[neb]'"
        raise ImportError(msg) from exc
    return h5py


def _schema(f) -> str:
    value = f.attrs.get("schema")
    if isinstance(value, bytes):
        value = value.decode()
    return str(value) if value is not None else ""


def _layout_of(f) -> str:
    schema = _schema(f)
    if schema == GP_TRACE_SCHEMA:
        msg = (
            f"this HDF5 file holds only the gpridge GP trace (schema {schema}); "
            "the band is in the --write-con file (band.con) and its corpus, "
            "or in band.h5 when the run used --full-h5"
        )
        raise ValueError(msg)
    if "path" in f and "images" in f["path"]:
        return CHEMGP
    if "steps" in f:
        return CHEMGP
    if "converged" in f or "training" in f:
        return GPRIDGE
    groups = ", ".join(sorted(f.keys())) or "none"
    msg = (
        "not a NEB band file: expected /path (ChemGP) or /converged (gpridge), "
        f"found top-level groups: {groups}"
    )
    raise ValueError(msg)


def _is_readcon_path(path: str | Path) -> bool:
    p = Path(path)
    if p.suffix.lower() in (".con", ".convel"):
        return True
    return p.is_dir() and (
        (p / "data.mdb").is_file() or (p / "observations.rdb" / "data.mdb").is_file()
    )


def detect_layout(path: str | Path) -> str:
    """Return :data:`READCON`, :data:`CHEMGP` or :data:`GPRIDGE`.

    A CON file or a readcon-db corpus directory is :data:`READCON`. An HDF5
    file is :data:`CHEMGP` (also gpridge ``--full-h5``, schema
    ``neb-band/1``) or :data:`GPRIDGE` (older gpridge ``band.h5``) from the
    groups present.

    :raises ValueError: when the HDF5 file has neither layout's groups, or
        holds only the gpridge GP trace.
    """
    if _is_readcon_path(path):
        return READCON
    with _h5py().File(path, "r") as f:
        return _layout_of(f)


# --- Structure discovery ----------------------------------------------------


def _lengths_angles(cell: np.ndarray) -> tuple[list[float], list[float]]:
    cell = np.asarray(cell, dtype=float).reshape(3, 3)
    lengths = row_norms(cell)
    if not np.all(np.isfinite(lengths) & (lengths > 0)):
        msg = "cell edges must be finite and nonzero"
        raise ValueError(msg)

    def angle(u, v):
        return math.degrees(angle_rad(u, v))

    angles = [angle(cell[1], cell[2]), angle(cell[0], cell[2]), angle(cell[0], cell[1])]
    return [float(x) for x in lengths], angles


def _structure_from_frame(frame) -> tuple[np.ndarray, np.ndarray | None]:
    """Atomic numbers in the writer's order (atom ids) and the cell of a frame."""
    import readcon

    from chemparseplot.parse.eon.con_io import frame_cell_angstrom

    atoms = list(frame.atoms)
    z = np.array([readcon.symbol_to_atomic_number(a.symbol) for a in atoms], dtype=int)
    ids = np.array([int(a.atom_id) for a in atoms])
    if sorted(ids.tolist()) == list(range(len(atoms))):
        ordered = np.empty_like(z)
        ordered[ids] = z
        z = ordered
    return z, frame_cell_angstrom(frame)


def discover_structure(
    h5_file: str | Path,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Atomic numbers and cell for a band file from the files beside it.

    Looks for the observation archive gpridge writes next to the band
    (``obs-archive``, or any directory holding ``observations.rdb``), then a
    CON file with the band's stem (``band.con``). Atomic numbers follow the
    stored atom ids, which are the writer's atom order. Returns ``None`` when
    nothing is found or readcon / readcon-db is not installed.
    """
    h5_path = Path(h5_file)
    parent = h5_path.parent
    archives = [parent / "obs-archive"]
    archives += sorted(p.parent for p in parent.glob("*/observations.rdb"))
    for archive in dict.fromkeys(archives):
        if not (archive / "observations.rdb" / "data.mdb").is_file():
            continue
        try:
            from chemparseplot.parse.eon.con_io import read_observation_frame

            frame = read_observation_frame(archive)
            if frame is None:
                continue
            log.info("Atomic numbers for %s from %s", h5_path.name, archive)
            return _structure_from_frame(frame)
        except Exception as exc:  # discovery is best effort
            log.debug("Observation archive %s not usable: %s", archive, exc)
    for suffix in (".con", ".convel"):
        con = h5_path.with_suffix(suffix)
        if not con.is_file():
            continue
        try:
            import readcon

            frame = readcon.read_first_frame(str(con))
            log.info("Atomic numbers for %s from %s", h5_path.name, con)
            return _structure_from_frame(frame)
        except Exception as exc:  # discovery is best effort
            log.debug("CON file %s not usable: %s", con, exc)
    return None


def _resolve_structure(h5_file, natoms, *, atomic_numbers, cell, file_z, file_cell):
    z = atomic_numbers if atomic_numbers is not None else file_z
    c = cell if cell is not None else file_cell
    if z is None or c is None:
        found = discover_structure(h5_file)
        if found is not None:
            if z is None:
                z = found[0]
            if c is None and file_z is None:
                # A cell found beside a file that has no metadata belongs to it.
                c = found[1]
    return _checked_structure(h5_file, natoms, z, c)


def _checked_structure(source, natoms, z, cell):
    """One atomic number for each atom, and the lattice vectors as rows."""
    if z is not None:
        z = np.asarray(z, dtype=int).reshape(-1)
        if z.size != natoms:
            msg = f"{z.size} atomic numbers for {natoms} atoms in {source}"
            raise ValueError(msg)
    if cell is not None:
        cell = np.asarray(cell, dtype=float)
        cell = np.diag(cell) if cell.shape == (3,) else cell.reshape(3, 3)
    return z, cell


# --- Readers ----------------------------------------------------------------


def _scalar(ds) -> Any:
    value = np.asarray(ds[()])
    return value.reshape(-1)[0].item() if value.size == 1 else value


def _stored(group, field) -> np.ndarray:
    if field not in group:
        msg = f"{group.name} is missing {field}"
        raise ValueError(msg)
    return np.asarray(group[field], dtype=float)


def _values(group, field, size) -> np.ndarray:
    values = _stored(group, field).reshape(-1)
    if values.size != size or not np.isfinite(values).all():
        msg = f"{group.name}/{field} needs {size} finite values"
        raise ValueError(msg)
    return values


def _dimension(group, field, least=1) -> int:
    value = _values(group, field, 1).item()
    if not value.is_integer() or value < least:
        msg = f"{group.name}/{field} must be an integer of at least {least}"
        raise ValueError(msg)
    return int(value)


def _read_chemgp_band(f) -> tuple[dict, np.ndarray | None, np.ndarray | None]:
    if "path" in f and "images" in f["path"]:
        grp = f["path"]
    else:
        steps = f["steps"]
        try:
            names = sorted(steps.keys(), key=int)
        except (TypeError, ValueError) as exc:
            msg = "ChemGP step names must be integers"
            raise ValueError(msg) from exc
        if not names:
            msg = "ChemGP file has no steps"
            raise ValueError(msg)
        grp = steps[names[-1]]
    images = np.asarray(grp["images"], dtype=float)
    if images.ndim != 2:  # noqa: PLR2004
        msg = "ChemGP images must have shape (n_images, dof)"
        raise ValueError(msg)
    n, ndof = images.shape
    if ndof % 3 != 0 or not np.isfinite(images).all():
        msg = "ChemGP images must be finite Cartesian coordinates"
        raise ValueError(msg)
    natoms = ndof // 3
    gradients = None
    if "gradients" in grp:
        raw = np.asarray(grp["gradients"], dtype=float).reshape(-1)
        if raw.size != n * ndof or not np.isfinite(raw).all():
            msg = "ChemGP gradients must match the image coordinates"
            raise ValueError(msg)
        gradients = raw.reshape(n, natoms, 3)
    energies = np.asarray(grp["energies"], dtype=float).reshape(-1)
    if energies.size != n or not np.isfinite(energies).all():
        msg = "ChemGP energies must be one finite value per image"
        raise ValueError(msg)
    arrays = {
        "positions": images.reshape(n, natoms, 3),
        "energies": energies,
        "gradients": gradients,
    }
    summary: dict[str, Any] = {}
    z = cell = None
    if "metadata" in f:
        meta = f["metadata"]
        for key in meta:
            if key == "atomic_numbers":
                z = np.asarray(meta[key], dtype=int)
            elif key == "cell":
                cell = np.asarray(meta[key], dtype=float)
            else:
                summary[key] = _scalar(meta[key])
    if "convergence" in f:
        for key in f["convergence"]:
            summary[f"convergence/{key}"] = np.asarray(f["convergence"][key])
    if "summary" in f:
        for key in f["summary"]:
            summary[key] = _scalar(f["summary"][key])
    arrays["summary"] = summary
    return arrays, z, cell


def _numeric_keys(group) -> list[str]:
    """Sort decimal keys by value without dropping leading zeros."""
    keys = sorted((key for key in group if key.isdecimal()), key=int)
    if len(set(map(int, keys))) != len(keys):
        msg = f"{group.name} contains duplicate numeric indices"
        raise ValueError(msg)
    return keys


def _read_gpridge_band(f) -> dict:
    if "converged" not in f:
        msg = "gpridge band file has no /converged group (the run wrote no band)"
        raise ValueError(msg)
    keys = _numeric_keys(f["converged"])
    if not keys:
        msg = "gpridge band group has no numeric image ids"
        raise ValueError(msg)
    pos, grad, energy = [], [], []
    for key in keys:
        img = f["converged"][key]
        for key_name in ("positions", "energy"):
            if key_name not in img:
                msg = f"{img.name} is missing {key_name}"
                raise ValueError(msg)
        xyz = np.asarray(img["positions"], dtype=float)
        if (
            not xyz.size
            or xyz.size % _CARTESIAN
            or (
                xyz.ndim != 1
                and not (xyz.ndim == _MATRIX_NDIM and xyz.shape[1] == _CARTESIAN)
            )
            or (pos and xyz.size != pos[0].size)
            or not np.isfinite(xyz).all()
        ):
            msg = f"{img.name} has invalid Cartesian positions"
            raise ValueError(msg)
        value = np.asarray(img["energy"], dtype=float)
        if value.size != 1 or not np.isfinite(value).all():
            msg = f"{img.name} needs a single finite energy"
            raise ValueError(msg)
        pos.append(xyz.reshape(-1, 3))
        energy.append(value.item())
        if "gradient" in img:
            gradient = np.asarray(img["gradient"], dtype=float)
            if gradient.shape != xyz.shape or not np.isfinite(gradient).all():
                msg = f"{img.name} needs a finite gradient matching positions"
                raise ValueError(msg)
            grad.append(gradient.reshape(-1, 3))
    if grad and len(grad) != len(pos):
        msg = "gpridge band is missing a gradient on some images"
        raise ValueError(msg)
    summary = {}
    if "summary" in f:
        summary = {key: _scalar(f["summary"][key]) for key in f["summary"]}
    return {
        "positions": np.stack(pos),
        "energies": np.array(energy),
        "gradients": np.stack(grad) if grad else None,
        "summary": summary,
    }


def read_band(
    h5_file: str | Path,
    *,
    atomic_numbers=None,
    cell=None,
) -> NebBand:
    """Read the final band from gpridge's readcon output or an HDF5 file.

    *h5_file* may be a CON file (``band.con``), a readcon-db corpus
    (``band.con.corpus``), or an HDF5 file in the ChemGP, ``neb-band/1`` or
    older gpridge layout. A ChemGP history file without ``/path`` gives its
    last step. ``atomic_numbers`` and ``cell`` (``(3, 3)``, or three
    orthorhombic lengths) take precedence over the file's metadata and over
    :func:`discover_structure`.
    """
    if _is_readcon_path(h5_file):
        return _read_readcon_band(h5_file, atomic_numbers=atomic_numbers, cell=cell)
    with _h5py().File(h5_file, "r") as f:
        layout = _layout_of(f)
        if layout == CHEMGP:
            arrays, file_z, file_cell = _read_chemgp_band(f)
        else:
            arrays = _read_gpridge_band(f)
            file_z = (
                f["metadata/atomic_numbers"][()]
                if "metadata/atomic_numbers" in f
                else None
            )
            file_cell = f["metadata/cell"][()] if "metadata/cell" in f else None
        if "metadata/moving" in f:
            moving = np.asarray(f["metadata/moving"], dtype=bool).reshape(-1)
            if moving.size != arrays["positions"].shape[1]:
                msg = "metadata/moving must contain one flag per atom"
                raise ValueError(msg)
            arrays["moving"] = moving
    z, c = _resolve_structure(
        h5_file,
        arrays["positions"].shape[1],
        atomic_numbers=atomic_numbers,
        cell=cell,
        file_z=file_z,
        file_cell=file_cell,
    )
    band = NebBand(layout=layout, atomic_numbers=z, cell=c, **arrays)
    please_cite()
    return band


def _has_training(h5_file) -> bool:
    with _h5py().File(h5_file, "r") as f:
        return "training" in f


def _read_training(group) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Positions, energies and gradients of a ``/training`` group by row.

    A matrix of positions has one row per evaluation, flat arrays have
    ``dof`` values per row. ``n_rows`` tells how many rows are in use.
    """
    positions, energies = _stored(group, "positions"), _stored(group, "energies")
    matrix = positions.ndim == _MATRIX_NDIM
    dof = positions.shape[1] if matrix else _dimension(group, "dof")
    gradients = (
        _stored(group, "gradients")
        if "gradients" in group
        else np.full(positions.shape, np.nan)
    )
    if not dof or dof % _CARTESIAN or positions.size % dof or gradients.size % dof:
        msg = f"{group.name} needs whole rows of Cartesian coordinates"
        raise ValueError(msg)
    shape = (-1, dof // _CARTESIAN, _CARTESIAN)
    table = (positions.reshape(shape), energies.reshape(-1), gradients.reshape(shape))
    held = [len(values) for values in table]
    rows = _dimension(group, "n_rows", least=0) if "n_rows" in group else max(held)
    if rows > min(held):
        msg = f"{group.name} holds only {min(held)} of its {rows} evaluations"
        raise ValueError(msg)
    positions, energies, gradients = (values[:rows] for values in table)
    if not np.isfinite(positions).all():
        msg = f"{group.name}/positions needs finite values"
        raise ValueError(msg)
    return positions, energies, gradients


def read_observations(
    h5_file: str | Path,
    *,
    atomic_numbers=None,
    cell=None,
) -> Observations:
    """Read oracle evaluations: an observation archive or an HDF5 ``/training``.

    *h5_file* may be a readcon-db observation archive (gpridge's
    ``obs-archive`` holds every evaluation, ``obs-archive/training`` the final
    training set), or an HDF5 file with ``/training`` (gpridge ``--full-h5``
    as 2-D rows, older gpridge ``band.h5`` as flat rows).

    :raises ValueError: for an HDF5 file without ``/training``, and for arrays
        that do not hold every row or every atom.
    """
    if _is_readcon_path(h5_file):
        return _read_archive_observations(
            h5_file, atomic_numbers=atomic_numbers, cell=cell
        )
    with _h5py().File(h5_file, "r") as f:
        if "training" not in f:
            msg = f"{h5_file} has no /training group of oracle evaluations"
            raise ValueError(msg)
        positions, energies, gradients = _read_training(f["training"])
        file_z = file_cell = None
        if "metadata" in f:
            meta = f["metadata"]
            file_z = (
                np.asarray(meta["atomic_numbers"]) if "atomic_numbers" in meta else None
            )
            file_cell = np.asarray(meta["cell"]) if "cell" in meta else None
    z, c = _resolve_structure(
        h5_file,
        positions.shape[1],
        atomic_numbers=atomic_numbers,
        cell=cell,
        file_z=file_z,
        file_cell=file_cell,
    )
    return Observations(
        positions=positions,
        energies=energies,
        gradients=gradients,
        atomic_numbers=z,
        cell=c,
    )


# --- gpridge readcon output ----------------------------------------------------


def _file_order(frame) -> np.ndarray:
    """Stored row of each atom in the writer's order (atom ids), or identity."""
    ids = np.array([int(a.atom_id) for a in frame.atoms])
    n = ids.size
    if sorted(ids.tolist()) != list(range(n)):
        return np.arange(n)
    order = np.empty(n, dtype=int)
    order[ids] = np.arange(n)
    return order


def _read_readcon_band(path, *, atomic_numbers=None, cell=None) -> NebBand:
    from chemparseplot.parse.eon.con_io import (
        frame_cell_angstrom,
        frame_energy_ev,
        frame_forces_ev_angstrom,
        frame_positions_angstrom,
        read_con_frames,
        read_corpus_trajectory,
    )

    readcon = _readcon()
    p = Path(path)
    if p.is_dir():
        frames, traj_meta = read_corpus_trajectory(p)
    else:
        frames, traj_meta = read_con_frames(p), None
    if not frames:
        msg = f"{path} holds no frames"
        raise ValueError(msg)
    order = _file_order(frames[0])
    # gprn wrote gradients into the forces section until it started writing
    # the run summary (neb_summary) on the first frame; flip those back.
    header = list(getattr(frames[0], "prebox_header", None) or [""])
    legacy_gprn = str(header[0]).startswith("Generated by gprn") and (
        "neb_summary" not in frames[0].metadata
    )
    if legacy_gprn:
        log.info("%s: older gprn band.con, forces section read as gradients", path)
    sign = 1.0 if legacy_gprn else -1.0
    positions, gradients, energies = [], [], []
    have_forces = True
    for frame in frames:
        rows = _file_order(frame)
        positions.append(frame_positions_angstrom(frame)[rows])
        forces = frame_forces_ev_angstrom(frame)
        if forces is None:
            have_forces = False
        else:
            gradients.append(sign * forces[rows])
        energy = frame_energy_ev(frame)
        energies.append(np.nan if energy is None else energy)
    atoms = [frames[0].atoms[i] for i in order]
    z = np.array([readcon.symbol_to_atomic_number(a.symbol) for a in atoms], dtype=int)
    moving = np.array([not a.is_fixed for a in atoms], dtype=bool)
    summary = dict(traj_meta or {})
    summary.update(frames[0].metadata.get("neb_summary") or {})
    z, c = _checked_structure(
        path,
        len(atoms),
        z if atomic_numbers is None else atomic_numbers,
        frame_cell_angstrom(frames[0]) if cell is None else cell,
    )
    return NebBand(
        layout=READCON,
        positions=np.stack(positions),
        energies=np.array(energies),
        gradients=np.stack(gradients) if have_forces else None,
        atomic_numbers=z,
        cell=c,
        summary=summary,
        moving=moving,
    )


def _read_archive_observations(path, *, atomic_numbers=None, cell=None) -> Observations:
    from chemparseplot.parse.eon.con_io import read_observation_rows

    rows = read_observation_rows(path)
    z, c = _checked_structure(
        path,
        rows["positions"].shape[1],
        rows["atomic_numbers"] if atomic_numbers is None else atomic_numbers,
        rows["cell"] if cell is None else cell,
    )
    return Observations(
        positions=rows["positions"],
        energies=rows["energies"],
        gradients=-rows["forces"],
        atomic_numbers=z,
        cell=c,
    )


def write_band_con(band: NebBand, path: str | Path) -> Path:
    """Write a band as gpridge's ``--write-con`` file.

    One frame per image with energy, forces, ``neb_band`` / ``neb_bead`` and
    ``role`` (reactant, intermediate, climbing, product; the climbing image is
    ``summary["max_energy_image"]`` when the summary has it), and the band
    summary on the first frame under ``neb_summary``. Converts an older
    gpridge ``band.h5`` (whose band holds only the moving atoms) into the
    readcon output a current run writes.
    """
    from chemparseplot.parse.eon.con_io import write_con_frames

    frames = band_frames(band, include_summary=True)
    return write_con_frames(path, frames)


# --- readcon frames -----------------------------------------------------------


def _frame(readcon, positions, forces, *, energy, z, cell, metadata, moving=None):
    natoms = positions.shape[0]
    if z is None:
        msg = (
            "atomic numbers are needed to build frames: pass atomic_numbers=, "
            "or keep the observation archive or band.con beside the band file"
        )
        raise ValueError(msg)
    meta = dict(metadata)
    if cell is None:
        lo = positions.min(axis=0)
        span = positions.max(axis=0) - lo + 2 * _FREE_PADDING
        lengths, angles = [float(x) for x in span], [90.0, 90.0, 90.0]
        meta["pbc"] = [False, False, False]
    else:
        lengths, angles = _lengths_angles(cell)
        # Lengths and angles lose the orientation that belongs to the positions.
        meta["lattice_vectors"] = np.asarray(cell, dtype=float).reshape(3, 3).tolist()
    if energy is not None and np.isfinite(energy):
        meta["energy"] = float(energy)
    if forces is not None and np.isnan(forces).all():
        forces = None  # not measured, so the frame gets no forces section
    meta.setdefault("units", {"energy": "eV", "length": "angstrom"})
    atoms = []
    for i in range(natoms):
        x, y, zc = (float(v) for v in positions[i])
        kwargs: dict[str, Any] = {}
        if forces is not None:
            kwargs.update(
                fx=float(forces[i, 0]), fy=float(forces[i, 1]), fz=float(forces[i, 2])
            )
        if moving is not None and not moving[i]:
            kwargs["fixed"] = [True, True, True]
        atoms.append(
            readcon.Atom(
                symbol=readcon.atomic_number_to_symbol(int(z[i])),
                x=x,
                y=y,
                z=zc,
                atom_id=i,
                **kwargs,
            )
        )
    frame = readcon.ConFrame(lengths, angles, atoms, metadata=meta)
    # Some writers group species in the constructor. An in-memory band
    # must keep the same indexing as its coordinates and force arrays.
    order = _file_order(frame)
    if hasattr(readcon, "subframe") and not np.array_equal(order, np.arange(natoms)):
        return readcon.subframe(frame, order.tolist())
    return frame


def _readcon():
    try:
        import readcon
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        msg = "readcon is required for frames: pip install 'chemparseplot[neb]'"
        raise ImportError(msg) from exc
    please_cite("readcon")
    return readcon


def _in_range_index(value, n: int) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not number.is_integer():
        return None
    index = int(number)
    if index < 0 or index >= n:
        return None
    return index


def _image_index(energies, summary, key: str = "max_energy_image") -> int:
    values = np.asarray(energies, dtype=float).reshape(-1)
    n = int(values.size)
    if n == 0:
        msg = "band has no images"
        raise ValueError(msg)
    raw = summary.get(key) if key in summary else None
    if raw is None:
        finite = np.isfinite(values)
        if not finite.any():
            msg = "band energies are not finite"
            raise ValueError(msg)
        return int(np.argmax(np.where(finite, values, -np.inf)))
    index = _in_range_index(raw, n)
    if index is None:
        msg = f"{key} must be an image index in 0..{n - 1}"
        raise ValueError(msg)
    return index


def band_frames(
    band: NebBand, *, band_index: int = 0, include_summary: bool = False
) -> list[Any]:
    """One ``readcon.ConFrame`` per image, with energy and forces.

    Supply the step number with ``band_index``. Set ``include_summary`` to
    record image roles and the run summary on the reactant of a final path.
    Intermediate steps may have no summary. The distinction matters for
    gprn files, where the summary also identifies the force convention.

    Atoms keep the file's order as their ``atom_id``. The metadata carries
    ``neb_bead`` (the image index) and ``neb_band``. A band without a cell
    is written in a box with 10 angstrom padding and ``pbc`` all false.
    """
    if (
        isinstance(band_index, bool)
        or not isinstance(band_index, int | np.integer)
        or band_index < 0
    ):
        msg = "band_index must be a nonnegative integer"
        raise ValueError(msg)
    readcon = _readcon()
    forces = band.forces
    frames = [
        _frame(
            readcon,
            band.positions[i],
            None if forces is None else forces[i],
            energy=band.energies[i],
            z=band.atomic_numbers,
            cell=band.cell,
            metadata={"neb_bead": i, "neb_band": int(band_index)},
            moving=band.moving,
        )
        for i in range(band.n_images)
    ]
    please_cite()
    if not include_summary:
        return frames
    summary = {
        k: (v.item() if hasattr(v, "item") else v)
        for k, v in band.summary.items()
        if "/" not in k and np.ndim(v) == 0
    }
    ci = summary.get("max_energy_image")
    last = band.n_images - 1
    for i, frame in enumerate(frames):
        meta = dict(frame.metadata)
        if i == 0:
            meta["role"] = "reactant"
            if summary:
                meta["neb_summary"] = summary
        elif i == last:
            meta["role"] = "product"
        elif ci is not None and _in_range_index(ci, band.n_images) == i:
            meta["role"] = "climbing"
        else:
            meta["role"] = "intermediate"
        frame.metadata = meta
    return frames


def observation_frames(obs: Observations) -> list[Any]:
    """One ``readcon.ConFrame`` per oracle evaluation, in evaluation order."""
    readcon = _readcon()
    return [
        _frame(
            readcon,
            obs.positions[i],
            obs.forces[i],
            energy=obs.energies[i],
            z=obs.atomic_numbers,
            cell=obs.cell,
            metadata={"frame_index": i},
        )
        for i in range(len(obs))
    ]


def write_observation_archive(obs: Observations, directory: str | Path) -> int:
    """Append the observations to a readcon-db observation archive.

    ``directory`` is the archive directory (``observations.rdb`` is created
    inside it), as gpridge's ``--gp-observation-archive`` writes it, so
    ``readcon_db.ArchiveReader(directory)`` reads the rows back in caller atom
    order. Rows without an energy or without forces are skipped. The archive
    stores an orthorhombic box: a non-orthorhombic cell raises ``ValueError`` and a
    free molecule gets a box around every row with 10 angstrom padding.

    :return: the number of rows written.
    """
    from chemparseplot.parse.eon.con_io import observation_archive_writer

    if obs.atomic_numbers is None:
        msg = "atomic numbers are needed for an observation archive"
        raise ValueError(msg)
    if obs.cell is None:
        flat = np.asarray(obs.positions, dtype=float).reshape(-1, 3)
        if flat.size == 0 or not np.isfinite(flat).all():
            msg = "observation positions must be finite to build a box"
            raise ValueError(msg)
        box = [float(x) for x in flat.max(axis=0) - flat.min(axis=0) + 2 * _FREE_PADDING]
    else:
        cell = np.asarray(obs.cell, dtype=float).reshape(3, 3)
        if np.abs(cell - np.diag(np.diag(cell))).max() > _ORTHO_TOL:
            msg = "the observation archive stores an orthorhombic box only"
            raise ValueError(msg)
        box = [float(x) for x in np.diag(cell)]
    keep = np.isfinite(obs.energies) & np.isfinite(obs.gradients).all(axis=(1, 2))
    if not keep.all():
        log.warning(
            "Skipping %d observations without an energy or forces", int((~keep).sum())
        )
    archive = observation_archive_writer(directory, obs.atomic_numbers, box)
    try:
        forces = obs.forces
        for i in np.flatnonzero(keep):
            archive.append(obs.positions[i], forces[i], float(obs.energies[i]))
        archive.flush()
        dropped = archive.dropped
    finally:
        archive.close()
    if dropped:
        msg = f"observation archive {directory}: {dropped} rows were not stored"
        raise RuntimeError(msg)
    please_cite()
    return int(keep.sum())


# --- Layout conversion ----------------------------------------------------------


def path_coordinates(band: NebBand) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative distance and parallel force (improved tangent) of a band.

    The forces of a band without gradients are NaN.
    """
    from chemparseplot.parse.trajectory.neb import compute_tangent_force

    n = band.n_images
    flat = band.positions.reshape(n, -1)
    rxn_coord = path_distance(flat)
    if band.gradients is None:
        return rxn_coord, np.full(n, np.nan)

    class _Image:  # the attributes compute_tangent_force reads
        calc = None

        def __init__(self, positions, forces):
            self.positions = positions
            self.arrays = {"forces": forces}

    images = [_Image(band.positions[i], band.forces[i]) for i in range(n)]
    return rxn_coord, compute_tangent_force(images, band.energies)


def _write_chemgp(f, band: NebBand, obs: Observations | None) -> None:
    n = band.n_images
    rxn_coord, f_para = path_coordinates(band)
    g = f.create_group("path")
    g["images"] = band.positions.reshape(n, -1)
    g["energies"] = band.energies
    if band.gradients is not None:
        g["gradients"] = band.gradients.reshape(n, -1)
    g["f_para"] = f_para
    g["rxn_coord"] = rxn_coord
    m = f.create_group("metadata")
    s = band.summary
    m["converged"] = bool(s.get("converged", False))
    if "oracle_calls" in s:
        m["oracle_calls"] = int(s["oracle_calls"])
    m["max_energy_image"] = _image_index(band.energies, s)
    if band.atomic_numbers is not None:
        m["atomic_numbers"] = np.asarray(band.atomic_numbers, dtype=np.int32)
    if band.cell is not None:
        m["cell"] = np.asarray(band.cell, dtype=float).reshape(9)
    conv = {k.split("/", 1)[1]: v for k, v in s.items() if k.startswith("convergence/")}
    if conv:
        c = f.create_group("convergence")
        for key, value in conv.items():
            c[key] = value
    if obs is not None:
        _write_training(f, obs)


def _write_training(f, obs: Observations) -> None:
    rows, dof = len(obs), obs.positions.shape[1] * 3
    t = f.create_group("training")
    t["n_rows"] = np.array([float(rows)])
    t["dof"] = np.array([float(dof)])
    t["positions"] = obs.positions.reshape(-1)
    t["gradients"] = obs.gradients.reshape(-1)
    t["energies"] = obs.energies


def _write_gpridge(f, band: NebBand, obs: Observations | None) -> None:
    for i in range(band.n_images):
        g = f.create_group(f"converged/{i}")
        g["positions"] = band.positions[i].reshape(-1)
        if band.gradients is not None:
            g["gradient"] = band.gradients[i].reshape(-1)
        g["energy"] = np.array([float(band.energies[i])])
    s = band.summary
    e = band.energies
    imax = _image_index(e, s)
    barrier = s.get("barrier_eV")
    reverse = s.get("barrier_reverse_eV")
    scalars = {
        "barrier_eV": float(e[imax] - e[0]) if barrier is None else float(barrier),
        "barrier_reverse_eV": (
            float(e[imax] - e[-1]) if reverse is None else float(reverse)
        ),
        "converged": float(bool(s.get("converged", False))),
        "max_energy_image": float(imax),
    }
    if "oracle_calls" in s:
        scalars["oracle_calls"] = s["oracle_calls"]
    for key, value in s.items():
        if "/" not in key and np.ndim(value) == 0 and key not in scalars:
            try:
                scalars[key] = float(value)
            except (TypeError, ValueError):
                continue
    for key, value in scalars.items():
        f[f"summary/{key}"] = np.array([float(value)])
    if obs is not None:
        _write_training(f, obs)


def write_band_h5(
    band: NebBand,
    dst: str | Path,
    *,
    layout: Layout = CHEMGP,
    observations: Observations | None = None,
) -> Path:
    """Save a computed band and optional oracle data in a new HDF5 file.

    Keep element identities, cell and constraints in the file. The optional
    observations must use the band's atom order. Missing observed energies
    are represented by NaN, as in gpridge training archives.
    """
    if layout not in (CHEMGP, GPRIDGE):
        msg = f"unknown layout {layout!r}: use {CHEMGP!r} or {GPRIDGE!r}"
        raise ValueError(msg)
    if (
        band.positions.ndim != _BAND_NDIM
        or band.positions.shape[-1] != _CARTESIAN
        or not band.positions.size
    ):
        msg = "Expected nonempty band positions with shape (images, atoms, 3)"
        raise ValueError(msg)
    if band.energies.shape != (band.n_images,) or not np.isfinite(band.energies).all():
        msg = "Expected one finite energy per image"
        raise ValueError(msg)
    if not np.isfinite(band.positions).all() or (
        band.gradients is not None
        and (
            band.gradients.shape != band.positions.shape
            or not np.isfinite(band.gradients).all()
        )
    ):
        msg = "Expected finite Cartesian coordinates and matching gradients"
        raise ValueError(msg)
    if band.atomic_numbers is not None and np.shape(band.atomic_numbers) != (
        band.natoms,
    ):
        msg = "Expected one atomic number per atom"
        raise ValueError(msg)
    if band.moving is not None and np.shape(band.moving) != (band.natoms,):
        msg = "Expected one moving flag per atom"
        raise ValueError(msg)
    if band.cell is not None and (
        np.shape(band.cell) != (3, 3) or not np.isfinite(band.cell).all()
    ):
        msg = "Expected a finite 3 by 3 cell"
        raise ValueError(msg)
    if observations is not None:
        obs = observations
        if (
            obs.energies.ndim != 1
            or obs.positions.shape != (len(obs), band.natoms, 3)
            or obs.gradients.shape != obs.positions.shape
            or not np.isfinite(obs.positions).all()
            or not np.isfinite(obs.gradients).all()
            or np.isinf(obs.energies).any()
        ):
            msg = "Observation coordinates, gradients and energies must match the band"
            raise ValueError(msg)
        if obs.atomic_numbers is not None and not np.array_equal(
            obs.atomic_numbers, band.atomic_numbers
        ):
            msg = "Observation atom identities must match the band in file order"
            raise ValueError(msg)
        if obs.cell is not None and not np.array_equal(obs.cell, band.cell):
            msg = "Observation cell must match the band"
            raise ValueError(msg)
    with _h5py().File(dst, "x") as handle:
        if layout == CHEMGP:
            _write_chemgp(handle, band, observations)
        else:
            _write_gpridge(handle, band, observations)
            if band.atomic_numbers is not None:
                handle["metadata/atomic_numbers"] = np.asarray(
                    band.atomic_numbers, dtype=np.int32
                )
            if band.cell is not None:
                handle["metadata/cell"] = np.asarray(band.cell).reshape(9)
        if band.moving is not None:
            handle["metadata/moving"] = np.asarray(band.moving, dtype=bool)
    please_cite()
    return Path(dst)


def convert_layout(
    src: str | Path,
    dst: str | Path,
    to: Layout,
    *,
    atomic_numbers=None,
    cell=None,
) -> Path:
    """Write the band (and the gpridge training set) of *src* in layout *to*.

    gpridge to ChemGP computes ``rxn_coord`` (cumulative distance) and
    ``f_para`` (force on the improved tangent) and stores the atomic numbers
    and cell found by :func:`read_band`. The ``/training`` group is copied
    as it is, so the ChemGP file keeps the oracle evaluations. ChemGP to
    gpridge writes ``/converged`` and the ``/summary`` scalars it can derive.
    *dst* must not exist.
    """
    if to not in (CHEMGP, GPRIDGE):
        msg = f"unknown layout {to!r}: use {CHEMGP!r} or {GPRIDGE!r}"
        raise ValueError(msg)
    band = read_band(src, atomic_numbers=atomic_numbers, cell=cell)
    obs = None
    if not _is_readcon_path(src) and _has_training(src):
        obs = read_observations(src, atomic_numbers=band.atomic_numbers, cell=band.cell)
    return write_band_h5(band, dst, layout=to, observations=obs)
