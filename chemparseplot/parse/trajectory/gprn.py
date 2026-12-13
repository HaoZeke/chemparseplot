# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Reader for a native gprn ``band.h5``.

A final band lives in ``/converged``. Optional ``/trace/<outer>/global_gp``
records are separate snapshots, indexed by the optimizer's outer iteration.
Both use Cartesian distance and the physical force projected onto the
energy-weighted tangent. The stored gradient is the negative of that force
vector. Structure labels come from the band metadata or companion files.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from chemparseplot.parse.trajectory.band_h5 import (
    GP_TRACE_SCHEMA,
    GPRIDGE,
    NebBand,
    _h5py,
    _numeric_keys,
    _resolve_structure,
    _schema,
    read_band,
)
from chemparseplot.parse.trajectory.hdf5 import (
    _band_path,
    _band_result,
    _path_to_profile_dat,
)
from chemparseplot.parse.types import ParserAttrs, TrajectoryNebPath, TrajectoryNebResult


def is_gprn_band(h5_file: str | Path) -> bool:
    """Identify a native final band, excluding ChemGP and trace-only files."""
    with _h5py().File(h5_file, "r") as handle:
        return (
            "converged" in handle
            and "path" not in handle
            and "steps" not in handle
            and _schema(handle) != GP_TRACE_SCHEMA
        )


def load_gprn_result(h5_file: str | Path) -> TrajectoryNebResult:
    """Read the final band with gradients for slope-aware profile plots."""
    if not is_gprn_band(h5_file):
        msg = f"{h5_file} needs a converged gprn band. Use load_neb_result for ChemGP."
        raise ValueError(msg)
    band = read_band(h5_file)
    if band.gradients is None:
        msg = "A gprn force profile needs a gradient on every image"
        raise ValueError(msg)
    result = _band_result(band, str(h5_file))
    metadata = dict(result.metadata)
    metadata.update(source="gprn", converged=bool(metadata.get("converged", False)))
    return replace(result, metadata=ParserAttrs(data=metadata))


def gprn_result_to_profile_dat(h5_file: str | Path) -> np.ndarray:
    """Return image index, distance, energy, parallel force and error placeholder."""
    return _path_to_profile_dat(load_gprn_result(h5_file).path)


def _values(group, field, size=None) -> np.ndarray:
    if field not in group:
        msg = f"{group.name} is missing {field}"
        raise ValueError(msg)
    values = np.asarray(group[field], dtype=float).reshape(-1)
    if (size is not None and values.size != size) or not np.isfinite(values).all():
        msg = f"{group.name}/{field} needs {size} finite values"
        raise ValueError(msg)
    return values


def _dimension(group, field) -> int:
    value = _values(group, field, 1).item()
    if not value.is_integer() or value < 1:
        msg = f"{group.name}/{field} must be a positive integer"
        raise ValueError(msg)
    return int(value)


def _trace_band(step) -> NebBand:
    geom = step["global_gp"]
    n = _dimension(geom, "n_images")
    dof = _dimension(geom, "dof")
    endpoints = 2
    if n < endpoints or dof % 3:
        msg = f"{geom.name} needs at least two images and Cartesian coordinates"
        raise ValueError(msg)
    positions = _values(geom, "positions", n * dof).reshape(n, -1, 3)
    gradients = _values(geom, "gradients", n * dof).reshape(n, -1, 3)
    energies = _values(step if "energies" in step else geom, "energies", n)
    return NebBand(GPRIDGE, positions, energies, gradients)


def load_gprn_step(
    h5_file: str | Path, outer: int, *, atomic_numbers=None, cell=None
) -> TrajectoryNebResult:
    """Read one outer iteration without materializing other snapshots."""
    with _h5py().File(h5_file, "r") as handle:
        trace = handle.get("trace")
        keys = _numeric_keys(trace) if trace is not None else []
        ids = {int(key): key for key in keys if "global_gp/positions" in trace[key]}
        if outer not in ids:
            available = ", ".join(map(str, ids)) or "none"
            msg = f"No gprn trace step {outer}. Available steps are {available}"
            raise ValueError(msg)
        band = _trace_band(trace[ids[outer]])
    z, c = _resolve_structure(
        h5_file,
        band.natoms,
        atomic_numbers=atomic_numbers,
        cell=cell,
        file_z=None,
        file_cell=None,
    )
    band = replace(
        band, atomic_numbers=z, cell=c, summary={"source": "gprn", "trace_step": outer}
    )
    return _band_result(band, str(h5_file))


def gprn_trace_steps(h5_file: str | Path) -> dict[int, TrajectoryNebPath]:
    """Read stored bands by outer iteration, ignoring diagnostic-only records."""
    paths = {}
    with _h5py().File(h5_file, "r") as handle:
        if "trace" in handle:
            trace = handle["trace"]
            for key in _numeric_keys(trace):
                step = trace[key]
                if "global_gp" in step and "positions" in step["global_gp"]:
                    paths[int(key)] = _band_path(_trace_band(step))
    return paths


def load_gprn_history(h5_file: str | Path) -> list[TrajectoryNebPath]:
    """Read snapshots in numeric order. A final band can have no history."""
    return list(gprn_trace_steps(h5_file).values())


def gprn_history_to_profile_dats(h5_file: str | Path) -> list[np.ndarray]:
    """Return one eOn profile per stored outer iteration."""
    steps = load_gprn_history(h5_file)
    if not steps:
        msg = f"{h5_file} has no gprn trace with positions"
        raise ValueError(msg)
    return [_path_to_profile_dat(step) for step in steps]
