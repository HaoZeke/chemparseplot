# SPDX-License-Identifier: MIT
"""Recover stamped bands from the numbered eOn tables in research archives."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from chemparseplot import please_cite
from chemparseplot.parse.eon import con_io
from chemparseplot.parse.eon.neb_history import NebStep, read_neb_history

_COLUMNS = ["img", "rxn_coord", "energy", "f_para"]


def _index(directory, pattern):
    numbered = {}
    for path in directory.iterdir():
        match = re.fullmatch(pattern, path.name)
        if match:
            number = int(match[1])
            if number in numbered:
                msg = f"Duplicate step {number} in {directory}"
                raise ValueError(msg)
            numbered[number] = path
    return numbered


def _zero(directory):
    path = directory / "results.dat"
    if path.is_file():
        values = [
            fields[0]
            for line in path.read_text(encoding="utf-8").splitlines()
            if (fields := line.split())[1:] == ["energy_reference"]
        ]
        if len(values) == 1:
            return float(values[0])
    msg = "Supply energy_reference in eV or one energy_reference entry in results.dat"
    raise ValueError(msg)


def _table(path, count):
    with path.open(encoding="utf-8") as stream:
        if stream.readline().split() != _COLUMNS:
            msg = f"Expected columns {' '.join(_COLUMNS)} in {path}"
            raise ValueError(msg)
        rows = np.loadtxt(stream, ndmin=2)
    if rows.shape != (count, len(_COLUMNS)) or not np.isfinite(rows).all():
        msg = f"Expected one finite four-column row per geometry in {path}"
        raise ValueError(msg)
    rows = rows[np.argsort(rows[:, 0])]
    if not np.array_equal(rows[:, 0], np.arange(count)):
        msg = f"Image indices in {path} must cover 0 to {count - 1} exactly once"
        raise ValueError(msg)
    return rows


def _frames(table, path, number, zero, periodic):
    frames = con_io.read_con_frames(path)
    rows = _table(table, len(frames))
    for frame, (bead, coordinate, relative, force) in zip(frames, rows, strict=True):
        metadata = dict(frame.metadata)
        if "neb_bead" in metadata or "neb_band" in metadata:
            msg = f"{path} carries NEB stamps. Read it directly with read_neb_history."
            raise ValueError(msg)
        total = zero + relative
        existing = con_io.frame_energy_ev(frame)
        if existing is not None and not np.isclose(total, existing, rtol=0, atol=1e-6):
            msg = f"Energy conflict at image {bead:g} between {table} and {path}"
            raise ValueError(msg)
        length_scale, energy_scale = con_io.frame_unit_scales(frame)
        metadata.update(
            neb_band=number,
            neb_bead=int(bead),
            energy=float(total if existing is None else existing) / energy_scale,
            relative_energy=float(relative) / energy_scale,
            reaction_coordinate=float(coordinate) / length_scale,
            parallel_force=float(force) / con_io.frame_force_scale(frame),
        )
        if periodic is not None:
            metadata["pbc"] = periodic
        frame.metadata = metadata
        yield frame


def read_legacy_neb_history(
    directory: str | Path,
    *,
    energy_reference: float | None = None,
    pbc: bool | tuple[bool, bool, bool] | None = None,
) -> tuple[NebStep, ...]:
    """Convert matched, numbered eOn output to a native history.

    Use this for archives without frame stamps. Match ``neb_N.dat`` to
    ``neb_path_N.con`` by the integer N. The table gives zero-based image
    indices, path length (angstrom), relative energy (eV) and parallel
    force (eV/angstrom). The scalar reference in eV supplies the energy
    zero. The separate final ``neb.con`` and image values in ``results.dat``
    describe a different record and never enter these numbered bands.

    Set ``pbc=False`` for isolated molecules in a padded cell. The default
    respects the source frame. Pass the result to ``write_neb_corpus`` to
    retain the reconstructed associations in a single readcon-db archive.
    """
    folder = Path(directory)
    tables = _index(folder, r"neb_([0-9]+)\.dat")
    paths = _index(folder, r"neb_path_([0-9]+)\.con")
    if not tables or tables.keys() != paths.keys():
        msg = f"Expected matching numbered tables and paths in {folder}"
        raise ValueError(msg)
    zero = _zero(folder) if energy_reference is None else float(energy_reference)
    if not np.isfinite(zero):
        msg = "The energy reference must be finite"
        raise ValueError(msg)
    periodic = None
    if pbc is not None:
        axes = np.broadcast_to(np.asarray(pbc), (3,))
        if axes.dtype != bool:
            msg = "Use one boolean or three boolean values for pbc"
            raise ValueError(msg)
        periodic = axes.tolist()
    frames = [
        frame
        for number in sorted(paths)
        for frame in _frames(tables[number], paths[number], number, zero, periodic)
    ]
    steps = read_neb_history(frames)
    please_cite("eon")
    return tuple(
        replace(
            step,
            source=paths[step.band].name,
            metadata={"table": tables[step.band].name, "energy_reference_eV": zero},
        )
        for step in steps
    )
