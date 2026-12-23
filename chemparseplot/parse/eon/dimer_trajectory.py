"""Dimer/saddle search trajectory parser for eOn output.

Reads structured per-iteration data from ``climb.dat`` (TSV), the
concatenated trajectory from ``climb.con`` (movie file) and the mode of
every iteration from ``mode_NNN.dat``, as produced by eOn with
``write_movies=true``.

```{versionadded} 1.5.0
```
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl
from ase import Atoms

from chemparseplot.parse.eon import con_io
from chemparseplot.parse.eon._trajectory_common import (
    frame_rows_to_table,
    load_movie_and_table,
    load_optional_payload,
    read_first_structure,
    read_optional_first,
)

log = logging.getLogger(__name__)

DIMER_METADATA_COLUMNS = (
    "frame_index",
    "step_size",
    "delta_e",
    "convergence",
    "eigenvalue",
    "torque",
    "angle",
    "rotations",
)


@dataclass(frozen=True, slots=True)
class DimerTrajectoryData:
    """Container for a dimer/saddle search trajectory.

    Attributes
    ----------
    atoms_list
        Per-iteration structures from the movie file.
    dat_df
        Polars DataFrame with per-iteration metrics from ``climb.dat``.
    initial_atoms
        Starting structure (from ``reactant.con`` or ``pos.con``).
    saddle_atoms
        Final saddle point structure (from ``saddle.con``), or None.
    mode_vector
        Eigenvector at the saddle (from ``mode.dat``), or None.
    iteration_modes
        Eigenvector after each iteration of ``dat_df`` that has a
        ``mode_NNN.dat``, by iteration.
    """

    atoms_list: list[Atoms]
    dat_df: pl.DataFrame
    initial_atoms: Atoms
    saddle_atoms: Atoms | None = None
    mode_vector: np.ndarray | None = None
    iteration_modes: dict[int, np.ndarray] = field(default_factory=dict)


def parse_climb_dat(path: Path) -> pl.DataFrame:
    """Read the structured ``climb.dat`` TSV file.

    Parameters
    ----------
    path
        Path to the ``climb.dat`` file.

    Returns
    -------
    pl.DataFrame
        DataFrame with columns matching the TSV header.
    """
    return pl.read_csv(path, separator="\t")


def parse_climb_con(path: Path) -> list[Atoms]:
    """Read concatenated structures from the ``climb.con`` movie file.

    Parameters
    ----------
    path
        Path to the ``climb`` or ``climb.con`` file.

    Returns
    -------
    list[Atoms]
        List of ASE Atoms objects, one per iteration.
    """
    # eOn .con files may not have a .con extension for movie files
    return con_io.read_con_as_ase(path)


def _load_mode(path: Path, natoms: int) -> np.ndarray | None:
    """Read a mode of one ``x y z`` row per atom, or None without a file."""
    if not path.exists() or path.stat().st_size == 0:
        return None
    values = np.loadtxt(path)
    if values.size != 3 * natoms or not np.isfinite(values).all():
        msg = (
            f"{path.name} must hold one finite x y z row for each of the "
            f"{natoms} atoms, got shape {values.shape}"
        )
        raise ValueError(msg)
    return values.reshape(natoms, 3)


def _load_iteration_modes(
    job_dir: Path, iterations: pl.Series, natoms: int
) -> dict[int, np.ndarray]:
    """Read the mode files of *iterations*.

    Files of other iterations are left over from an earlier, longer search in
    the same directory.
    """
    modes = {}
    for iteration in iterations:
        mode = _load_mode(job_dir / f"mode_{iteration:03d}.dat", natoms)
        if mode is not None:
            modes[iteration] = mode
    return modes


def table_from_dimer_metadata(frames: list) -> pl.DataFrame:
    """Reconstruct climb metrics from per-frame CON metadata."""

    df = frame_rows_to_table(
        frames,
        DIMER_METADATA_COLUMNS,
        allow_leading_incomplete=True,
    )
    if df.is_empty():
        return df
    return df.rename({"frame_index": "iteration"})


def load_dimer_trajectory(job_dir: Path) -> DimerTrajectoryData:
    """Load a complete dimer/saddle search trajectory from an eOn job directory.

    Expects the job to have been run with ``write_movies=true``.

    Parameters
    ----------
    job_dir
        Path to the eOn job output directory containing ``climb``,
        ``climb.dat``, ``saddle.con``, etc.

    Returns
    -------
    DimerTrajectoryData
        Combined trajectory data.

    Raises
    ------
    FileNotFoundError
        If required files (``climb``, ``climb.dat``) are missing.
    ValueError
        If a mode file does not hold one finite row for each atom.
    """
    atoms_list, dat_df = load_movie_and_table(
        job_dir,
        movie_stem="climb",
        dat_name="climb.dat",
        parse_dat=parse_climb_dat,
        metadata_columns=DIMER_METADATA_COLUMNS,
        build_table_from_metadata=table_from_dimer_metadata,
        log_label="dimer",
    )

    initial = read_optional_first(job_dir, ("reactant.con", "pos.con"))
    if initial is None:
        if not atoms_list:
            msg = f"No reactant.con, pos.con, or climb frames in {job_dir}"
            raise ValueError(msg)
        log.warning("No reactant.con or pos.con found; using first movie frame")
        initial = atoms_list[0]

    saddle = load_optional_payload(job_dir / "saddle.con", read_first_structure)

    return DimerTrajectoryData(
        atoms_list=atoms_list,
        dat_df=dat_df,
        initial_atoms=initial,
        saddle_atoms=saddle,
        mode_vector=_load_mode(job_dir / "mode.dat", len(initial)),
        iteration_modes=_load_iteration_modes(job_dir, dat_df["iteration"], len(initial)),
    )
