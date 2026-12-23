# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""HDF5 NEB reader for ChemGP and gpridge output.

```{versionadded} 1.2.0
```

```{versionchanged} 1.15.0
Every reader also takes a gpridge ``band.h5`` and detects the layout from the
groups present (:func:`chemparseplot.parse.trajectory.band_h5.detect_layout`).
The readers take ``atomic_numbers`` and ``cell`` for files that store neither.
```

Reads ``neb_result.h5`` (final converged path) and ``neb_history.h5``
(per-step optimization history) produced by ChemGP's Julia NEB optimizer.

These files contain pre-computed ``f_para`` and ``rxn_coord``, so profile
data can be read directly without recomputing the Henkelman-Jonsson tangent.

A gpridge ``band.h5`` holds the converged band and every oracle evaluation of
the run, but no per-step bands. Its ``f_para`` and ``rxn_coord`` are computed
from the band, and its history is that one band. Its oracle evaluations can
join a landscape (:func:`observations_to_landscape_df`).
"""

import logging

import h5py
import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator

from chemparseplot.parse.neb_utils import (
    calculate_landscape_coords,
    compute_synthetic_gradients,
    create_landscape_dataframe,
)
from chemparseplot.parse.types import (
    ArrayGroup,
    ParserAttrs,
    TrajectoryNebPath,
    TrajectoryNebResult,
)

log = logging.getLogger(__name__)

# Step label of oracle evaluations in a landscape frame, below every band step.
OBSERVATION_STEP = -1


def _read_path_group(grp: h5py.Group) -> TrajectoryNebPath:
    """Extract arrays from an HDF5 path group.

    :param grp: An h5py Group containing ``images``, ``energies``,
        ``f_para``, ``rxn_coord``, and usually ``gradients`` datasets.
    :return: Named mapping with numpy arrays for each field. The gradients of
        a band without them are NaN.
    """
    images = np.asarray(grp["images"])
    return TrajectoryNebPath(
        images=images,
        energies=np.asarray(grp["energies"]),
        gradients=(
            np.asarray(grp["gradients"])
            if "gradients" in grp
            else np.full(images.shape, np.nan)
        ),
        f_para=np.asarray(grp["f_para"]),
        rxn_coord=np.asarray(grp["rxn_coord"]),
    )


def _read_metadata_group(grp: h5py.Group | None) -> ParserAttrs:
    """Read scalar/array metadata from an optional HDF5 metadata group."""

    if grp is None:
        return ParserAttrs()

    metadata: dict[str, object] = {}
    for key in grp:
        val = grp[key]
        if val.shape == ():
            metadata[key] = val[()]
        else:
            metadata[key] = np.asarray(val)
    return ParserAttrs(data=metadata)


def _reconstruct_atoms(
    images: np.ndarray,
    atomic_numbers: np.ndarray | None,
    cell: np.ndarray | None,
    gradients: np.ndarray,
    energies: np.ndarray,
) -> list[Atoms]:
    """Rebuild ASE Atoms from flattened positions and metadata.

    Each image's positions are ``(ndof,)`` where ``ndof = 3 * n_atoms``.
    A SinglePointCalculator is attached with energy and forces (``-gradients``).
    An image whose gradient is NaN gets an energy only.

    :param images: Array of shape ``(n_images, ndof)``.
    :param atomic_numbers: Optional array of shape ``(n_atoms,)``.
    :param cell: Optional array of shape ``(9,)`` (flattened 3x3 cell).
    :param gradients: Array of shape ``(n_images, ndof)``.
    :param energies: Array of shape ``(n_images,)``.
    :return: List of ASE Atoms objects with calculators attached.
    """
    n_images = images.shape[0]
    ndof = images.shape[1]
    n_atoms = ndof // 3

    if atomic_numbers is None:
        atomic_numbers = np.ones(n_atoms, dtype=int)  # default to H

    cell_matrix = None
    pbc = False
    if cell is not None:
        cell_matrix = cell.reshape(3, 3)
        pbc = True

    atoms_list = []
    for i in range(n_images):
        positions = images[i].reshape(n_atoms, 3)
        forces = -gradients[i].reshape(n_atoms, 3)
        if np.isnan(forces).all():
            forces = None
        energy = float(energies[i])

        atoms = Atoms(
            numbers=atomic_numbers,
            positions=positions,
            cell=cell_matrix,
            pbc=pbc,
        )
        calc = SinglePointCalculator(atoms, energy=energy, forces=forces)
        atoms.calc = calc
        atoms_list.append(atoms)

    return atoms_list


def _path_to_profile_dat(path: TrajectoryNebPath) -> np.ndarray:
    """Convert a typed path payload to eOn-style profile data."""

    n = len(path.energies)
    return np.array(
        [
            np.arange(n, dtype=float),
            path.rxn_coord,
            path.energies,
            path.f_para,
            np.zeros(n),
        ]
    )


def _path_to_atoms_list(
    path: TrajectoryNebPath,
    *,
    metadata: ParserAttrs,
) -> list[Atoms]:
    """Reconstruct ASE atoms from a typed path payload and metadata."""

    return _reconstruct_atoms(
        path.images,
        metadata["atomic_numbers"] if "atomic_numbers" in metadata else None,
        metadata["cell"] if "cell" in metadata else None,
        path.gradients,
        path.energies,
    )


def _gpridge_result(h5_file: str, atomic_numbers, cell) -> TrajectoryNebResult:
    """A gpridge band as a ChemGP-shaped result, with computed path coordinates."""
    from chemparseplot.parse.trajectory.band_h5 import read_band

    band = read_band(h5_file, atomic_numbers=atomic_numbers, cell=cell)
    return _band_result(band, h5_file)


def _band_path(band) -> TrajectoryNebPath:
    """Project a band into the shared trajectory representation."""
    from chemparseplot.parse.trajectory.band_h5 import path_coordinates

    rxn_coord, f_para = path_coordinates(band)
    n = band.n_images
    gradients = (
        band.gradients.reshape(n, -1)
        if band.gradients is not None
        else np.full((n, 3 * band.natoms), np.nan)
    )
    return TrajectoryNebPath(
        images=band.positions.reshape(n, -1),
        energies=band.energies,
        gradients=gradients,
        f_para=f_para,
        rxn_coord=rxn_coord,
    )


def _band_result(band, h5_file) -> TrajectoryNebResult:
    """Attach the available structure and run metadata to a resolved band."""
    path = _band_path(band)
    metadata: dict[str, object] = dict(band.summary)
    metadata["has_gradients"] = band.gradients is not None
    if band.atomic_numbers is not None:
        metadata["atomic_numbers"] = band.atomic_numbers
    else:
        log.warning(
            "%s stores no atomic numbers and none were found beside it; "
            "pass atomic_numbers= for chemically labelled structures",
            h5_file,
        )
    if band.cell is not None:
        metadata["cell"] = band.cell.reshape(9)
    return TrajectoryNebResult(
        path=path, convergence=ArrayGroup(), metadata=ParserAttrs(data=metadata)
    )


def _is_gpridge(h5_file: str) -> bool:
    from chemparseplot.parse.trajectory.band_h5 import GPRIDGE, detect_layout

    return detect_layout(h5_file) == GPRIDGE


def _with_structure(metadata: ParserAttrs, atomic_numbers, cell) -> ParserAttrs:
    data = dict(metadata)
    if atomic_numbers is not None:
        data["atomic_numbers"] = np.asarray(atomic_numbers, dtype=int)
    if cell is not None:
        data["cell"] = np.asarray(cell, dtype=float).reshape(-1)
    return ParserAttrs(data=data)


def load_neb_result(
    h5_file: str, *, atomic_numbers=None, cell=None, trace_step: int | None = None
) -> TrajectoryNebResult:
    """Read a ChemGP ``neb_result.h5`` file or a gpridge ``band.h5``.

    ```{versionadded} 1.2.0
    ```

    ```{versionchanged} 1.15.0
    Reads gpridge band files. *atomic_numbers* and *cell* override the file.
    ```

    :param h5_file: Path to the HDF5 result file.
    :param atomic_numbers: Atomic numbers in file order, for files without them.
    :param cell: ``(3, 3)`` lattice vectors (or 9 values) for periodic systems.
    :param trace_step: Explicit gprn outer iteration. Omit for the final band.
    :return: Structured result with keys ``path`` (from :func:`_read_path_group`),
        ``convergence`` (array mapping), and ``metadata`` (metadata mapping).
    """
    if trace_step is not None:
        from chemparseplot.parse.trajectory.gprn import load_gprn_step

        return load_gprn_step(
            h5_file, trace_step, atomic_numbers=atomic_numbers, cell=cell
        )
    if _is_gpridge(h5_file):
        return _gpridge_result(h5_file, atomic_numbers, cell)
    with h5py.File(h5_file, "r") as f:
        group = f["path"] if "path" in f else _step_groups(f)[-1]
        path_data = _read_path_group(group)

        convergence: dict[str, np.ndarray] = {}
        if "convergence" in f:
            conv_grp = f["convergence"]
            for key in conv_grp:
                convergence[key] = np.asarray(conv_grp[key])

        metadata = _read_metadata_group(f.get("metadata"))
    metadata = _with_structure(metadata, atomic_numbers, cell)

    log.info(
        "Loaded NEB result: %d images from %s",
        path_data.images.shape[0],
        h5_file,
    )
    return TrajectoryNebResult(
        path=path_data,
        convergence=ArrayGroup(data=convergence),
        metadata=metadata,
    )


def _step_groups(handle):
    from chemparseplot.parse.trajectory.band_h5 import _numeric_keys

    if "steps" not in handle:
        return [handle["path"]]
    group = handle["steps"]
    keys = _numeric_keys(group)
    if not keys:
        msg = "NEB history has no numeric steps"
        raise ValueError(msg)
    return [group[key] for key in keys]


def load_neb_history(h5_file: str) -> list[TrajectoryNebPath]:
    """Read a ChemGP ``neb_history.h5`` file.

    ```{versionadded} 1.2.0
    ```

    ```{versionchanged} 1.15.0
    A gpridge band contributes its final path. Explicit optimizer snapshots
    are available through :func:`chemparseplot.parse.trajectory.gprn.gprn_trace_steps`.
    ```

    :param h5_file: Path to the HDF5 history file.
    :return: List of typed path payloads (one per optimization step), sorted by
        step number. Each entry has the same structure as
        :func:`_read_path_group`.
    """
    if _is_gpridge(h5_file):
        return [_gpridge_result(h5_file, None, None).path]
    with h5py.File(h5_file, "r") as f:
        steps = [_read_path_group(group) for group in _step_groups(f)]

    log.info("Loaded NEB history: %d steps from %s", len(steps), h5_file)
    return steps


def result_to_profile_dat(h5_file: str, *, trace_step: int | None = None) -> np.ndarray:
    """Convert a result HDF5 to a (5, N) profile array.

    ```{versionadded} 1.2.0
    ```

    Layout matches eOn ``.dat`` format:
    ``[index, rxn_coord, energy, f_para, zeros]``.

    Reads directly from pre-computed HDF5 fields -- no tangent recomputation.

    :param h5_file: Path to ``neb_result.h5`` or a gpridge ``band.h5``.
    :return: Array of shape ``(5, n_images)``.
    """
    result = load_neb_result(h5_file, trace_step=trace_step)
    return _path_to_profile_dat(result.path)


def result_to_atoms_list(
    h5_file: str,
    *,
    atomic_numbers=None,
    cell=None,
    trace_step: int | None = None,
    require_species: bool = False,
) -> list[Atoms]:
    """Reconstruct ASE Atoms from a result HDF5 file.

    ```{versionadded} 1.2.0
    ```

    ```{versionchanged} 1.15.0
    Takes *atomic_numbers* and *cell*, and gpridge band files.
    ```

    :param h5_file: Path to ``neb_result.h5`` or a gpridge ``band.h5``.
    :return: List of Atoms with SinglePointCalculators attached.
    """
    result = load_neb_result(
        h5_file, atomic_numbers=atomic_numbers, cell=cell, trace_step=trace_step
    )
    if require_species and "atomic_numbers" not in result.metadata:
        msg = (
            "Structure rendering needs atomic numbers in the file or a companion band.con"
        )
        raise ValueError(msg)
    return _path_to_atoms_list(result.path, metadata=result.metadata)


def history_to_profile_dats(h5_file: str) -> list[np.ndarray]:
    """Convert a history HDF5 to a list of (5, N) profile arrays.

    ```{versionadded} 1.2.0
    ```

    One array per optimization step, sorted by step number.

    :param h5_file: Path to ``neb_history.h5``.
    :return: List of arrays, each of shape ``(5, n_images)``.
    """
    steps = load_neb_history(h5_file)
    return [_path_to_profile_dat(step_data) for step_data in steps]


def _ira_instance():
    try:
        from rgpycrumbs.api import ensure_import

        ira_mod = ensure_import("ira_mod")
        return ira_mod.IRA()
    except (ImportError, AttributeError):
        return None


def _rmsd_gradient_projection(
    positions: np.ndarray,
    gradients: np.ndarray,
    *,
    ref: np.ndarray,
    prod: np.ndarray,
    rmsd_r: np.ndarray,
    rmsd_p: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares ``(dE/dr, dE/dp)`` from Cartesian gradients.

    With ``r = RMSD(x, ref)`` the Jacobian row is ``(x - ref) / (N r)``, taken
    in the frame the file stores (a band and its evaluations share it). The
    pair solves ``J^T g2 = g`` in the least-squares sense; a row on an
    endpoint (``r`` or ``p`` zero) uses the other coordinate alone. A row
    without a measured gradient (NaN) gives NaN.
    """
    n_rows, natoms = positions.shape[:2]
    grad_r = np.full(n_rows, np.nan)
    grad_p = np.full(n_rows, np.nan)
    for i in range(n_rows):
        if not np.isfinite(gradients[i]).all():
            continue
        x = positions[i].reshape(-1)
        cols = []
        for refpos, rmsd in ((ref, rmsd_r[i]), (prod, rmsd_p[i])):
            cols.append(
                (x - refpos.reshape(-1)) / (natoms * rmsd)
                if rmsd > 0
                else np.zeros_like(x)
            )
        jac_t = np.column_stack(cols)
        sol, *_ = np.linalg.lstsq(jac_t, gradients[i].reshape(-1), rcond=None)
        grad_r[i], grad_p[i] = sol
    return grad_r, grad_p


def observations_to_landscape_df(
    observations,
    ref_atoms: Atoms,
    prod_atoms: Atoms,
    ira_kmax: float = 1.8,
    *,
    ira_instance=None,
    step: int = OBSERVATION_STEP,
):
    """Place oracle evaluations on the RMSD landscape of a band.

    ```{versionadded} 1.15.0
    ```

    ``r`` and ``p`` are the RMSDs from *ref_atoms* and *prod_atoms* (IRA),
    ``z`` is the evaluated energy, and ``grad_r``, ``grad_p`` project each
    Cartesian gradient onto the two RMSD directions by least squares. Rows
    without an energy are dropped. *step* defaults to
    :data:`OBSERVATION_STEP`, below every band step, so a ``last`` landscape
    path still picks the band.

    :param observations: :class:`~chemparseplot.parse.trajectory.band_h5.Observations`.
    :return: Polars DataFrame with columns ``[r, p, grad_r, grad_p, z, step]``.
    """
    keep = np.isfinite(observations.energies)
    positions = observations.positions[keep]
    gradients = observations.gradients[keep]
    energies = observations.energies[keep]
    atoms_list = _reconstruct_atoms(
        positions.reshape(len(energies), -1),
        observations.atomic_numbers,
        observations.cell,
        gradients.reshape(len(energies), -1),
        energies,
    )
    if ira_instance is None:
        ira_instance = _ira_instance()
    rmsd_r, rmsd_p = calculate_landscape_coords(
        atoms_list, ira_instance, ira_kmax, ref_a=ref_atoms, ref_b=prod_atoms
    )
    rmsd_r = np.asarray(rmsd_r, dtype=float)
    rmsd_p = np.asarray(rmsd_p, dtype=float)
    grad_r, grad_p = _rmsd_gradient_projection(
        positions,
        gradients,
        ref=ref_atoms.positions,
        prod=prod_atoms.positions,
        rmsd_r=rmsd_r,
        rmsd_p=rmsd_p,
    )
    return create_landscape_dataframe(rmsd_r, rmsd_p, grad_r, grad_p, energies, step)


def history_to_landscape_df(
    h5_file: str,
    ira_kmax: float = 1.8,
    *,
    atomic_numbers=None,
    cell=None,
    observations: bool = False,
):
    """Convert a history HDF5 to a landscape DataFrame.

    ```{versionadded} 1.2.0
    ```

    ```{versionchanged} 1.15.0
    Reads gpridge band files. ``observations=True`` adds the oracle
    evaluations of a gpridge file (:func:`observations_to_landscape_df`) as
    rows with step :data:`OBSERVATION_STEP`.
    ```

    Reconstructs Atoms per step for RMSD coordinates, uses pre-computed
    ``f_para`` for synthetic gradients.

    :param h5_file: Path to ``neb_history.h5`` or a gpridge ``band.h5``.
    :param ira_kmax: Factor on the IRA basis cutoff.
    :param atomic_numbers: Atomic numbers in file order, for files without them.
    :param cell: ``(3, 3)`` lattice vectors (or 9 values) for periodic systems.
    :param observations: Add the file's oracle evaluations to the surface.
    :return: Polars DataFrame with columns
        ``[r, p, grad_r, grad_p, z, step]``.
    """
    import polars as pl

    ira_instance = _ira_instance()

    if _is_gpridge(h5_file):
        result = _gpridge_result(h5_file, atomic_numbers, cell)
        metadata = result.metadata
        steps = [result.path]
    else:
        with h5py.File(h5_file, "r") as f:
            metadata = _read_metadata_group(f.get("metadata"))
        metadata = _with_structure(metadata, atomic_numbers, cell)
        steps = load_neb_history(h5_file)
    atomic_numbers = metadata["atomic_numbers"] if "atomic_numbers" in metadata else None
    cell = metadata["cell"] if "cell" in metadata else None

    frames = []

    for step_idx, step_data in enumerate(steps):
        atoms_list = _reconstruct_atoms(
            step_data.images,
            atomic_numbers,
            cell,
            step_data.gradients,
            step_data.energies,
        )

        rmsd_r, rmsd_p = calculate_landscape_coords(atoms_list, ira_instance, ira_kmax)
        grad_r, grad_p = compute_synthetic_gradients(rmsd_r, rmsd_p, step_data.f_para)
        df = create_landscape_dataframe(
            rmsd_r,
            rmsd_p,
            grad_r,
            grad_p,
            step_data.energies,
            step_idx,
        )
        frames.append(df)

    if observations:
        from chemparseplot.parse.trajectory.band_h5 import read_observations

        try:
            obs = read_observations(h5_file, atomic_numbers=atomic_numbers, cell=cell)
        except ValueError as exc:
            log.warning("No oracle evaluations to add: %s", exc)
        else:
            band = _reconstruct_atoms(
                steps[-1].images,
                atomic_numbers,
                cell,
                steps[-1].gradients,
                steps[-1].energies,
            )
            frames.insert(
                0,
                observations_to_landscape_df(
                    obs, band[0], band[-1], ira_kmax, ira_instance=ira_instance
                ),
            )

    return pl.concat(frames)
