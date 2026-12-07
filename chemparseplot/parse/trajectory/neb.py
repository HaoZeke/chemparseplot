"""NEB trajectory parser for ASE-readable formats (extxyz, .traj, etc.).

```{versionadded} 1.2.0
```

Loads trajectory files via ASE, computes NEB profile data (cumulative
distance, improved Henkelman-Jonsson tangent forces), and converts into
the formats expected by chemparseplot's plotting functions.
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
from ase import Atoms
from ase.io import read as ase_read

from chemparseplot.parse.neb_utils import (
    calculate_landscape_coords,
    compute_synthetic_gradients,
    create_landscape_dataframe,
)

log = logging.getLogger(__name__)


def _get_energy(
    atoms: Atoms,
    *,
    missing: Literal["none", "raise", "zero"] = "none",
) -> float | None:
    """Extract energy from an Atoms object, checking calc then ``atoms.info``.

    Missing energies are never silently treated as ``0.0`` unless the caller
    explicitly opts into ``missing="zero"``.
    """
    if atoms.calc is not None:
        try:
            return float(atoms.get_potential_energy())
        except Exception:
            log.debug("get_potential_energy() failed; falling back to atoms.info")
    if "energy" in atoms.info and atoms.info["energy"] is not None:
        return float(atoms.info["energy"])
    if missing == "none":
        return None
    if missing == "zero":
        return 0.0
    if missing == "raise":
        msg = (
            "Atoms frame has no potential energy (neither calculator evaluation "
            "nor atoms.info['energy']). Pass missing_energy='zero' to opt into "
            "zero imputation."
        )
        raise ValueError(msg)
    msg = f"Unsupported missing energy policy: {missing!r}"
    raise ValueError(msg)


def _get_forces(
    atoms: Atoms,
    *,
    missing: Literal["none", "raise", "zero"] = "none",
) -> np.ndarray | None:
    """Extract forces from an Atoms object, checking calc then stored arrays.

    Missing forces return ``None`` by default rather than fabricating an
    all-zero force array unless ``missing="zero"`` is explicitly requested.
    """
    if atoms.calc is not None:
        try:
            return np.asarray(atoms.get_forces(), dtype=float)
        except Exception:
            log.debug("get_forces() failed; falling back to stored force arrays")

    stored_forces = atoms.arrays.get("forces")
    if stored_forces is not None:
        return np.asarray(stored_forces, dtype=float)

    if missing == "none":
        return None
    if missing == "zero":
        return np.zeros_like(atoms.positions, dtype=float)
    if missing == "raise":
        msg = (
            "Atoms frame has no forces (neither calculator evaluation nor "
            "atoms.arrays['forces']). Pass missing_forces='zero' to opt into "
            "zero imputation."
        )
        raise ValueError(msg)
    msg = f"Unsupported missing forces policy: {missing!r}"
    raise ValueError(msg)


def _extract_energies(
    atoms_list: list[Atoms],
    *,
    missing_energy: Literal["raise", "zero"] = "raise",
) -> np.ndarray:
    """Collect energies across frames, rejecting incomplete frames by default."""
    if missing_energy not in ("raise", "zero"):
        msg = f"Unsupported missing_energy policy: {missing_energy!r}"
        raise ValueError(msg)
    energies = np.empty(len(atoms_list), dtype=float)
    missing_indices: list[int] = []
    for idx, atoms in enumerate(atoms_list):
        val = _get_energy(atoms, missing="zero" if missing_energy == "zero" else "none")
        if val is None:
            missing_indices.append(idx)
        else:
            energies[idx] = val
    if missing_indices:
        msg = (
            f"NEB trajectory frames {missing_indices} are missing energies "
            "(neither calculator result nor atoms.info['energy']). Provide "
            "complete energies or pass missing_energy='zero' to impute 0.0."
        )
        raise ValueError(msg)
    return energies


def _band_atoms(band) -> list[Atoms]:
    """ASE Atoms with energy and forces from a band read by ``band_h5``."""
    from ase.calculators.singlepoint import SinglePointCalculator

    atoms_list = []
    numbers = band.atomic_numbers
    if numbers is None:
        numbers = [1] * band.natoms
    forces = band.forces
    for i in range(band.n_images):
        atoms = Atoms(
            numbers=numbers,
            positions=band.positions[i],
            cell=band.cell,
            pbc=band.cell is not None,
        )
        atoms.info["energy"] = float(band.energies[i])
        atoms.calc = SinglePointCalculator(
            atoms,
            energy=float(band.energies[i]),
            forces=None if forces is None else forces[i],
        )
        atoms_list.append(atoms)
    return atoms_list


def load_trajectory(traj_file: str) -> list[Atoms]:
    """Load a trajectory file, returning all frames.

    ```{versionadded} 1.2.0
    ```

    ```{versionchanged} 1.15.0
    A CON file or a readcon-db corpus directory (gpridge ``band.con`` /
    ``band.con.corpus``) is read through readcon, with the energy and forces
    of every frame and the atoms in the writer's order. Other formats go
    through ASE.
    ```
    """
    from chemparseplot.parse.trajectory.band_h5 import _is_readcon_path, read_band

    if _is_readcon_path(traj_file):
        atoms_list = _band_atoms(read_band(traj_file))
        log.info(f"Loaded {len(atoms_list)} frames from {traj_file}")
        return atoms_list
    atoms_list = ase_read(traj_file, index=":")
    if isinstance(atoms_list, Atoms):
        atoms_list = [atoms_list]
    log.info(f"Loaded {len(atoms_list)} frames from {traj_file}")
    return atoms_list


def compute_cumulative_distance(atoms_list: list[Atoms]) -> np.ndarray:
    """Compute cumulative Euclidean path length along the NEB band.

    ```{versionadded} 1.2.0
    ```

    Returns a 1D array of length n_images with the cumulative distance
    from the first image.
    """
    n = len(atoms_list)
    dists = np.zeros(n)
    for i in range(1, n):
        delta = atoms_list[i].positions - atoms_list[i - 1].positions
        dists[i] = dists[i - 1] + np.linalg.norm(delta)
    return dists


def compute_tangent_force(
    atoms_list: list[Atoms],
    energies: np.ndarray,
    *,
    missing_forces: Literal["nan", "raise", "zero"] = "nan",
) -> np.ndarray:
    """Compute force component parallel to the path using the improved
    Henkelman-Jonsson tangent definition.

    ```{versionadded} 1.2.0
    ```

    For interior images, the tangent is energy-weighted (uphill neighbor
    gets more weight). Forces are read from each frame's calculator or
    ``atoms.arrays["forces"]``. Interior frames without forces yield
    ``np.nan`` by default (or raise on ``missing_forces="raise"``, or impute
    zeros on ``missing_forces="zero"``).

    Returns a 1D array of f_parallel values (one per image).
    """
    if missing_forces not in ("nan", "raise", "zero"):
        msg = f"Unsupported missing_forces policy: {missing_forces!r}"
        raise ValueError(msg)

    energies_arr = np.asarray(energies, dtype=float)
    if np.any(np.isnan(energies_arr)):
        msg = (
            "Cannot compute NEB tangent forces with missing (NaN) energies; "
            "provide complete energies for all frames."
        )
        raise ValueError(msg)

    n = len(atoms_list)
    f_para = np.zeros(n)

    for i in range(n):
        if i == 0 or i == n - 1:
            # Endpoint: f_parallel = 0 by convention
            f_para[i] = 0.0
            continue

        forces_i = _get_forces(
            atoms_list[i],
            missing="zero" if missing_forces == "zero" else "none",
        )
        if forces_i is None:
            if missing_forces == "raise":
                msg = (
                    f"NEB interior frame {i} is missing forces (neither "
                    "calculator result nor atoms.arrays['forces'])."
                )
                raise ValueError(msg)
            f_para[i] = np.nan
            continue

        # Tangent via improved H&J method
        pos_prev = atoms_list[i - 1].positions.ravel()
        pos_curr = atoms_list[i].positions.ravel()
        pos_next = atoms_list[i + 1].positions.ravel()

        tau_plus = pos_next - pos_curr
        tau_minus = pos_curr - pos_prev

        e_prev = energies_arr[i - 1]
        e_curr = energies_arr[i]
        e_next = energies_arr[i + 1]

        de_plus = e_next - e_curr
        de_minus = e_curr - e_prev

        if e_next > e_curr > e_prev:
            tau = tau_plus
        elif e_next < e_curr < e_prev:
            tau = tau_minus
        else:
            # At extremum: energy-weighted bisection
            de_max = max(abs(de_plus), abs(de_minus))
            de_min = min(abs(de_plus), abs(de_minus))
            if e_next > e_prev:
                tau = tau_plus * de_max + tau_minus * de_min
            else:
                tau = tau_plus * de_min + tau_minus * de_max

        tau_norm = np.linalg.norm(tau)
        if tau_norm > 0:
            tau_hat = tau / tau_norm
        else:
            tau_hat = tau

        forces_flat = forces_i.ravel()
        f_para[i] = np.dot(forces_flat, tau_hat)

    return f_para


def extract_profile_data(
    atoms_list: list[Atoms],
    *,
    missing_energy: Literal["raise", "zero"] = "raise",
    missing_forces: Literal["nan", "raise", "zero"] = "nan",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract profile data from trajectory frames.

    ```{versionadded} 1.2.0
    ```

    Returns (index, distance, energy, f_parallel) arrays. Incomplete frames
    missing energies raise ``ValueError`` by default (opt into
    ``missing_energy="zero"`` to impute ``0.0``).
    """
    n = len(atoms_list)
    indices = np.arange(n, dtype=float)
    distances = compute_cumulative_distance(atoms_list)
    energies = _extract_energies(atoms_list, missing_energy=missing_energy)
    f_para = compute_tangent_force(
        atoms_list, energies, missing_forces=missing_forces
    )
    return indices, distances, energies, f_para


def trajectory_to_profile_dat(
    atoms_list: list[Atoms],
    *,
    missing_energy: Literal["raise", "zero"] = "raise",
    missing_forces: Literal["nan", "raise", "zero"] = "nan",
) -> np.ndarray:
    """Convert trajectory to a (5, N) array matching eOn .dat layout.

    ```{versionadded} 1.2.0
    ```

    Columns: [index, reaction_coordinate, energy, f_parallel, zeros]
    This output can be fed directly into plot_energy_path as:
        plot_energy_path(ax, data[1], data[2], data[3], ...)
    """
    indices, distances, energies, f_para = extract_profile_data(
        atoms_list,
        missing_energy=missing_energy,
        missing_forces=missing_forces,
    )
    zeros = np.zeros(len(atoms_list))
    return np.array([indices, distances, energies, f_para, zeros])


def trajectory_to_landscape_df(
    atoms_list: list[Atoms],
    ira_kmax: float = 1.8,
    step: int = 0,
    *,
    missing_energy: Literal["raise", "zero"] = "raise",
    missing_forces: Literal["nan", "raise", "zero"] = "nan",
):
    """Convert trajectory to a polars DataFrame for plot_landscape_surface.

    ```{versionadded} 1.2.0
    ```

    Columns: r, p, grad_r, grad_p, z, step

    Uses RMSD from reactant (first frame) and product (last frame) as
    the 2D coordinate system, with synthetic gradients projected from
    the parallel force component.
    """
    try:
        from rgpycrumbs._aux import _import_from_parent_env

        ira_mod = _import_from_parent_env("ira_mod")
        ira_instance = ira_mod.IRA()
    except (ImportError, AttributeError):
        ira_instance = None

    rmsd_r, rmsd_p = calculate_landscape_coords(atoms_list, ira_instance, ira_kmax)

    energies = _extract_energies(atoms_list, missing_energy=missing_energy)
    f_para = compute_tangent_force(
        atoms_list, energies, missing_forces=missing_forces
    )

    grad_r, grad_p = compute_synthetic_gradients(rmsd_r, rmsd_p, f_para)
    return create_landscape_dataframe(rmsd_r, rmsd_p, grad_r, grad_p, energies, step)
