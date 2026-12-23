# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""Parse ORCA NEB calculations via a stable public API.

**OPI is an optional internal backend.** Prefer::

    from chemparseplot.parse.orca.neb import parse_orca_neb

Do **not** import ``opi`` in application code for suite-supported workflows.

- ``backend="auto"`` (default): read standalone ``.interp`` or try OPI for a full job.
- ``backend="opi"``: require OPI (ORCA 6.1+ / ``opi`` package).
- ``backend="legacy"``: ``.interp`` only.

Returns :class:`~chemparseplot.parse.types.OrcaNebResult` for plot helpers.

```{versionadded} 0.2.0
```
```{versionchanged} 1.9.0
OPI is loaded only through :mod:`chemparseplot.parse.orca._opi` (no
``rgpycrumbs.ensure_import``). Public entry supports ``backend=`` selection.
```
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from chemparseplot._numerics import blue_norm2
from chemparseplot.parse.orca._opi import get_opi_output_class, opi_available
from chemparseplot.parse.types import OrcaNebResult
from chemparseplot.units import Q_, convert_energy_magnitude

Backend = Literal["auto", "opi", "legacy"]


def _get_opi_output():
    """Get OPI Output class (lazy). Public tests may monkeypatch this."""
    return get_opi_output_class()


def _has_opi() -> bool:
    return opi_available()


# Back-compat: prefer :func:`chemparseplot.parse.orca._opi.opi_available`.
# Recomputed at import; use opi_available() for a live probe after installs.
HAS_OPI = opi_available()


@dataclass(frozen=True, slots=True)
class _OpiGeometry:
    """Typed geometry payload extracted from one OPI image."""

    coordinates: np.ndarray
    atomic_numbers: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _OpiNebImage:
    """Typed per-image NEB record extracted from OPI output."""

    energy_ev: float
    geometry: _OpiGeometry | None = None
    force: np.ndarray | None = None


def parse_orca_neb(
    basename: str,
    working_dir: Path | None = None,
    *,
    backend: Backend = "auto",
) -> OrcaNebResult:
    """Parse ORCA NEB into :class:`OrcaNebResult` (public entry point).

    Parameters
    ----------
    basename
        ORCA job basename (without extension).
    working_dir
        Directory containing ORCA outputs (default: cwd).
    backend
        ``auto`` (default): use a standalone ``.interp`` directly. For a full
        calculation use OPI, falling back to ``.interp`` on import failure.
        ``opi``: require OPI. ``legacy``: ``.interp`` only.

    Returns
    -------
    OrcaNebResult
        Structured NEB data for :mod:`chemparseplot.plot.neb`.

    Example
    -------
    >>> from chemparseplot.parse.orca.neb import parse_orca_neb
    >>> data = parse_orca_neb("job", Path("calc"))
    """
    if working_dir is None:
        working_dir = Path.cwd()
    working_dir = Path(working_dir)

    if backend == "legacy" or (
        backend == "auto"
        and (working_dir / f"{basename}.interp").is_file()
        and not any(
            (working_dir / f"{basename}{suffix}").is_file()
            for suffix in (".property.json", ".property.txt", ".gbw", ".json")
        )
    ):
        return _require_fallback(basename, working_dir)

    if backend in ("auto", "opi"):
        try:
            return _parse_orca_neb_opi(basename, working_dir)
        except ImportError:
            if backend == "opi":
                raise
        # auto + ImportError: fall through to legacy
        if backend == "auto":
            legacy = parse_orca_neb_fallback(basename, working_dir)
            if legacy is not None:
                return legacy
            msg = (
                "OPI is not available and no legacy "
                f"{basename}.interp was found under {working_dir}. "
                "Install chemparseplot[opi] or provide ORCA NEB .interp output."
            )
            raise FileNotFoundError(msg)

    msg = f"Unknown backend {backend!r}; expected auto|opi|legacy"
    raise ValueError(msg)


def _require_fallback(basename: str, working_dir: Path) -> OrcaNebResult:
    legacy = parse_orca_neb_fallback(basename, working_dir)
    if legacy is None:
        msg = f"No legacy NEB data for {basename!r} under {working_dir}"
        raise FileNotFoundError(msg)
    return legacy


def _parse_orca_neb_opi(basename: str, working_dir: Path) -> OrcaNebResult:
    """Parse ORCA NEB using OPI only (internal)."""
    Output = _get_opi_output()

    output = Output(basename, working_dir=working_dir)
    # Property tables index each geometry. Orbital files have their own count.
    if hasattr(output, "parse_property"):
        output.parse_property()
    else:
        output.parse()
    properties = getattr(output, "results_properties", None)
    geometries = getattr(properties, "geometries", None)
    if isinstance(geometries, (list, tuple)):
        n_images = len(geometries)
    else:
        n_images = output.num_results_gbw
    if not n_images:
        msg = "No ORCA image geometries found. Supply the band property table or .interp."
        raise ValueError(msg)

    converged = output.terminated_normally()
    images = [_read_opi_neb_image(output, index=i) for i in range(n_images)]
    energies = np.array([image.energy_ev for image in images])

    # Calculate RMSD from reactant and product if geometries available
    rmsd_r = None
    rmsd_p = None
    grad_r = None
    grad_p = None
    forces = [image.force for image in images]

    if len(images) >= 2 and all(image.geometry is not None for image in images):
        if len({im.geometry.atomic_numbers for im in images if im.geometry}) != 1:
            msg = "ORCA atom identities or order differ between images"
            raise ValueError(msg)
        try:
            atoms_list = [_geometry_to_atoms(image.geometry) for image in images]  # type: ignore[arg-type]

            # Calculate RMSD from reactant and product
            rmsd_r = np.array(
                [_calculate_rmsd(atoms_list[0], atoms) for atoms in atoms_list]
            )
            rmsd_p = np.array(
                [_calculate_rmsd(atoms_list[-1], atoms) for atoms in atoms_list]
            )

            # Calculate synthetic gradients if forces available
            if all(f is not None for f in forces):
                grad_r, grad_p = _compute_synthetic_gradients(
                    rmsd_r, rmsd_p, forces, atoms_list
                )
        except ImportError:
            # ASE not available, skip RMSD calculation
            pass

    # Get barrier heights
    if len(energies) > 1:
        e_reactant = energies[0]
        e_product = energies[-1]
        e_max = energies.max()
        barrier_forward = e_max - e_reactant
        barrier_reverse = e_max - e_product
    else:
        barrier_forward = None
        barrier_reverse = None

    return OrcaNebResult(
        energies=energies,
        rmsd_r=rmsd_r,
        rmsd_p=rmsd_p,
        grad_r=grad_r,
        grad_p=grad_p,
        forces=forces if any(f is not None for f in forces) else None,
        converged=converged,
        n_images=n_images,
        barrier_forward=barrier_forward,
        barrier_reverse=barrier_reverse,
        source="opi",
        orca_version=str(
            getattr(getattr(properties, "calculation_status", None), "version", None)
            or getattr(output, "orca_version", "unknown")
        ),
    )


def _opi_geometry(output, index: int) -> _OpiGeometry | None:
    """Get element identities and Cartesian coordinates in angstrom."""
    structure_reader = getattr(output, "get_structure", None)
    if structure_reader is not None:
        structure = structure_reader(index=index)
        if structure is None:
            return None
        atoms = tuple(structure.atoms)
        if atoms:
            return _OpiGeometry(
                coordinates=np.array([atom.coordinates.coordinates for atom in atoms]),
                atomic_numbers=tuple(atom.element.atomic_number for atom in atoms),
            )

    # Some readers supply geometry records instead of Structure objects.
    try:
        geom = output.get_geometry(index=index)
        return _OpiGeometry(
            coordinates=np.asarray(geom.coordinates.cartesians),
            atomic_numbers=tuple(atom.atomic_number for atom in geom.atoms),
        )
    except (AttributeError, KeyError):
        return None


def _read_opi_neb_image(output, *, index: int) -> _OpiNebImage:
    """Read an indexed energy and optional Cartesian forces in eV/angstrom."""
    energy_eh = output.get_final_energy(index=index)
    if energy_eh is None or not np.isfinite(energy_eh):
        msg = f"Missing or non-finite energy for ORCA image {index}"
        raise ValueError(msg)
    geometry = _opi_geometry(output, index)
    try:
        gradient = output.get_gradient(index=index)
    except (AttributeError, KeyError):
        gradient = None
    force = None
    if gradient is not None:
        cartesian = np.asarray(gradient, dtype=float).reshape(-1, 3)
        if not np.isfinite(cartesian).all() or (
            geometry is not None and cartesian.shape != geometry.coordinates.shape
        ):
            msg = f"Invalid Cartesian gradient for ORCA image {index}"
            raise ValueError(msg)
        bohr = Q_(1.0, "bohr").to("angstrom").magnitude
        force = -convert_energy_magnitude(cartesian, "eV", source_unit="hartree") / bohr
    return _OpiNebImage(
        energy_ev=float(convert_energy_magnitude(energy_eh, "eV", source_unit="hartree")),
        geometry=geometry,
        force=force,
    )


def _geometry_to_atoms(geometry: _OpiGeometry):
    """Convert a typed OPI geometry payload to ASE Atoms."""

    from ase import Atoms

    return Atoms(numbers=geometry.atomic_numbers, positions=geometry.coordinates)


def _calculate_rmsd(ref: Any, mobile: Any) -> float:
    """Calculate RMSD between two ASE Atoms objects (simple, no alignment)."""
    pos_ref = ref.get_positions()
    pos_mob = mobile.get_positions()
    diff = pos_ref - pos_mob
    return float(blue_norm2(diff) / np.sqrt(len(ref)))


def _compute_synthetic_gradients(rmsd_r, rmsd_p, forces, atoms_list):
    """Minimum-norm gradient preserving signed work along the observed band.

    For displacements dX and projected increments (dr, dp), require
    g_r dr + g_p dp = -F . dX. No normal derivative is measured.
    """
    if all(force is None for force in forces):
        return np.zeros_like(rmsd_r), np.zeros_like(rmsd_p)
    xyz = np.asarray([atoms.get_positions() for atoms in atoms_list])
    displacement = np.gradient(xyz, axis=0)
    work = -np.einsum("ijk,ijk->i", np.asarray(forces), displacement)
    dr, dp = np.gradient(rmsd_r), np.gradient(rmsd_p)
    norm_sq = dr**2 + dp**2
    scale = np.divide(work, norm_sq, out=np.full_like(work, np.nan), where=norm_sq > 0)
    return dr * scale, dp * scale


def parse_orca_neb_fallback(
    basename: str, working_dir: Path | None = None
) -> OrcaNebResult | None:
    """Parse ORCA NEB using legacy regex parsing (ORCA < 6.1).

    Images in the final iteration supply the energies and barriers in eV.
    This file supplies neither convergence nor an ORCA version.

    Returns
    -------
    OrcaNebResult or None
        NEB data, or None if the file or image table is absent. A malformed
        image raises ValueError.
    """
    from chemparseplot.parse.orca.neb.interp import extract_interp_points

    if working_dir is None:
        working_dir = Path.cwd()

    interp_file = working_dir / f"{basename}.interp"
    if not interp_file.exists():
        return None

    data = extract_interp_points(interp_file.read_text())
    if not data:
        return None

    last = data[-1].nebpath
    energies = convert_energy_magnitude(
        last.energy.magnitude, "eV", source_unit="hartree"
    )
    if len(energies) < 2:
        msg = f"Expected both endpoint images in {interp_file}"
        raise ValueError(msg)
    peak = float(energies.max())
    return OrcaNebResult(
        energies=energies,
        converged=None,
        barrier_forward=peak - float(energies[0]),
        barrier_reverse=peak - float(energies[-1]),
        source="legacy_interp",
        path_length=np.asarray(last.arc_dist.to("angstrom").magnitude),
    )
