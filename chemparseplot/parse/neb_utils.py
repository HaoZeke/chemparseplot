"""Shared NEB analysis utilities.

```{versionadded} 1.2.0
```

Functions common to all NEB trajectory sources (eOn, extxyz, etc.):
RMSD landscape coordinate calculation, synthetic 2D gradient projection,
and landscape DataFrame construction.
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
from ase import Atoms

# A finite-difference gradient along the path needs two samples.
_MIN_GRADIENT_POINTS = 2

log = logging.getLogger(__name__)


def calculate_landscape_coords(
    atoms_list: list[Atoms],
    ira_instance,
    ira_kmax: float,
    ref_a: Atoms | None = None,
    ref_b: Atoms | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate 2D landscape coordinates (RMSD-A, RMSD-B) for a path.

    ```{versionadded} 1.2.0
    ```

    ```{versionchanged} 1.5.0
    Added *ref_a* and *ref_b* parameters for explicit reference structures.
    ```

    :param atoms_list: List of ASE Atoms objects representing the path.
    :param ira_instance: An instantiated IRA object.
    :param ira_kmax: Factor on the IRA basis cutoff.
    :param ref_a: Reference structure A. Defaults to ``atoms_list[0]``.
    :param ref_b: Reference structure B. Defaults to ``atoms_list[-1]``.
    :return: A tuple of (rmsd_a, rmsd_b) arrays.
    """
    from concurrent.futures import ThreadPoolExecutor

    from rgpycrumbs.geom.api.alignment import calculate_rmsd_from_ref

    if ira_instance is None:
        msg = (
            "IRA is required for chemically meaningful RMSD landscape coordinates. "
            "Install or provide ira_mod instead of falling back to order-dependent "
            "ASE alignment."
        )
        raise ImportError(msg)

    if ref_a is None:
        ref_a = atoms_list[0]
    if ref_b is None:
        ref_b = atoms_list[-1]

    log.info("Calculating landscape coordinates (RMSD-A, RMSD-B)...")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(
            calculate_rmsd_from_ref,
            atoms_list,
            ira_instance,
            ref_atom=ref_a,
            ira_kmax=ira_kmax,
        )
        fut_b = pool.submit(
            calculate_rmsd_from_ref,
            atoms_list,
            ira_instance,
            ref_atom=ref_b,
            ira_kmax=ira_kmax,
        )
        rmsd_a = fut_a.result()
        rmsd_b = fut_b.result()
    return rmsd_a, rmsd_b


def compute_synthetic_gradients(
    rmsd_r: np.ndarray,
    rmsd_p: np.ndarray,
    f_para: np.ndarray,
    *,
    smooth: bool = False,
    window_length: int = 5,
    polyorder: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Project parallel force onto the 2D RMSD coordinate system.

    ```{versionadded} 1.2.0
    ```

    Computes synthetic gradients by projecting the NEB parallel force
    component along the tangent direction in (RMSD-R, RMSD-P) space.

    :param rmsd_r: RMSD from reactant for each image.
    :param rmsd_p: RMSD from product for each image.
    :param f_para: Force component parallel to the path for each image.
    :param smooth: Estimate the tangent on a Savitzky-Golay filtered path.
    :param window_length: Filter width in images. Shorter paths use raw positions.
    :param polyorder: Local polynomial order for the filter.
    :return: (grad_r, grad_p) arrays.
    """
    rmsd_r, rmsd_p, f_para = (
        np.asarray(values, dtype=float).reshape(-1) for values in (rmsd_r, rmsd_p, f_para)
    )
    n = rmsd_r.size
    if n != rmsd_p.size or n != f_para.size:
        msg = "RMSD coordinates and parallel forces must have the same length"
        raise ValueError(msg)
    if n < _MIN_GRADIENT_POINTS:
        zeros = np.zeros(n, dtype=float)
        return zeros, zeros
    if smooth and n >= window_length:
        from scipy.signal import savgol_filter

        rmsd_r = savgol_filter(rmsd_r, window_length, polyorder)
        rmsd_p = savgol_filter(rmsd_p, window_length, polyorder)
    dr = np.gradient(rmsd_r)
    dp = np.gradient(rmsd_p)
    norm_ds = np.sqrt(dr**2 + dp**2)
    norm_ds[norm_ds == 0] = 1.0
    tr = dr / norm_ds
    tp = dp / norm_ds
    grad_r = -f_para * tr
    grad_p = -f_para * tp
    return grad_r, grad_p


def create_landscape_dataframe(
    rmsd_r: np.ndarray,
    rmsd_p: np.ndarray,
    grad_r: np.ndarray,
    grad_p: np.ndarray,
    z: np.ndarray,
    step: int,
) -> pl.DataFrame:
    """Build a landscape DataFrame with the standard schema.

    ```{versionadded} 1.2.0
    ```

    :param rmsd_r: RMSD from reactant.
    :param rmsd_p: RMSD from product.
    :param grad_r: Synthetic gradient in R direction.
    :param grad_p: Synthetic gradient in P direction.
    :param z: Energy (or eigenvalue) data.
    :param step: Step index for this path segment.
    :return: Polars DataFrame with columns [r, p, grad_r, grad_p, z, step].
    """
    return pl.DataFrame(
        {
            "r": rmsd_r,
            "p": rmsd_p,
            "grad_r": grad_r,
            "grad_p": grad_p,
            "z": z,
            "step": step,
        }
    )
