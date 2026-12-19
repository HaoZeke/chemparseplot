"""Shared NEB analysis utilities.

```{versionadded} 1.2.0
```

Functions common to all NEB trajectory sources (eOn, extxyz, etc.):
RMSD landscape coordinate calculation, synthetic 2D gradient projection,
and landscape DataFrame construction.
"""

from __future__ import annotations

import logging
from itertools import pairwise

import numpy as np
import polars as pl
from ase import Atoms

from chemparseplot import please_cite
from chemparseplot._geometry import row_norms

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
    please_cite("rmsd_map")
    return rmsd_a, rmsd_b


def _arc_derivative(values: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Differentiate samples along consecutive segments of the projected path.

    The quadratic through three samples gives each adjacent secant the
    weight of the opposite interval. At a repeated image only the moving
    side supplies a derivative. Two stationary sides give zero.
    """
    result = np.zeros_like(values, dtype=float)
    if values.size < _MIN_GRADIENT_POINTS:
        return result
    slopes = np.divide(
        np.diff(values), lengths, out=np.zeros_like(lengths), where=lengths > 0
    )
    result[0], result[-1] = slopes[0], slopes[-1]
    left, right = lengths[:-1], lengths[1:]
    total = left + right
    weight = np.divide(right, total, out=np.zeros_like(total), where=total > 0)
    interior = weight * slopes[:-1] + (1 - weight) * slopes[1:]
    result[1:-1] = np.where((left > 0) & (right > 0), interior, slopes[:-1] + slopes[1:])
    return result


def compute_synthetic_gradients(
    rmsd_r: np.ndarray,
    rmsd_p: np.ndarray,
    f_para: np.ndarray,
    *,
    smooth: bool = False,
    window_length: int = 5,
    polyorder: int = 2,
    path_length: np.ndarray | None = None,
    step: np.ndarray | None = None,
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
    :param path_length: Cumulative physical path length for each image. If
        supplied, enforce the chain rule along the projected curve. A point
        with zero projected speed has no identifiable tangent. Its gradient
        is NaN. Without a physical coordinate, use projected arc length.
    :param step: Split successive optimisation steps into independent bands.
        Smoothing and derivatives never span a step boundary.
    :return: (grad_r, grad_p) arrays.
    """
    rmsd_r, rmsd_p, f_para = (
        np.asarray(values, dtype=float).reshape(-1) for values in (rmsd_r, rmsd_p, f_para)
    )
    n = rmsd_r.size
    if n != rmsd_p.size or n != f_para.size:
        msg = "RMSD coordinates and parallel forces must have the same length"
        raise ValueError(msg)
    if path_length is not None:
        path_length = np.asarray(path_length, dtype=float).reshape(-1)
        if path_length.size != n or not np.isfinite(path_length).all():
            msg = "path_length needs one finite coordinate per image"
            raise ValueError(msg)
    if step is not None:
        step = np.asarray(step, dtype=float).reshape(-1)
        if step.size != n or not np.isfinite(step).all():
            msg = "step needs one finite label per image"
            raise ValueError(msg)
        starts = np.flatnonzero(np.diff(step)) + 1
        if starts.size:
            gx, gy = np.empty(n), np.empty(n)
            limits = np.r_[0, starts, n]
            for first, last in pairwise(limits):
                part = slice(first, last)
                if last - first < _MIN_GRADIENT_POINTS:
                    gx[part] = gy[part] = np.nan
                    continue
                gx[part], gy[part] = compute_synthetic_gradients(
                    rmsd_r[part],
                    rmsd_p[part],
                    f_para[part],
                    smooth=smooth,
                    window_length=window_length,
                    polyorder=polyorder,
                    path_length=None if path_length is None else path_length[part],
                )
            return gx, gy
    if n < _MIN_GRADIENT_POINTS:
        if path_length is not None:
            return np.full(n, np.nan), np.full(n, np.nan)
        zeros = np.zeros(n, dtype=float)
        return zeros, zeros
    if smooth and n >= window_length:
        from scipy.signal import savgol_filter

        rmsd_r = savgol_filter(rmsd_r, window_length, polyorder)
        rmsd_p = savgol_filter(rmsd_p, window_length, polyorder)
    if path_length is not None:
        if np.any(np.diff(path_length) <= 0):
            msg = "path_length must increase strictly within each step"
            raise ValueError(msg)
        # The minimum-norm gradient g satisfies g . dx/ds = -F_parallel.
        dr = np.gradient(rmsd_r, path_length)
        dp = np.gradient(rmsd_p, path_length)
        speed_sq = dr**2 + dp**2
        scale = np.divide(-f_para, speed_sq, out=np.full(n, np.nan), where=speed_sq > 0)
        return dr * scale, dp * scale
    lengths = np.hypot(np.diff(rmsd_r), np.diff(rmsd_p))
    dr = _arc_derivative(rmsd_r, lengths)
    dp = _arc_derivative(rmsd_p, lengths)
    norm_ds = row_norms(np.column_stack((dr, dp)))
    norm_ds[norm_ds == 0] = 1.0
    tr = dr / norm_ds
    tp = dp / norm_ds
    grad_r = -f_para * tr
    grad_p = -f_para * tp
    return grad_r, grad_p


def create_landscape_dataframe(  # noqa: PLR0917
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
