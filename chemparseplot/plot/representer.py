# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Finite GP representer matching proofs/lean/LandfoldFes/Representer.lean.

The noise-free mean at the observation sites solves K alpha = y.
These helpers build an IMQ Gram, solve that system, and check that
the table is a stable section of K (Eqs. representer, interp, gram-adj).
"""

from __future__ import annotations

import numpy as np

from chemparseplot._numerics import blue_norm2_rows

_MAX_CONDITION = 1e12

__all__ = [
    "adj_k2",
    "apply_k2",
    "coalesce_sites",
    "det_k2",
    "farthest_indices",
    "imq_gram",
    "solve_representer",
    "training_residual",
]


def det_k2(a, b, c):
    """Lean ``detK2``."""
    return a * c - b * b


def adj_k2(a, b, c, y1, y2):
    """Lean ``adjK2``."""
    return (c * y1 - b * y2, -b * y1 + a * y2)


def apply_k2(a, b, c, alpha1, alpha2):
    """Lean ``applyK2``."""
    return (a * alpha1 + b * alpha2, b * alpha1 + c * alpha2)


def imq_gram(xy: np.ndarray, eps: float) -> np.ndarray:
    """Value IMQ Gram on the observation sites."""
    xy = np.asarray(xy, dtype=float)
    if xy.shape[1:] != (2,):
        msg = "xy must be (n, 2)"
        raise ValueError(msg)
    if not np.isfinite(xy).all():
        msg = "xy must be finite"
        raise ValueError(msg)
    if not np.isfinite(eps) or eps <= 0.0:
        msg = "eps must be finite and > 0"
        raise ValueError(msg)
    d2 = np.sum((xy[:, None, :] - xy[None, :, :]) ** 2, axis=-1)
    return 1.0 / np.sqrt(1.0 + d2 / (eps * eps))


def solve_representer(xy: np.ndarray, z: np.ndarray, eps: float, nugget: float = 1e-12):
    """Solve the regularised system after checking the Gram matrix condition."""
    z = np.asarray(z, dtype=float).reshape(-1)
    gram = imq_gram(xy, eps)
    if z.shape[0] != gram.shape[0]:
        msg = "z length must match xy rows"
        raise ValueError(msg)
    if not z.size or not np.isfinite(z).all() or not np.isfinite(nugget) or nugget < 0:
        msg = "Expected finite observations and a finite nonnegative nugget"
        raise ValueError(msg)
    system = gram + nugget * np.eye(gram.shape[0])
    cond = float(np.linalg.cond(system))
    if not np.isfinite(cond) or cond > _MAX_CONDITION:
        msg = f"Gram is not a stable representer (cond={cond})"
        raise ValueError(msg)
    alpha = np.linalg.solve(system, z)
    return alpha, system


def training_residual(
    xy: np.ndarray, z: np.ndarray, eps: float, nugget: float = 1e-12
) -> np.ndarray:
    """Predicted minus observed values at the training sites."""
    alpha, system = solve_representer(xy, z, eps, nugget)
    # The nugget belongs to the solve, not the interpolation kernel.
    return system @ alpha - nugget * alpha - np.asarray(z, dtype=float).reshape(-1)


def coalesce_sites(s1, s2, z, g1=None, g2=None, ndigits: int = 9):
    """Mean-merge coincident sites so the Gram has one row per location."""
    s1 = np.asarray(s1, dtype=float).reshape(-1)
    s2 = np.asarray(s2, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)
    keys = list(zip(np.round(s1, ndigits), np.round(s2, ndigits), strict=True))
    buckets: dict[tuple, list[int]] = {}
    for i, key in enumerate(keys):
        buckets.setdefault(key, []).append(i)
    order = list(buckets.values())
    idx = [b[0] for b in order]
    out_s1 = np.array([float(np.mean(s1[b])) for b in order])
    out_s2 = np.array([float(np.mean(s2[b])) for b in order])
    out_z = np.array([float(np.mean(z[b])) for b in order])
    out_g1 = out_g2 = None
    if g1 is not None and g2 is not None:
        g1 = np.asarray(g1, dtype=float).reshape(-1)
        g2 = np.asarray(g2, dtype=float).reshape(-1)
        out_g1 = np.array([float(np.mean(g1[b])) for b in order])
        out_g2 = np.array([float(np.mean(g2[b])) for b in order])
    return out_s1, out_s2, out_g1, out_g2, out_z, np.asarray(idx)


def farthest_indices(
    xy: np.ndarray, k: int, seed: int = 0, *, spacing=None
) -> np.ndarray:
    """Gonzalez farthest-point subset in input order at ties.

    With ``spacing=(dx, dy)``, ``xy`` gives column and row indices.
    Apply the physical widths to differences of indices so rounding
    individual cell centres cannot break a tie.
    """
    xy = np.asarray(xy, dtype=float)
    if xy.shape[1:] != (2,) or not np.isfinite(xy).all():
        msg = "xy must be a finite (n, 2) array"
        raise ValueError(msg)
    n = xy.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    k = min(int(k), n)
    if k < 1:
        msg = "k must be >= 1"
        raise ValueError(msg)
    if spacing is not None:
        spacing = np.asarray(spacing, dtype=float)
        if (
            spacing.shape != (2,)
            or not np.isfinite(spacing).all()
            or (spacing <= 0).any()
        ):
            msg = "spacing must contain two positive finite widths"
            raise ValueError(msg)
    # A common power of two keeps opposite finite coordinates subtractable.
    if np.max(np.abs(xy)) > np.finfo(float).max / 4:
        xy = xy * 0.25
    rng = np.random.default_rng(seed)
    pick = [int(rng.integers(n))]
    nearest = np.full(n, np.inf)
    for _ in range(1, k):
        delta = xy - xy[pick[-1]]
        if spacing is not None:
            delta *= spacing
        np.minimum(nearest, blue_norm2_rows(delta), out=nearest)
        nearest[pick[-1]] = -np.inf
        pick.append(int(np.argmax(nearest)))
    return np.asarray(pick, dtype=int)
