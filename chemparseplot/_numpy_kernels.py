# SPDX-License-Identifier: MIT
"""NumPy versions of the ``rgsafemath`` kernels this package calls.

:mod:`chemparseplot._numerics` loads them when the compiled library cannot be
imported. Names, argument shapes, errors and special values are those of the
compiled kernels. ``tests/test_numerics_fallback.py`` holds both to the same
rounding bounds.
"""

import math
from fractions import Fraction

import numpy as np
from numpy.typing import ArrayLike


def blue_norm2_rows(x: ArrayLike) -> np.ndarray:
    """Euclidean norm along the last axis.

    Each row is scaled by the power of two of its largest entry, so no square
    overflows or underflows (Blue, ACM Trans. Math. Softw. 4, 15 (1978),
    doi:10.1145/355769.355771).
    """
    rows = np.asarray(x, dtype=float)
    if rows.ndim == 0:
        msg = "expected an array with a component axis"
        raise ValueError(msg)
    if rows.shape[-1] == 0:
        return np.zeros(rows.shape[:-1])
    with np.errstate(all="ignore"):
        largest = np.abs(rows).max(axis=-1)
        power = np.frexp(largest)[1]
        scaled = np.ldexp(rows, -power[..., None])
        norms = np.ldexp(np.sqrt(np.square(scaled).sum(axis=-1)), power)
    return np.where(np.isfinite(largest), norms, largest)


def blue_norm2(x: ArrayLike) -> float:
    """Euclidean norm of all entries."""
    return float(blue_norm2_rows(np.asarray(x, dtype=float).reshape(1, -1))[0])


def _paired(x: ArrayLike, y: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    a, b = (np.asarray(v, dtype=float).ravel() for v in (x, y))
    if a.size != b.size:
        msg = f"x and y must have the same number of elements, got {a.size} and {b.size}"
        raise ValueError(msg)
    return a, b


def _halves(significand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two parts of at most 26 bits that add up to the 53-bit significand."""
    high = np.rint(significand * 2.0**26) / 2.0**26
    return high, significand - high


def dot2(x: ArrayLike, y: ArrayLike) -> float:
    """Dot product without rounding error in the products or their sum.

    Splitting each significand into halves of 26 bits makes the four partial
    products exact (Dekker, Numer. Math. 18, 224 (1971),
    doi:10.1007/BF01397083). The compiled kernel is the Dot2 of Ogita, Rump
    and Oishi (SIAM J. Sci. Comput. 26, 1955 (2005), doi:10.1137/030601818),
    whose result is as good as one computed in twice the precision.
    An infinite term keeps its sign. Opposite infinities and zero times
    infinity give NaN. Finite products may cancel even when they overflow.
    """
    a, b = _paired(x, y)
    exceptional = ~(np.isfinite(a) & np.isfinite(b))
    if exceptional.any():
        with np.errstate(invalid="ignore"):
            return float((a[exceptional] * b[exceptional]).sum())
    (mantissa_a, power_a), (mantissa_b, power_b) = np.frexp(a), np.frexp(b)
    with np.errstate(all="ignore"):
        products = [
            np.ldexp(left * right, power_a + power_b)
            for left in _halves(mantissa_a)
            for right in _halves(mantissa_b)
        ]
    total = repro_sum(np.concatenate(products))
    if math.isfinite(total):
        return total

    # A partial product exceeded the range. Sum before rounding to binary64.
    exact = sum(
        Fraction(x_i) * Fraction(y_i)
        for x_i, y_i in zip(a.tolist(), b.tolist(), strict=True)
    )
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf


def angle_rad(x: ArrayLike, y: ArrayLike) -> float:
    """Angle between two vectors, accurate near zero and near pi.

    ``2 atan2(|u - v|, |u + v|)`` for unit vectors ``u`` and ``v`` (Kahan 2006,
    https://people.eecs.berkeley.edu/~wkahan/Mindless.pdf, section 12). The
    arccosine of a dot product loses half the digits at both ends.
    """
    units = []
    for vector in _paired(x, y):
        largest = np.abs(vector).max(initial=0.0)
        if not 0 < largest < math.inf:
            return math.nan
        scaled = np.ldexp(vector, -np.frexp(largest)[1])
        units.append(scaled / blue_norm2(scaled))
    u, v = units
    return 2 * math.atan2(blue_norm2(u - v), blue_norm2(u + v))


def repro_sum(xs: ArrayLike) -> float:
    """Correctly rounded sum, which no reordering of the terms can change."""
    terms = np.asarray(xs, dtype=float).ravel()
    special = terms[~np.isfinite(terms)]
    if special.size:
        with np.errstate(invalid="ignore"):
            return float(special.sum())
    try:
        return math.fsum(terms)
    except OverflowError:  # A partial sum left the range. The total may not.
        total = sum(map(Fraction, terms.tolist()))
    try:
        return float(total)
    except OverflowError:
        return math.inf if total > 0 else -math.inf


def exp_certified(x: float) -> float:
    """Exponential ``exp(x)`` with IEEE 754 overflow and special values."""
    with np.errstate(all="ignore"):
        return float(np.exp(float(x)))


def exp_certified_slice(xs: ArrayLike, *, out: np.ndarray | None = None) -> np.ndarray:
    """Elementwise ``exp_certified`` preserving array shape."""
    arr = np.asarray(xs, dtype=float)
    with np.errstate(all="ignore"):
        return np.exp(arr, out=out)


def ln_certified(x: float) -> float:
    """Natural logarithm ``ln(x)`` with IEEE 754 special values."""
    with np.errstate(all="ignore"):
        return float(np.log(float(x)))


def ln_certified_slice(xs: ArrayLike, *, out: np.ndarray | None = None) -> np.ndarray:
    """Elementwise ``ln_certified`` preserving array shape."""
    arr = np.asarray(xs, dtype=float)
    with np.errstate(all="ignore"):
        return np.log(arr, out=out)


def sigmoid_slice(xs: ArrayLike, *, out: np.ndarray | None = None) -> np.ndarray:
    """Overflow-safe ``1 / (1 + exp(-x))`` preserving shape and float32 dtype."""
    raw = np.asarray(xs)
    dtype = np.float32 if raw.dtype == np.float32 else np.float64
    arr = np.asarray(raw, dtype=dtype)
    with np.errstate(all="ignore"):
        pos = arr >= 0
        pos_x = np.where(pos, arr, dtype(0.0))
        neg_x = np.where(pos, dtype(0.0), arr)
        ex = np.exp(neg_x)
        res = np.where(
            pos, dtype(1.0) / (dtype(1.0) + np.exp(-pos_x)), ex / (dtype(1.0) + ex)
        )
        res = np.where(np.isnan(arr), dtype(np.nan), res).astype(dtype, copy=False)
    if out is not None:
        np.copyto(out, res)
        return out
    return res
