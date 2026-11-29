# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

"""Error of the mean of a correlated series by blocking.

The blocking (reblocking) transformation of Flyvbjerg and Petersen, J. Chem.
Phys. 91, 461 (1989): average neighbouring pairs, halve the series, and
estimate the standard error of the mean at each level as if the blocks were
independent. The estimate rises with the block size while blocks are still
correlated and levels off once they are not. The plateau is the error of the
mean.

```{versionadded} 1.15.0
```
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["BlockingResult", "reblock"]

_MIN_SAMPLES = 2


@dataclass
class BlockingResult:
    """Blocking analysis of one series.

    ``block_sizes``, ``errors``, ``error_errors`` and ``n_blocks`` hold one
    entry per level: the block length in samples, the standard error of the
    mean with blocks taken as independent, the standard deviation of that
    estimate, and the number of blocks.
    """

    mean: float
    error: float
    n: int
    level: int
    converged: bool
    block_sizes: np.ndarray
    errors: np.ndarray
    error_errors: np.ndarray
    n_blocks: np.ndarray

    @property
    def block_size(self) -> int:
        """Block length in samples at the chosen level."""
        return int(self.block_sizes[self.level])

    @property
    def statistical_inefficiency(self) -> float:
        """``g = 1 + 2 sum_t rho(t)``: samples per independent sample.

        The squared ratio of the plateau error to the error with no blocking.
        """
        return float((self.error / self.errors[0]) ** 2)

    @property
    def tau_int(self) -> float:
        """Integrated autocorrelation time ``g / 2`` in samples.

        An uncorrelated series gives 0.5.
        """
        return 0.5 * self.statistical_inefficiency

    @property
    def n_effective(self) -> float:
        """Number of independent samples, ``n / g``."""
        return self.n / self.statistical_inefficiency


def reblock(values, *, min_blocks: int = 16) -> BlockingResult:
    """Mean of a correlated series and its error by Flyvbjerg-Petersen blocking.

    At level ``k`` the series is averaged in blocks of ``2**k`` samples (an
    odd sample at the end of a level is dropped) and the standard error is
    ``sqrt(c0 / (n_k - 1))`` with ``c0`` the biased variance of the ``n_k``
    block means; its own standard deviation is ``error / sqrt(2 (n_k - 1))``.

    The plateau is the first level whose error plus one standard deviation
    reaches the error less one standard deviation of every later level. When
    no level does, the last one is returned and ``converged`` is False: the
    series is shorter than a few correlation times and the error is a lower
    bound.

    The samples carry equal weight. For a ``scalar.dat`` whose
    ``BlockWeight`` varies between blocks this is an approximation.

    Parameters
    ----------
    values
        One-dimensional series, equilibration already removed.
    min_blocks
        Levels with fewer blocks are not used. At least 2.

    Returns
    -------
    BlockingResult

    Raises
    ------
    ValueError
        When the series is not one-dimensional, holds a non-finite value or
        has fewer than ``min_blocks`` samples.
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        msg = f"reblock takes a one-dimensional series, got shape {x.shape}"
        raise ValueError(msg)
    if min_blocks < _MIN_SAMPLES:
        msg = f"min_blocks must be at least {_MIN_SAMPLES}, got {min_blocks}"
        raise ValueError(msg)
    if x.size < min_blocks:
        msg = f"reblock needs at least min_blocks={min_blocks} samples, got {x.size}"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        msg = "reblock got a non-finite value; cut or mask the series first"
        raise ValueError(msg)

    sizes, errs, derrs, counts = [], [], [], []
    cur, size = x, 1
    while cur.size >= min_blocks:
        n = cur.size
        err = float(np.sqrt(cur.var() / (n - 1)))
        sizes.append(size)
        errs.append(err)
        derrs.append(err / np.sqrt(2.0 * (n - 1)))
        counts.append(n)
        half = n // 2
        cur = 0.5 * (cur[0 : 2 * half : 2] + cur[1 : 2 * half : 2])
        size *= 2
    errors = np.asarray(errs)
    error_errors = np.asarray(derrs)

    level, converged = len(errors) - 1, False
    lower = errors - error_errors
    # The last level has no later level to agree with, so it is never a plateau.
    for k in range(len(errors) - 1):
        if errors[k] + error_errors[k] >= lower[k:].max():
            level, converged = k, True
            break
    return BlockingResult(
        mean=float(x.mean()),
        error=float(errors[level]),
        n=int(x.size),
        level=level,
        converged=converged,
        block_sizes=np.asarray(sizes, dtype=np.int64),
        errors=errors,
        error_errors=error_errors,
        n_blocks=np.asarray(counts, dtype=np.int64),
    )
