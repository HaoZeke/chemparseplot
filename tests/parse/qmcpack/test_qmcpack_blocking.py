# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Flyvbjerg-Petersen blocking against series with a known answer.

An AR(1) series ``x[t] = phi x[t-1] + e[t]`` with unit-variance noise has
variance ``1 / (1 - phi**2)`` and statistical inefficiency
``g = (1 + phi) / (1 - phi)``, so the variance of the mean of ``n`` samples
is ``g / (n (1 - phi**2))`` for ``n`` much larger than ``g``.
"""

from pathlib import Path

import numpy as np
import pytest

from chemparseplot.parse.qmcpack import parse_scalar_dat, reblock

pytestmark = pytest.mark.pure

FIX = Path(__file__).parent.parent.parent / "fixtures" / "qmcpack"


def ar1(phi, n, seed):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


@pytest.mark.parametrize("phi", [0.5, 0.9])
def test_ar1_error_and_autocorrelation_time(phi):
    n = 2**17
    g = (1 + phi) / (1 - phi)
    true_error = np.sqrt(g / (n * (1 - phi**2)))
    r = reblock(ar1(phi, n, seed=20260811))
    assert r.converged
    assert r.n == n
    assert r.error == pytest.approx(true_error, rel=0.15)
    assert r.statistical_inefficiency == pytest.approx(g, rel=0.3)
    assert r.tau_int == pytest.approx(g / 2, rel=0.3)
    assert r.n_effective == pytest.approx(n / g, rel=0.3)
    # the naive error misses the correlation by sqrt(g)
    assert r.errors[0] == pytest.approx(true_error / np.sqrt(g), rel=0.05)
    assert r.block_size > g
    assert abs(r.mean) < 5 * true_error


def test_ar1_mean_error_covers_the_spread_of_independent_means():
    phi, n = 0.8, 2**13
    means, errors = [], []
    for seed in range(200):
        r = reblock(ar1(phi, n, seed))
        means.append(r.mean)
        errors.append(r.error)
    spread = np.std(means, ddof=1)
    assert np.mean(errors) == pytest.approx(spread, rel=0.15)


def test_white_noise_plateaus_at_once():
    n = 2**14
    x = np.random.default_rng(7).standard_normal(n)
    r = reblock(x)
    assert r.converged
    assert r.error == pytest.approx(1 / np.sqrt(n), rel=0.1)
    assert r.statistical_inefficiency == pytest.approx(1.0, rel=0.25)
    assert r.tau_int == pytest.approx(0.5, rel=0.25)


def test_levels_halve_and_carry_their_own_uncertainty():
    r = reblock(np.random.default_rng(1).standard_normal(1000), min_blocks=16)
    assert r.block_sizes.tolist() == [1, 2, 4, 8, 16, 32]
    assert r.n_blocks.tolist() == [1000, 500, 250, 125, 62, 31]
    np.testing.assert_allclose(r.error_errors, r.errors / np.sqrt(2 * (r.n_blocks - 1)))
    x = np.arange(8.0)
    two = reblock(x, min_blocks=2)
    # level 1 holds the block means 0.5, 2.5, 4.5, 6.5
    assert two.errors[1] == pytest.approx(np.sqrt(np.var([0.5, 2.5, 4.5, 6.5]) / 3))


def test_a_series_shorter_than_its_correlation_time_is_not_converged():
    r = reblock(ar1(0.999, 2**10, seed=3))
    assert not r.converged
    assert r.level == len(r.errors) - 1
    assert r.error == r.errors[-1]


def test_a_constant_series_has_zero_error():
    r = reblock(np.full(64, -10.5))
    assert r.mean == -10.5
    assert r.error == 0.0
    assert r.converged


def test_real_scalar_dat_blocks():
    s = parse_scalar_dat(FIX / "dmc.s001.scalar.dat")
    r = reblock(s.energy, min_blocks=4)
    assert r.n == 16
    assert r.mean == pytest.approx(s.energy.mean())
    assert r.block_sizes.tolist() == [1, 2, 4]
    assert r.errors[0] == pytest.approx(np.std(s.energy) / np.sqrt(15))
    assert 0 < r.error < 0.01


@pytest.mark.parametrize(
    ("values", "kwargs", "match"),
    [
        (np.zeros((4, 4)), {}, "one-dimensional"),
        (np.zeros(8), {}, "at least min_blocks=16"),
        (np.zeros(8), {"min_blocks": 1}, "min_blocks must be at least 2"),
        ([0.0, np.nan] * 16, {}, "non-finite"),
    ],
)
def test_bad_input_is_refused(values, kwargs, match):
    with pytest.raises(ValueError, match=match):
        reblock(values, **kwargs)
