# SPDX-License-Identifier: MIT
"""Check GPRidge gradient projection with the published readcon-ops implementation."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from ase import Atoms

from chemparseplot.parse.eon.neb_history import native_rmsd, observation_landscape
from chemparseplot.parse.trajectory.band_h5 import Observations


def distance(xyz, reference):
    """Minimum squared error from the singular values of the cross-covariance."""
    left = xyz - xyz.mean(axis=0)
    right = reference - reference.mean(axis=0)
    matrix = left.T @ right
    values = np.linalg.svd(matrix, compute_uv=False)
    values[-1] *= np.sign(np.linalg.det(matrix))
    error = np.sum(left**2 + right**2) - 2 * values.sum()
    return np.sqrt(error / len(left))


def check_gradients():
    """Recover two known slopes from finite differences in Cartesian coordinates."""
    a = Atoms("COFH", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.4]])
    b = a.copy()
    b.positions[1:, :] += [[0.4, 0, 0.1], [0.2, 0.5, 0], [0, -0.3, 0.6]]
    band = SimpleNamespace(atoms=[a, b], energy=np.array([-3.0, -2.0]))
    site = 0.6 * a.positions + 0.4 * b.positions
    site[0] += [0.1, 0.2, 0.3]

    def energy(xyz):
        return -3.0 + 2.25 * distance(xyz, a.positions) - 1.6 * distance(xyz, b.positions)

    gradient = np.empty_like(site)
    for index in np.ndindex(site.shape):
        h = np.zeros_like(site)
        h[index] = 1e-5
        gradient[index] = (energy(site + h) - energy(site - h)) / 2e-5

    rotation = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    data = Observations(
        np.stack([site, site @ rotation + [3, 7, -4], a.positions]),
        np.array([energy(site), energy(site), np.nan]),
        np.stack([gradient, gradient @ rotation, gradient]),
        a.numbers,
    )
    plane = observation_landscape(data, band)
    expected = [
        distance(site, a.positions),
        distance(site, b.positions),
        2.25,
        -1.6,
        energy(site) + 3.0,
        -1,
    ]
    np.testing.assert_allclose(plane.to_numpy(), [expected, expected], atol=2e-8, rtol=0)
    with np.testing.assert_raises_regex(ValueError, "atom order"):
        observation_landscape(replace(data, atomic_numbers=b.numbers[::-1]), band)
    with np.testing.assert_raises_regex(ValueError, "finite gradient"):
        observation_landscape(
            replace(data, gradients=np.full_like(data.gradients, np.nan)), band
        )
    print("Cartesian finite differences and a rigid rotation recover 2.25 and -1.60 eV/A")


def check_periodicity():
    """A plain XYZ overlay can straddle the cell edge of an endpoint."""
    end = Atoms("CO", positions=[[0.2, 0, 0], [9.6, 0, 0]], cell=[10] * 3, pbc=[1, 1, 0])
    xyz = Atoms("CO", positions=[[0.2, 0, 0], [-0.4, 0, 0]])
    upper = xyz.copy()
    upper.positions[1, 2] += 10
    forward = native_rmsd([xyz, upper], (end, end))
    reverse = native_rmsd([end], (xyz, upper))
    np.testing.assert_allclose(forward, [[0, 5], [0, 5]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(reverse, [[0], [5]], atol=1e-12, rtol=0)
    obs = Observations(
        xyz.positions[None], np.array([-1.0]), np.zeros((1, 2, 3)), cell=np.eye(3)
    )
    band = SimpleNamespace(atoms=[end, end], energy=np.array([-1.0, -1.0]))
    with np.testing.assert_raises_regex(ValueError, "cell differs"):
        observation_landscape(obs, band)
    print("Both input orders wrap across x and preserve the open z displacement")


if __name__ == "__main__":
    check_gradients()
    check_periodicity()
