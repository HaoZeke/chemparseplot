"""Contracts used by the eOn and Sella reproduction scripts."""

import importlib
import sys
from unittest.mock import Mock, patch

import numpy as np
import pytest
import rgpycrumbs.geom
from ase import Atoms
from ase.data import covalent_radii

from chemparseplot.analyze.dist import analyze_structure
from chemparseplot.analyze.use_ira import calculate_rmsd, is_ira_pair
from chemparseplot.plot._aids import spline_interp


def test_fragment_distances_and_closest_pair():
    atoms = Atoms("H2He", positions=[[0, 0, 0], [0.6, 0, 0], [4, 0, 0]])
    distances, bonds, fragments, centroids, closest = analyze_structure(atoms, 1.1)
    np.testing.assert_allclose(distances, [[0, 0.6, 4], [0.6, 0, 3.4], [4, 3.4, 0]])
    np.testing.assert_array_equal(bonds, [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    assert fragments == [[0, 1], [2]]
    np.testing.assert_allclose(centroids, [[0, 3.7], [3.7, 0]])
    ((distance, left, right, radii, corrected),) = closest
    assert (left, right) == ("H", "He")
    assert distance == pytest.approx(3.4)
    assert radii == pytest.approx(covalent_radii[1] + covalent_radii[2])
    assert corrected == pytest.approx(3.4 - 1.1 * radii)


def test_archived_spline_grid_and_degree():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    grid, values = spline_interp(x, x**3)
    np.testing.assert_allclose(grid, np.linspace(0, 3, 100))
    np.testing.assert_allclose(values, grid**3, atol=1e-13)
    grid, values = spline_interp(x, x**2, num=7, knots=1)
    np.testing.assert_allclose(grid, np.linspace(0, 3, 7))
    np.testing.assert_allclose(values, [0, 0.5, 1, 2.5, 4, 6.5, 9])


def test_ira_correspondence_and_strict_distance_cutoff():
    reference = Atoms("HOCN", positions=[[0, 0, 0], [1, 0, 0], [0, 2, 0], [0, 0, 3]])
    permutation = np.array([2, 0, 3, 1])
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    shift = np.array([2, -3, 1])
    mobile = reference[np.argsort(permutation)]
    mobile.positions = (mobile.positions - shift) @ rotation
    original = mobile.positions.copy()

    # Fix the native correspondence, then exercise the actual row-vector transform.
    bindings = Mock()
    match = bindings.IRA.return_value.match
    match.return_value = (rotation, shift, permutation, 0.2)
    with (
        patch.dict(sys.modules, {"ira_mod": bindings}),
        patch.object(rgpycrumbs.geom, "ira", None, create=True),
    ):
        sys.modules.pop("rgpycrumbs.geom.ira", None)
        importlib.import_module("rgpycrumbs.geom.ira")
        assert calculate_rmsd(reference, mobile, 10) == pytest.approx(0)
        assert match.call_args.args[-1] == 10
        np.testing.assert_array_equal(mobile.positions, original)
        mobile.positions[0, 0] += 0.2
        assert calculate_rmsd(reference, mobile) == pytest.approx(0.1)
        assert not is_ira_pair(reference, mobile, 0.2)
        assert is_ira_pair(reference, mobile, 0.21, k_factor=4)
        assert match.call_args.args[-1] == 4
        assert not is_ira_pair(reference, mobile[:-1])
