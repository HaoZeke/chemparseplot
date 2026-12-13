# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Path length, projected work and order in ORCA profiles."""

import numpy as np
import pytest

from chemparseplot.plot.neb import (
    _normalize_orca_neb_plot_payload,
    _orca_profile_coordinates,
)


def coordinates(**data):
    payload = _normalize_orca_neb_plot_payload(
        {"energies": [0.0, 0.4, 0.2], **data}, "eV"
    )
    return _orca_profile_coordinates(payload)


def test_measured_length_takes_precedence_over_endpoint_distance():
    x, force, label = coordinates(path_length=[0.0, 0.7, 3.0], rmsd_r=[0, 1, 0])
    np.testing.assert_array_equal(x, [0.0, 0.7, 3.0])
    assert force is None
    assert "Path length" in label


def test_projected_work_includes_both_components():
    x, force, label = coordinates(
        rmsd_r=[0, 1, 2], rmsd_p=[4, 2, 0], grad_r=[1, 2, 3], grad_p=[1, 1, 1]
    )
    np.testing.assert_array_equal(x, [0, 1, 2])
    np.testing.assert_array_equal(force, [1, 0, -1])
    assert "RMSD" in label


def test_turning_path_preserves_image_order():
    x, force, label = coordinates(rmsd_r=[0, 1, 0.8], rmsd_p=[2, 1, 0])
    np.testing.assert_array_equal(x, [0, 1, 2])
    assert force is None
    assert "index" in label


def test_short_coordinate_vector_cannot_hide_images():
    with pytest.raises(ValueError, match="one path_length"):
        coordinates(path_length=[0.0, 1.0])
