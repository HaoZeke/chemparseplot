# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""gprn band.h5 opens beside the ChemGP reader, and does not replace it."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from chemparseplot.parse.trajectory.gprn import (
    gprn_history_to_profile_dats,
    gprn_result_to_profile_dat,
    is_gprn_band,
    load_gprn_history,
    load_gprn_result,
)
from chemparseplot.parse.trajectory.hdf5 import load_neb_result
from chemparseplot.parse.trajectory.neb import extract_profile_data


def _write_image(group, index, positions, energy, gradient):
    image = group.create_group(str(index))
    image.create_dataset("positions", data=np.asarray(positions, dtype=float))
    image.create_dataset("energy", data=np.array([energy], dtype=float))
    image.create_dataset("gradient", data=np.asarray(gradient, dtype=float))


def _gprn_file(path: Path, *, trace: bool) -> None:
    # Three colinear images. The middle one sits uphill, so the tangent
    # points forward and the stored gradient is purely +x.
    positions = [
        np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0, 2.0, 0.0, 0.0]),
        np.array([2.0, 0.0, 0.0, 3.0, 0.0, 0.0]),
    ]
    energies = [0.0, 1.0, 0.2]
    gradients = [
        np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([0.25, 0.0, 0.0, 0.0, 0.0, 0.0]),
        np.array([-0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ]
    with h5py.File(path, "w") as handle:
        converged = handle.create_group("converged")
        for index, (xyz, energy, gradient) in enumerate(
            zip(positions, energies, gradients, strict=True)
        ):
            _write_image(converged, index, xyz, energy, gradient)
        summary = handle.create_group("summary")
        summary.create_dataset("converged", data=np.array([1.0]))
        if trace:
            outer = handle.create_group("trace").create_group("3")
            outer.create_dataset("energies", data=np.asarray(energies) + 0.5)
            geometry = outer.create_group("global_gp")
            stacked = np.vstack(positions)
            geometry.create_dataset("n_images", data=np.array([3.0]))
            geometry.create_dataset("dof", data=np.array([6.0]))
            geometry.create_dataset("positions", data=stacked.reshape(-1))
            geometry.create_dataset(
                "gradients", data=np.vstack(gradients).reshape(-1)
            )


def test_gprn_profile_matches_the_library_tangent(tmp_path: Path):
    path = tmp_path / "band.h5"
    _gprn_file(path, trace=False)
    assert is_gprn_band(path)
    result = load_gprn_result(path)
    assert result.metadata["source"] == "gprn"
    assert result.metadata["converged"] is True
    profile = gprn_result_to_profile_dat(path)
    assert profile.shape == (5, 3)
    np.testing.assert_allclose(profile[1], [0.0, np.sqrt(2.0), 2.0 * np.sqrt(2.0)])
    np.testing.assert_allclose(profile[2], [0.0, 1.0, 0.2])
    # Endpoints stay zero. The interior force is -gradient · forward tangent.
    assert profile[3, 0] == 0.0
    assert profile[3, 2] == 0.0
    assert profile[3, 1] < 0.0
    with pytest.raises(ValueError, match="no gprn trace"):
        gprn_history_to_profile_dats(path)
    assert load_gprn_history(path) == []


def test_trace_is_optional_history(tmp_path: Path):
    path = tmp_path / "band.h5"
    _gprn_file(path, trace=True)
    steps = gprn_history_to_profile_dats(path)
    assert len(steps) == 1
    np.testing.assert_allclose(steps[0][2], [0.5, 1.5, 0.7])
    assert steps[0][3, 0] == 0.0


def test_chemgp_file_is_not_a_gprn_band(tmp_path: Path):
    path = tmp_path / "neb_result.h5"
    images = np.zeros((2, 3))
    energies = np.zeros(2)
    zeros = np.zeros((2, 3))
    with h5py.File(path, "w") as handle:
        group = handle.create_group("path")
        group.create_dataset("images", data=images)
        group.create_dataset("energies", data=energies)
        group.create_dataset("gradients", data=zeros)
        group.create_dataset("f_para", data=energies)
        group.create_dataset("rxn_coord", data=energies)
        handle.create_group("metadata")
    assert is_gprn_band(path) is False
    with pytest.raises(ValueError, match="ChemGP"):
        load_gprn_result(path)
    loaded = load_neb_result(path)
    assert loaded.path.images.shape == (2, 3)


def test_profile_matches_extract_profile_data(tmp_path: Path):
    path = tmp_path / "band.h5"
    _gprn_file(path, trace=False)
    result = load_gprn_result(path)
    frames = []
    from ase import Atoms
    from ase.calculators.singlepoint import SinglePointCalculator

    for image, energy, gradient in zip(
        result.path.images, result.path.energies, result.path.gradients, strict=True
    ):
        xyz = image.reshape(-1, 3)
        atoms = Atoms(numbers=np.ones(len(xyz), dtype=int), positions=xyz)
        atoms.calc = SinglePointCalculator(
            atoms, energy=float(energy), forces=(-gradient).reshape(-1, 3)
        )
        frames.append(atoms)
    _index, distance, energy, parallel = extract_profile_data(frames)
    np.testing.assert_allclose(distance, result.path.rxn_coord)
    np.testing.assert_allclose(parallel, result.path.f_para)
