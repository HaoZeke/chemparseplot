# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""Read a three-image ORCA property table through the installed Python interface."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from chemparseplot.parse.orca.neb import parse_orca_neb
from chemparseplot.plot.neb import plot_orca_neb_energy_profile


def image(distance, energy, derivative):
    """Two H atoms in Bohr with equal and opposite derivatives in Hartree/Bohr."""
    atoms = [["H", -distance / 2, 0.0, 0.0], ["H", distance / 2, 0.0, 0.0]]
    return {
        "geometry": {"coordinates": {"cartesians": atoms}},
        "single_point_data": {"finalenergy": energy},
        "nuclear_gradient": [
            {"grad": [[-derivative], [0.0], [0.0], [derivative], [0.0], [0.0]]}
        ],
    }


def check(path):
    """Check signs, units, image counts and the absence of an endpoint force."""
    records = [
        image(1.0, -1.0, 0.02),
        image(2.0, -0.99, 0.0),
        image(3.0, -1.0, -0.02),
    ]
    table = {
        "calculation_status": {"version": "7.0.0"},
        "geometries": records,
    }
    source = path / "band.property.json"
    source.write_text(json.dumps(table))
    band = parse_orca_neb("band", path, backend="opi")
    ev = 27.211386245988
    angstrom = 0.52917721067
    np.testing.assert_allclose(band.energies, [-ev, -0.99 * ev, -ev])
    np.testing.assert_allclose(band.barrier_forward, 0.01 * ev)
    np.testing.assert_allclose(band.rmsd_r, [0.0, angstrom / 2, angstrom])
    np.testing.assert_allclose(band.rmsd_p, [angstrom, angstrom / 2, 0.0])
    np.testing.assert_allclose(
        band.forces[0][:, 0], np.array([0.02, -0.02]) * ev / angstrom
    )
    work = band.grad_r * np.gradient(band.rmsd_r) + band.grad_p * np.gradient(band.rmsd_p)
    np.testing.assert_allclose(work, np.array([0.02, 0.0, -0.02]) * ev)
    plot_orca_neb_energy_profile(band, path / "profile.png", energy_unit="hartree")

    from PIL import Image

    with Image.open(path / "profile.png") as profile:
        # A barrier label in data units can expand the page by orders of magnitude.
        assert 0.7 < profile.width / profile.height < 1.3

    del records[-1]["nuclear_gradient"]
    source.write_text(json.dumps(table))
    incomplete = parse_orca_neb("band", path, backend="opi")
    if incomplete.forces[-1] is not None or incomplete.grad_r is not None:
        msg = "An absent gradient must not become a zero-force measurement"
        raise ValueError(msg)
    np.testing.assert_allclose(incomplete.energies, band.energies)


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        check(Path(directory))
