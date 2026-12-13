# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT
"""The public ORCA reader and plotter agree on the energy scale."""

import numpy as np
import pytest

from chemparseplot.parse.orca.neb import parse_orca_neb
from chemparseplot.plot.neb import plot_orca_neb_energy_profile

_BAND = """Iteration: 1
Images: Distance  (Bohr), Energy (Eh)
0 0 -12.000
1 1 -11.000
Iteration: 2
Images: Distance  (Bohr), Energy (Eh)
0 0.000 -1.2000D+01
1 2.715 -11.990
2 5.013 -12.005
Interp: Distance (Bohr), Energy (Eh)
0 0.0 -12.00
1 2.0 -11.75
"""


@pytest.mark.parametrize("backend", ["legacy", "auto"])
def test_profile_uses_measured_images_and_converts_hartree_once(tmp_path, backend):
    (tmp_path / "example.interp").write_text(_BAND)
    band = parse_orca_neb("example", tmp_path, backend=backend)
    assert band.n_images == 3
    assert band.converged is None
    assert band.orca_version == "unknown"
    assert band.source == "legacy_interp"
    assert band.forces is None
    assert band.grad_r is None and band.rmsd_r is None
    np.testing.assert_allclose(
        band.energies, np.array([-12, -11.99, -12.005]) * 27.211386245988
    )
    assert band.barrier_forward == pytest.approx(0.27211386246)
    assert band.barrier_reverse == pytest.approx(0.40817079369)
    output = tmp_path / "profile.svg"
    plot_orca_neb_energy_profile(band, output, energy_unit="hartree")
    assert output.read_text().startswith("<?xml")


@pytest.mark.parametrize("line", ["1 2.715", "1 2.715 nan", "1 2.715 +inf"])
def test_missing_energy_cannot_truncate_the_final_band(tmp_path, line):
    (tmp_path / "job.interp").write_text(_BAND.replace("1 2.715 -11.990", line))
    with pytest.raises(ValueError, match="iteration 2"):
        parse_orca_neb("job", tmp_path, backend="legacy")
