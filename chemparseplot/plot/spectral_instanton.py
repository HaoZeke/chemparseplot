"""Plot energy along the imaginary-time orbit grid."""

from __future__ import annotations

import numpy as np

from chemparseplot.units import energy_label


def plot_orbit_energy(ax, phase, energy, reference, **kwargs):
    r"""Plot the measured energy above a reference in its declared unit.

    Phase is the imaginary time as a fraction τ/β of the full period, on any
    increasing grid between 0 and 1. A half orbit ends at 1/2. Energy and
    reference are quantities with convertible energy units, and the curve is
    drawn in the unit of ``energy``.
    """
    phase = np.asarray(phase, dtype=float)
    unit = energy_label(energy)
    values = np.asarray((energy - reference).to(energy.units).magnitude, dtype=float)
    if (
        phase.ndim != 1
        or phase.shape != values.shape
        or not (np.diff(phase) > 0).all()
        or not ((phase >= 0) & (phase <= 1)).all()
    ):
        msg = (
            "the imaginary time needs one increasing value between 0 and 1 "
            "for every energy"
        )
        raise ValueError(msg)
    if not np.isfinite(values).all():
        msg = "orbit energies must be finite"
        raise ValueError(msg)
    (line,) = ax.plot(phase, values, **kwargs)
    ax.set_xlabel(r"Fractional imaginary time $\tau/\beta$")
    ax.set_ylabel(f"Energy relative to reference ({unit})")
    return line
