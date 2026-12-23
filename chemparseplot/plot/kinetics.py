"""Rate plots for temperature-dependent kinetics."""

import os
import tempfile

import numpy as np

_MIN_ENSEMBLE_FRAMES = 2


def plot_arrhenius(ax, temperature, log10_rate_per_second, **kwargs):
    """Plot base-ten log rates against inverse temperature on an existing axis.

    Temperature is a quantity convertible to kelvin. Passing log rates avoids
    exponentiating very small tunneling rates. They are pure numbers, taken from
    rates in inverse seconds, so a quantity that still has a unit is refused.
    Matplotlib style arguments are forwarded to the curve, including marker
    styles for reference measurements.
    """
    kelvin = np.asarray(temperature.to("kelvin").magnitude, dtype=float)
    if hasattr(log10_rate_per_second, "to"):
        log10_rate_per_second = log10_rate_per_second.to("").magnitude
    rates = np.asarray(log10_rate_per_second, dtype=float)
    if kelvin.ndim != 1 or kelvin.shape != rates.shape:
        msg = "temperatures and log rates must be matching one-dimensional arrays"
        raise ValueError(msg)
    if np.any(~np.isfinite(kelvin)) or np.any(kelvin <= 0):
        msg = "temperatures must be positive and finite"
        raise ValueError(msg)
    if not np.isfinite(rates).all():
        msg = "log rates must be finite"
        raise ValueError(msg)
    (curve,) = ax.plot(1000 / kelvin, rates, **kwargs)
    ax.set_xlabel(r"$1000\,\mathrm{K}/T$")
    ax.set_ylabel(r"$\log_{10}(k/\mathrm{s}^{-1})$")
    return curve


def render_path_ensemble(
    frames, *, reference=None, canvas_size=700, config="paton", opacity=0.45, color=None
):
    """Render structures along a path as one overlaid xyzrender image.

    ``frames`` is a sequence of ASE ``Atoms`` with the same atom order, such
    as the replicas of a tunnelling path. The first frame is drawn opaque
    and sets the orientation. The others are aligned to it and drawn with
    ``opacity``, coloured along the sequence unless ``color`` is given.

    Pass an equilibrium structure as ``reference`` to draw it opaque and all
    path frames translucent in their shared Cartesian coordinate system.
    Structures must use the same atom ordering.

    Returns an RGBA array with a transparent background.
    """
    # matplotlib, ase and neb (scipy) are optional; plot_arrhenius must import
    # without them.
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from ase.io import write  # noqa: PLC0415

    from chemparseplot.plot.neb import _import_xyzrender  # noqa: PLC0415

    frames = list(frames)
    if reference is not None:
        frames.insert(0, reference)
    if len(frames) < _MIN_ENSEMBLE_FRAMES:
        msg = "a path ensemble needs at least two frames"
        raise ValueError(msg)
    symbols = frames[0].get_chemical_symbols()
    if any(frame.get_chemical_symbols() != symbols for frame in frames[1:]):
        msg = "path frames and reference must have matching atom identities in order"
        raise ValueError(msg)
    xr = _import_xyzrender()
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, "path.xyz")
        image = os.path.join(folder, "path.png")
        write(source, frames, format="xyz")
        options = {"ensemble_opacity": opacity, "auto_align": reference is None}
        if color is not None:
            options["ensemble_color"] = color
        molecule = xr.load(source, ensemble=True, reference_frame=0, **options)
        xr.render(
            molecule,
            config=config,
            canvas_size=canvas_size,
            hy=True,
            transparent=True,
            output=image,
        )
        return plt.imread(image)


def add_image_inset(ax, image, bounds, title=None):
    """Place an RGBA image in an inset of ``ax`` at ``bounds`` (axes fractions)."""
    inset = ax.inset_axes(bounds)
    inset.imshow(image)
    inset.axis("off")
    if title:
        inset.set_title(title, fontsize="small")
    return inset
