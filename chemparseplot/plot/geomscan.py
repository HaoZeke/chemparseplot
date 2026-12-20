import matplotlib.pyplot as plt
import numpy as np

from chemparseplot.plot.structs import (
    AxisUnits,
    BasePlotter,
    EnergyPath,
    axis_label,
    to_magnitude,
)


def plot_energy_paths(
    energy_paths: list[EnergyPath],
    units: AxisUnits,
    colormap_fraction: float = 1.0,
    plotter: BasePlotter | None = None,
) -> BasePlotter:
    """Plot multiple energy paths with colormap-indexed colors.

    ```{versionadded} 0.0.3
    ```
    """
    from rgpycrumbs.interpolation import spline_interp

    if plotter is None:
        plotter = BasePlotter()
    for key in ("distance", "energy"):
        if key not in units:
            msg = f"units must include {key!r}"
            raise ValueError(msg)
    n_paths = len(energy_paths)
    if n_paths == 0:
        plotter.ax.set_xlabel(axis_label("Distance", units["distance"]))
        plotter.ax.set_ylabel(axis_label("Energy", units["energy"]))
        return plotter

    scale = float(colormap_fraction)
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    norm = plt.Normalize(0, max(n_paths - 1, 1))
    for idx, path in enumerate(energy_paths):
        distance_values = np.asarray(
            to_magnitude(path.distance, units["distance"]), dtype=float
        )
        energy_values = np.asarray(
            to_magnitude(path.energy, units["energy"]), dtype=float
        )
        color = plotter.colormap(float(norm(idx)) * min(scale, 1.0))
        finite = np.isfinite(distance_values) & np.isfinite(energy_values)
        xs, ys = distance_values[finite], energy_values[finite]
        uniq = np.unique(xs, return_index=True)[1] if xs.size else np.array([])
        if uniq.size >= 2:  # noqa: PLR2004
            fine_x, fine_y = spline_interp(xs[uniq], ys[uniq])
            plotter.ax.plot(fine_x, fine_y, color=color, label=path.label)
        elif path.label:
            plotter.ax.plot([], [], color=color, label=path.label)
        plotter.ax.plot(
            distance_values, energy_values, linestyle="", marker="o", color=color
        )

    plotter.ax.set_xlabel(axis_label("Distance", units["distance"]))
    plotter.ax.set_ylabel(axis_label("Energy", units["energy"]))
    plotter.ax.legend()
    plotter.ax.minorticks_on()
    plotter.ax.set_facecolor("gray")
    sm = plt.cm.ScalarMappable(cmap=plotter.colormap, norm=norm)
    sm.set_array([])
    cbar = plotter.fig.colorbar(sm, ax=plotter.ax)
    cbar.set_label("Path Index")

    return plotter
