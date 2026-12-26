from __future__ import annotations

import io
import logging
import math
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from ase.io import write as ase_write
from matplotlib import tri
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import ArrowStyle
from matplotlib.ticker import MaxNLocator
from scipy import ndimage
from scipy.interpolate import (
    CubicHermiteSpline,
    PchipInterpolator,
    splev,
    splrep,
)
from scipy.signal import savgol_filter
from scipy.spatial import KDTree

from chemparseplot import please_cite
from chemparseplot._numerics import blue_norm2
from chemparseplot.parse.projection import (
    compute_projection_basis,
    inverse_sd_to_ab,
    project_to_sd,
)
from chemparseplot.parse.types import OrcaNebResult
from chemparseplot.plot.journal import (
    DEFAULT_JOURNAL,
    LINE_TYPES,
    apply_style,
    figure_style,
    journal_figure,
    label_hline,
    label_lines,
)
from chemparseplot.plot.palette import (
    RUHI_COLORS,
    RUHI_CYCLE,
    RUHI_SEQUENTIAL,
    contrast_limited,
)
from chemparseplot.plot.structs import (
    StructurePlacement,
    convert_energy,
    convert_energy_curvature,
    eigenvalue_axis_label,
    energy_axis_label,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.typing import ColorType
    from numpy.typing import ArrayLike

    from chemparseplot.plot.journal import JournalPreset

log = logging.getLogger(__name__)


# --- Data Structures ---
@dataclass(frozen=True, slots=True)
class InsetImagePos:
    """Position specification for an inset structure image.

    ```{versionadded} 0.1.0
    ```
    """

    x: float
    y: float
    rad: float


@dataclass
class SmoothingParams:
    """Parameters for Savitzky-Golay smoothing of NEB force profiles.

    ```{versionadded} 0.1.0
    ```
    """

    window_length: int = 5
    polyorder: int = 2


@dataclass(frozen=True, slots=True)
class _OrcaNebPlotPayload:
    """Normalized ORCA NEB plotting payload."""

    energies: np.ndarray
    n_images: int
    barrier_forward: float | None = None
    rmsd_r: np.ndarray | None = None
    rmsd_p: np.ndarray | None = None
    grad_r: np.ndarray | None = None
    grad_p: np.ndarray | None = None
    path_length: np.ndarray | None = None


MIN_PATH_LENGTH = 1e-6
STRIP_IMAGE_ZOOM_SCALE = 0.18
INSET_IMAGE_ZOOM_SCALE = 0.45

# --- Structure Rendering Helpers ---


def _crop_transparent_rgba(
    img_data: np.ndarray,
    alpha_threshold: float = 0.02,
    matte_threshold: float = 0.04,
) -> np.ndarray:
    """Crop transparent or matte-colored margins from an RGBA image."""

    if img_data.ndim != 3 or img_data.shape[2] < 4:
        return img_data

    alpha = img_data[..., 3]
    mask = alpha > alpha_threshold if np.any(alpha <= alpha_threshold) else None

    rgb = img_data[..., :3]
    corner_rgb = np.stack(
        [
            rgb[0, 0],
            rgb[0, -1],
            rgb[-1, 0],
            rgb[-1, -1],
        ]
    )
    matte_rgb = np.median(corner_rgb, axis=0)
    matte_distance = np.linalg.norm(rgb - matte_rgb, axis=2)
    matte_mask = matte_distance > matte_threshold
    mask = matte_mask if mask is None else (mask | matte_mask)

    if not np.any(mask):
        return img_data

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    pad = 2
    r0 = max(0, rows[0] - pad)
    r1 = min(img_data.shape[0], rows[-1] + pad + 1)
    c0 = max(0, cols[0] - pad)
    c1 = min(img_data.shape[1], cols[-1] + pad + 1)
    return img_data[r0:r1, c0:c1]


def _resize_rgba_image(img_data: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize an RGBA image to the requested pixel size."""

    src_h, src_w = img_data.shape[:2]
    if src_h == target_h and src_w == target_w:
        return img_data
    zoom_factors = (target_h / src_h, target_w / src_w, 1)
    resized = ndimage.zoom(img_data, zoom_factors, order=1)
    return np.clip(resized, 0.0, 1.0)


def _alpha_blit_rgba(canvas: np.ndarray, img_data: np.ndarray, x0: int, y0: int) -> None:
    """Composite an RGBA image onto a canvas at top-left pixel coordinates."""

    h, w = img_data.shape[:2]
    canvas_h, canvas_w = canvas.shape[:2]
    if x0 >= canvas_w or y0 >= canvas_h:
        return

    x1 = min(canvas_w, x0 + w)
    y1 = min(canvas_h, y0 + h)
    if x1 <= x0 or y1 <= y0:
        return

    src = img_data[: y1 - y0, : x1 - x0]
    dst = canvas[y0:y1, x0:x1]

    src_rgb = src[..., :3]
    src_alpha = src[..., 3:4]
    dst_rgb = dst[..., :3]
    dst_alpha = dst[..., 3:4]

    out_alpha = src_alpha + dst_alpha * (1.0 - src_alpha)
    safe_alpha = np.where(out_alpha > 1e-8, out_alpha, 1.0)
    out_rgb = (src_rgb * src_alpha + dst_rgb * dst_alpha * (1.0 - src_alpha)) / safe_alpha

    dst[..., :3] = np.where(out_alpha > 1e-8, out_rgb, 0.0)
    dst[..., 3:4] = out_alpha


def render_structure_to_image(atoms, zoom, rotation):  # noqa: ARG001
    """Renders an ASE Atoms object to a numpy RGBA image array.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure to render.
    zoom : float
        Zoom level (used by callers for OffsetImage scaling, not by ASE).
    rotation : str
        ASE rotation string, e.g. ``"0x,90y,0z"``.

    Returns
    -------
    numpy.ndarray
        RGBA image array with shape ``(H, W, 4)`` and float dtype.

    ```{versionadded} 0.1.0
    ```
    """
    buf = io.BytesIO()
    ase_write(buf, atoms, format="png", rotation=rotation, show_unit_cell=0, scale=100)
    buf.seek(0)
    img_data = plt.imread(buf)
    buf.close()
    return img_data


def _import_xyzrender():
    """Import xyzrender via ensure_import (AUTO_DEPS) or a normal import.

    Prefer the Python API over a PATH binary. Matches the suite lazy-dep model
    (rgpycrumbs ``ensure_import`` / ``RGPYCRUMBS_AUTO_DEPS``).
    """
    try:
        from rgpycrumbs.api import ensure_import

        return ensure_import("xyzrender")
    except ImportError:
        pass
    try:
        import xyzrender
    except ImportError as exc:
        msg = (
            "xyzrender is required for strip_renderer='xyzrender'. "
            "Install with: pip install 'xyzrender>=0.1.3' "
            "(or set RGPYCRUMBS_AUTO_DEPS=1 so ensure_import can stage it)"
        )
        raise RuntimeError(msg) from exc
    return xyzrender


def _check_xyzrender():
    """Verify xyzrender is importable (package or ensure_import cache).

    Raises
    ------
    RuntimeError
        If xyzrender cannot be imported, with install instructions.
    """
    _import_xyzrender()


def _apply_perspective_tilt(atoms, tilt_deg=8.0):
    """Apply a small off-axis rotation to reveal hidden atoms.

    Uses Rodrigues formula to rotate around an axis perpendicular to
    the viewing direction. This prevents atoms from occluding each
    other in orthographic projection without significantly distorting
    the view.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure to tilt (modified in place).
    tilt_deg : float
        Tilt angle in degrees. 5-10 is usually enough.
    """
    theta = np.radians(tilt_deg)
    # Tilt axis: diagonal in the xy-plane (not aligned with any principal axis)
    k = np.array([1.0, 0.7, 0.0])
    k = k / blue_norm2(k)

    # Rodrigues rotation matrix: R = I cos(t) + (1-cos(t)) k*kT + sin(t) K
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    rot = cos_t * np.eye(3) + (1 - cos_t) * np.outer(k, k) + sin_t * skew

    center = atoms.positions.mean(axis=0)
    atoms.positions = (rot @ (atoms.positions - center).T).T + center


def _parse_rotation_angles(rotation_str):
    """Parse ASE-style rotation string into (rx, ry, rz) degrees.

    E.g. ``"0x,90y,0z"`` -> ``(0, 90, 0)``.
    """
    import re

    rx, ry, rz = 0.0, 0.0, 0.0
    for part in rotation_str.replace(" ", "").split(","):
        m = re.match(r"(-?[\d.]+)([xyz])", part.strip())
        if m:
            val, axis = float(m.group(1)), m.group(2)
            if axis == "x":
                rx = val
            elif axis == "y":
                ry = val
            else:
                rz = val
    return rx, ry, rz


def _render_xyzrender(atoms, rotation="auto", canvas_size=400, config="paton"):
    """Render an ASE Atoms object to a numpy RGBA array via xyzrender.

    Uses the **Python API** (``xyzrender.render``), staged through
    ``ensure_import`` when ``RGPYCRUMBS_AUTO_DEPS=1`` — not a PATH binary.

    Parameters
    ----------
    atoms : ase.Atoms
        Structure to render.
    rotation : str
        ``"auto"`` (default) uses xyzrender's auto-orientation.
        Any ASE-style string (e.g. ``"0x,90y,0z"``) disables auto-orient
        and pre-rotates the atoms.
    canvas_size : int
        Output image width/height in pixels.

    Returns
    -------
    numpy.ndarray
        RGBA image array with shape ``(H, W, 4)`` and float dtype.
    """
    import os

    from ase.io import write as _ase_write

    xr = _import_xyzrender()
    with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as xyz_fh:
        xyz_path = xyz_fh.name
    png_path = xyz_path.rsplit(".", 1)[0] + ".png"

    try:
        atoms = atoms.copy()
        has_custom_rotation = rotation != "auto"

        if has_custom_rotation:
            rx, ry, rz = _parse_rotation_angles(rotation)
            atoms.rotate(rx, "x", center="COP")
            atoms.rotate(ry, "y", center="COP")
            atoms.rotate(rz, "z", center="COP")

        _ase_write(xyz_path, atoms, format="xyz")
        # Python API: same knobs as CLI --hy -t -S --config
        xr.render(
            xyz_path,
            config=config,
            canvas_size=canvas_size,
            hy=True,
            transparent=True,
            orient=not has_custom_rotation,
            output=png_path,
        )
        img_data = plt.imread(png_path)
    finally:
        for p in (xyz_path, png_path):
            try:
                os.unlink(p)
            except OSError:
                pass
    return img_data


def _render_atoms(
    atoms,
    renderer,
    zoom,
    rotation,
    canvas_size=400,
    perspective_tilt=0.0,
    xyzrender_config="paton",
):
    """Dispatch rendering to the selected backend.

    All backends return a numpy RGBA image array.

    Parameters
    ----------
    rotation : str
        ASE-style rotation string (e.g. ``"0x,90y,0z"``). Applied
        uniformly across all backends.
    perspective_tilt : float
        Small off-axis tilt in degrees to reveal occluded atoms.
        0 disables. 5-10 is usually enough.
    xyzrender_config : str
        xyzrender preset name (paton, bubble, flat, tube, wire, skeletal).
    """
    if perspective_tilt > 0:
        atoms = atoms.copy()
        _apply_perspective_tilt(atoms, perspective_tilt)
    # "auto" means: xyzrender auto-orients, other backends use default side view
    effective_rotation = rotation if rotation != "auto" else "0x,90y,0z"

    if renderer is None:
        from importlib.util import find_spec

        renderer = "xyzrender" if find_spec("xyzrender") is not None else "spheres"

    if renderer == "spheres":
        from chemparseplot.plot.render import covalent_radius, element_color
        from chemparseplot.plot.spheres import render_spheres

        model = atoms.copy()
        angles = _parse_rotation_angles(effective_rotation)
        for axis, angle in zip("xyz", angles, strict=True):
            if angle:
                model.rotate(angle, axis, center="COP")
        symbols = model.get_chemical_symbols()
        return render_spheres(
            model.positions,
            radii=[covalent_radius(symbol) for symbol in symbols],
            colors=[element_color(symbol) for symbol in symbols],
            size=canvas_size,
        )
    if renderer == "xyzrender":
        _check_xyzrender()
        return _render_xyzrender(
            atoms, rotation=rotation, canvas_size=canvas_size, config=xyzrender_config
        )
    elif renderer == "solvis":
        return _render_solvis(atoms, rotation=effective_rotation, canvas_size=canvas_size)
    elif renderer == "ovito":
        return _render_ovito(atoms, rotation=effective_rotation, canvas_size=canvas_size)
    else:
        return render_structure_to_image(atoms, zoom, effective_rotation)


def _render_solvis(atoms, rotation="0x,90y,0z", canvas_size=400):
    """Render an atomic structure via solvis (ball-and-stick with PyVista).

    Requires the ``solvis-tools`` package (``pip install solvis-tools``).

    Parameters
    ----------
    atoms : ase.Atoms
        Atomic structure to render.
    rotation : str, optional
        Rotation string in the format ``"RXx,RYy,RZz"`` (degrees).
        Default is ``"0x,90y,0z"``.
    canvas_size : int, optional
        Width and height of the rendered image in pixels. Default is 400.

    Returns
    -------
    numpy.ndarray
        RGBA image array.
    """
    try:
        from solvis.visualization import AtomicPlotter
    except ImportError as exc:
        msg = "solvis not installed. Install with: pip install solvis-tools"
        raise RuntimeError(msg) from exc

    from ase.neighborlist import natural_cutoffs, neighbor_list

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as png_fh:
        png_path = png_fh.name

    try:
        from chemparseplot.plot.render import _ensure_glx_display

        _ensure_glx_display()

        plotter = AtomicPlotter(
            interactive_mode=False,
            window_size=[canvas_size, canvas_size],
            depth_peeling=True,
            shadows=False,
        )
        # Transparent background
        plotter.plotter.set_background([1.0, 1.0, 1.0, 0.0])

        # Apply rotation
        atoms = atoms.copy()
        rx, ry, rz = _parse_rotation_angles(rotation)
        if rx != 0 or ry != 0 or rz != 0:
            atoms.rotate(rx, "x", center="COP")
            atoms.rotate(ry, "y", center="COP")
            atoms.rotate(rz, "z", center="COP")

        positions = atoms.get_positions()
        numbers = atoms.get_atomic_numbers()

        # CPK hex colors from ASE jmol palette
        from ase.data.colors import jmol_colors

        def _rgb_to_hex(rgb):
            r, g, b = int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)
            return f"#{r:02x}{g:02x}{b:02x}"

        colors = [_rgb_to_hex(jmol_colors[z]) for z in numbers]

        plotter.add_atoms_as_spheres(positions, colors, radius=0.3)

        # Bonds via ASE neighbor list
        cutoffs = natural_cutoffs(atoms, mult=1.1)
        i_idx, j_idx = neighbor_list("ij", atoms, cutoffs)
        for bond_idx, (i, j) in enumerate(zip(i_idx, j_idx, strict=False)):
            if i < j:
                plotter.add_bond(
                    positions[i],
                    positions[j],
                    colors[i],
                    colors[j],
                    f"bond_{bond_idx}",
                    radius=0.08,
                )

        # Render with transparency
        img_data = plotter.plotter.screenshot(
            png_path, transparent_background=True, return_img=True
        )
        plotter.close()
        # Normalize to float [0,1] if needed
        if img_data.dtype == np.uint8:
            img_data = img_data.astype(np.float32) / 255.0
    finally:
        import os

        try:
            os.unlink(png_path)
        except OSError:
            pass
    return img_data


def _render_ovito(atoms, rotation="0x,90y,0z", canvas_size=400):
    """Render via OVITO Python (high-quality off-screen rendering).

    Requires: ``pip install ovito``

    Returns
    -------
    numpy.ndarray
        RGBA image array.
    """
    try:
        from ovito.io.ase import ase_to_ovito
        from ovito.pipeline import Pipeline, StaticSource
        from ovito.vis import OpenGLRenderer, Viewport
    except ImportError as exc:
        msg = "ovito not installed. Install with: pip install ovito"
        raise RuntimeError(msg) from exc

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as png_fh:
        png_path = png_fh.name

    try:
        # Apply rotation before converting to OVITO
        atoms = atoms.copy()
        rx, ry, rz = _parse_rotation_angles(rotation)
        if rx != 0 or ry != 0 or rz != 0:
            atoms.rotate(rx, "x", center="COP")
            atoms.rotate(ry, "y", center="COP")
            atoms.rotate(rz, "z", center="COP")

        data = ase_to_ovito(atoms)
        src = StaticSource()
        src.data = data
        pipeline = Pipeline(source=src)
        pipeline.add_to_scene()

        try:
            vp = Viewport(type=Viewport.Type.Ortho)
            vp.zoom_all()
            vp.render_image(
                size=(canvas_size, canvas_size),
                filename=png_path,
                background=(1.0, 1.0, 1.0),
                renderer=OpenGLRenderer(),
            )
        finally:
            pipeline.remove_from_scene()
        img_data = plt.imread(png_path)
    finally:
        import os

        try:
            os.unlink(png_path)
        except OSError:
            pass
    return img_data


def principal_view_rotation(atoms_list, *, long_axis="horizontal"):
    """Return one rotation matrix that shows several structures face on.

    The centred positions of every structure are pooled and their principal
    axes found. The axis of least spread points at the viewer, so the
    structures present their largest face, and the axis of greatest spread
    lies along ``long_axis`` (``"horizontal"`` or ``"vertical"``). Applying
    ``(positions - centre) @ rotation.T`` to each structure gives all of
    them the same viewpoint, which a per-structure automatic orientation
    does not.

    ```{versionadded} 1.18.0
    ```
    """
    if long_axis not in ("horizontal", "vertical"):
        msg = "long_axis must be 'horizontal' or 'vertical'"
        raise ValueError(msg)
    pooled = np.vstack(
        [
            np.asarray(atoms.positions, dtype=float)
            - np.asarray(atoms.positions, dtype=float).mean(axis=0)
            for atoms in atoms_list
        ]
    )
    _, vecs = np.linalg.eigh(pooled.T @ pooled)
    rot = vecs[:, ::-1].T.copy()
    if long_axis == "vertical":
        rot = rot[[1, 0, 2]]
    if np.linalg.det(rot) < 0:
        rot[2] *= -1.0
    return rot


def _projected_extent(atoms, rotation, margin=0.8):
    """Width and height in position units of a structure as a backend draws it.

    ``rotation`` is the ASE-style string handed to the renderer. For
    ``"auto"`` the two largest principal spans stand in for the unknown
    orientation. ``margin`` allows for the drawn atom radii.
    """
    pos = np.asarray(atoms.positions, dtype=float)
    pos = pos - pos.mean(axis=0)
    if rotation == "auto":
        if len(pos) > 1:
            _, vecs = np.linalg.eigh(pos.T @ pos)
            pos = pos @ vecs[:, ::-1]
    else:
        model = atoms.copy()
        for axis, angle in zip("xyz", _parse_rotation_angles(rotation), strict=True):
            if angle:
                model.rotate(angle, axis, center="COP")
        pos = np.asarray(model.positions, dtype=float)
    spans = np.ptp(pos[:, :2], axis=0) + margin
    return float(spans[0]), float(spans[1])


def plot_structure_strip(
    ax,
    atoms_list,
    labels=None,
    zoom=0.3,
    rotation="0x,90y,0z",
    theme_color="black",
    max_cols=6,
    renderer=None,
    col_spacing=1.5,
    show_dividers=False,
    xyzrender_config="paton",
    divider_color="gray",
    divider_style="--",
    perspective_tilt=0.0,
    max_display_height_px: float | None = None,
    width_fill_fraction=0.82,
    prefer_single_row: bool = True,
    label_ax=None,
    label_fontsize: float | None = None,
    label_padding_px: float = 3.0,
    uniform_scale: bool = False,
    label_colors: Sequence[Any] | None = None,
    label_weight: str = "bold",
    sublabel_weight: str | None = None,
) -> Any:
    """Renders a horizontal gallery of atomic structures.

    Parameters
    ----------
    renderer : str or None
        Use ``"xyzrender"`` when installed and ``"spheres"`` otherwise.
        Explicit choices also include ``"ase"``, ``"solvis"`` and ``"ovito"``.
    col_spacing : float
        Horizontal spacing between structure images in data units.
    show_dividers : bool
        Draw vertical divider lines between structures.
    divider_color : str
        Color for divider lines.
    divider_style : str
        Linestyle for divider lines (e.g. ``"--"``, ``"-"``, ``":"``).
    prefer_single_row : bool
        If True (default), pack up to 16 structures in one row. If False,
        honour ``max_cols`` so e.g. 12 images with ``max_cols=6`` become two
        rows of larger molecules.
    label_ax : matplotlib.axes.Axes or None
        Optional caption-only axis. When supplied, structure images use the
        full height of ``ax`` and labels are placed in ``label_ax`` at matching
        normalized column and row positions.
    label_fontsize : float or None
        Label font size in points. When omitted, an adaptive size is used.
    label_padding_px : float
        Inset in pixels from the bottom of the row. The caption uses
        ``va="bottom"``, so a larger value moves it toward the structure
        image. Ignored when ``label_ax`` is set.
    rotation : str
        ASE-style rotation string, ``"auto"``, or ``"principal"``. The last
        gives every structure one shared view from
        :func:`principal_view_rotation`, with the long axis laid along the
        longer side of a slot.
    uniform_scale : bool
        Draw every structure at the same length scale, so atoms have one
        size across the strip and a larger structure looks larger. The
        default fits each structure to its slot separately.
    label_colors : sequence or None
        One colour per label. Missing or ``None`` entries use ``theme_color``.
    label_weight : str
        Font weight of a label, or of its first line when
        ``sublabel_weight`` is set.
    sublabel_weight : str or None
        Font weight for the lines after the first of a multi-line label,
        drawn in ``theme_color``. ``None`` keeps one weight for the whole
        label.

    ```{versionadded} 0.1.0
    ```

    ```{versionchanged} 1.2.0
    Added the *renderer* parameter.
    ```

    ```{versionchanged} 1.5.0
    Added *col_spacing*, *show_dividers*, *divider_color*, *divider_style*
    parameters. Added ``"solvis"`` and ``"ovito"`` renderer backends.
    ```

    ```{versionchanged} 1.18.0
    Added *uniform_scale*, *label_colors*, *label_weight*, *sublabel_weight*
    and the ``"principal"`` rotation.
    ```
    """
    if atoms_list and isinstance(atoms_list[0], StructurePlacement):
        labels = [entry.label for entry in atoms_list]
        atoms_list = [entry.atoms for entry in atoms_list]

    if labels is None:
        labels = []

    ax.axis("off")
    if label_ax is not None:
        label_ax.axis("off")
    n_plot = len(atoms_list)
    # Single-row packing is optional: landscape strips with many images often
    # want max_cols=6 → two rows of larger structures.
    if prefer_single_row and n_plot <= 16:
        effective_max_cols = max(max_cols, n_plot)
    else:
        effective_max_cols = max(1, int(max_cols))
    n_cols = min(n_plot, effective_max_cols)
    n_rows = (n_plot + effective_max_cols - 1) // effective_max_cols

    # Adaptive font size: shrink for many items
    if label_fontsize is None:
        label_fontsize = min(11, max(7, 14 - n_plot // 2))
    else:
        label_fontsize = float(label_fontsize)
        if label_fontsize <= 0:
            msg = "label_fontsize must be positive"
            raise ValueError(msg)
    label_padding_px = float(label_padding_px)
    if label_padding_px < 0:
        msg = "label_padding_px must be non-negative"
        raise ValueError(msg)

    fig = ax.figure
    fig.canvas.draw()
    mpl_renderer = fig.canvas.get_renderer()
    ax_bbox = ax.get_window_extent(mpl_renderer)
    ax_w_px = max(1, int(round(ax_bbox.width)))
    ax_h_px = max(1, int(round(ax_bbox.height)))
    ax.set_xlim(0, ax_w_px)
    ax.set_ylim(0, ax_h_px)

    captions = []
    label_w_px = 0
    label_h_px = 0
    if label_ax is not None:
        label_bbox = label_ax.get_window_extent(mpl_renderer)
        label_w_px = max(1, int(round(label_bbox.width)))
        label_h_px = max(1, int(round(label_bbox.height)))
        label_ax.set_xlim(0, label_w_px)
        label_ax.set_ylim(0, label_h_px)

    per_col_px = ax_w_px / max(n_cols, 1)
    # Each row reserves room for its tallest multiline caption.
    max_label_lines = (
        max((str(lbl).count("\n") + 1 for lbl in labels), default=1) if labels else 1
    )
    label_band_px = (
        0.0
        if label_ax is not None
        else label_fontsize * fig.dpi / 72 * (0.35 + 1.15 * max_label_lines)
    )
    top_padding_px = 6.0
    bottom_padding_px = 6.0
    row_gap_px = 10.0
    row_pitch_px = max(
        24.0,
        (ax_h_px - top_padding_px - bottom_padding_px) / max(n_rows, 1),
    )
    slot_width_px = per_col_px
    col_gap_px = max(6.0, (col_spacing - 1.0) * slot_width_px * 0.22)
    target_width_px = max(
        20, int(round((slot_width_px - col_gap_px) * width_fill_fraction))
    )
    available_height_px = max(20.0, row_pitch_px - row_gap_px - label_band_px)
    target_height_px = max(
        20,
        int(
            round(
                min(max_display_height_px, available_height_px)
                if max_display_height_px is not None
                else available_height_px
            )
        ),
    )
    canvas = np.zeros((ax_h_px, ax_w_px, 4), dtype=np.float32)

    if rotation == "principal" and atoms_list:
        view = principal_view_rotation(
            atoms_list,
            long_axis="vertical" if target_height_px > target_width_px else "horizontal",
        )
        oriented = []
        for atoms in atoms_list:
            model = atoms.copy()
            centre = model.positions.mean(axis=0)
            model.positions = (model.positions - centre) @ view.T + centre
            oriented.append(model)
        atoms_list = oriented
        rotation = "0x,0y,0z"

    render_canvas_px = max(400, int(max(target_width_px, target_height_px) * 3.0))
    images = []
    for atoms in atoms_list:
        img_data = _render_atoms(
            atoms,
            renderer,
            zoom,
            rotation,
            canvas_size=render_canvas_px,
            perspective_tilt=perspective_tilt,
            xyzrender_config=xyzrender_config,
        )
        images.append(_crop_transparent_rgba(img_data))

    # Fit each image to its slot, or share one length scale across the strip.
    scales = [
        min(target_width_px / img.shape[1], target_height_px / img.shape[0])
        for img in images
    ]
    if uniform_scale and images:
        px_per_unit = []
        for atoms, img in zip(atoms_list, images, strict=True):
            width_u, height_u = _projected_extent(atoms, rotation)
            px_per_unit.append(
                math.sqrt((img.shape[1] * img.shape[0]) / (width_u * height_u))
            )
        shared = min(s * p for s, p in zip(scales, px_per_unit, strict=True))
        scales = [shared / p for p in px_per_unit]

    line_px = label_fontsize * fig.dpi / 72 * 1.15

    for i, img_data in enumerate(images):
        col = i % effective_max_cols
        row = i // effective_max_cols
        slot_center_x = (col + 0.5) * slot_width_px
        slot_top_y = ax_h_px - top_padding_px - row * row_pitch_px
        slot_bottom_y = slot_top_y - row_pitch_px
        img_top_y = (
            slot_top_y - (available_height_px - target_height_px) / 2 - target_height_px
        )
        x0 = int(round(slot_center_x - target_width_px / 2))
        y0 = int(round(img_top_y))

        img_h_px, img_w_px = img_data.shape[:2]
        scale = scales[i]
        scaled_w = max(1, int(round(img_w_px * scale)))
        scaled_h = max(1, int(round(img_h_px * scale)))
        resized = _resize_rgba_image(img_data, scaled_h, scaled_w)
        x0 += (target_width_px - scaled_w) // 2
        y0 += (target_height_px - scaled_h) // 2
        _alpha_blit_rgba(canvas, resized, x0, y0)

        if labels and i < len(labels):
            text_ax = label_ax if label_ax is not None else ax
            if label_ax is not None:
                label_slot_width = label_w_px / max(n_cols, 1)
                label_row_height = label_h_px / max(n_rows, 1)
                label_x = (col + 0.5) * label_slot_width
                label_y = label_h_px - (row + 0.5) * label_row_height
                label_va = "center"
            else:
                # Each row owns its caption baseline so column mates cannot
                # occupy the same text position.
                label_x = slot_center_x
                label_y = max(2.0, slot_bottom_y + label_padding_px)
                label_va = "bottom"
            label_color = theme_color
            if label_colors is not None and i < len(label_colors):
                label_color = label_colors[i] or theme_color
            head, _, rest = str(labels[i]).partition("\n")
            if sublabel_weight is None or not rest:
                pieces = [(labels[i], label_y, label_va, label_weight, label_color)]
            else:
                rest_px = (rest.count("\n") + 1) * line_px
                bottom = label_y
                if label_va == "center":
                    bottom = label_y - (rest_px + line_px) / 2
                pieces = [
                    (rest, bottom, "bottom", sublabel_weight, theme_color),
                    (head, bottom + rest_px, "bottom", label_weight, label_color),
                ]
            for text, y_text, va_text, weight, color in pieces:
                caption = text_ax.text(
                    x=label_x,
                    y=y_text,
                    s=text,
                    ha="center",
                    va=va_text,
                    fontsize=label_fontsize,
                    color=color,
                    fontweight=weight,
                    clip_on=False,
                )
                if label_ax is not None:
                    captions.append(caption)
                    # Fonts with the same nominal size can have different line
                    # heights. Keep all captions at the same readable size.
                    for _ in range(4):
                        box = caption.get_window_extent(mpl_renderer)
                        fit = min(
                            (label_slot_width - 2) / max(box.width, 1),
                            (label_row_height - 2) / max(box.height, 1),
                        )
                        if fit >= 1:
                            break
                        caption.set_fontsize(max(1, caption.get_fontsize() * fit))

    if captions:
        size = min(text.get_fontsize() for text in captions)
        for text in captions:
            text.set_fontsize(size)

    ax.imshow(
        canvas,
        origin="lower",
        extent=(0, ax_w_px, 0, ax_h_px),
        interpolation="nearest",
        zorder=1,
    )

    # Divider lines between structures
    if show_dividers:
        for col in range(1, n_cols):
            x_div = col * slot_width_px
            ax.axvline(
                x_div,
                color=divider_color,
                linestyle=divider_style,
                linewidth=0.8,
                alpha=0.5,
            )


def plot_structure_inset(
    ax,
    atoms,
    x,
    y,
    xybox,
    rad,
    zoom=0.4,
    rotation="0x,90y,0z",
    arrow_props=None,
    renderer=None,
    perspective_tilt=0.0,
    xyzrender_config="paton",
) -> Any:
    """Plots a single structure as an annotation inset.

    Parameters
    ----------
    renderer : str or None
        Use ``"xyzrender"`` when installed and ``"spheres"`` otherwise.
        Explicit choices also include ``"ase"``, ``"solvis"`` and ``"ovito"``.

    ```{versionadded} 0.1.0
    ```

    ```{versionchanged} 1.2.0
    Added the *renderer* parameter.
    ```
    """
    img_data = _render_atoms(
        atoms,
        renderer,
        zoom,
        rotation,
        perspective_tilt=perspective_tilt,
        xyzrender_config=xyzrender_config,
    )
    # Apply the same unified scaling as the strip
    effective_zoom = zoom * INSET_IMAGE_ZOOM_SCALE
    imagebox = OffsetImage(img_data, zoom=effective_zoom)

    # Default arrow properties matching plt_neb.py
    default_arrow = {
        "arrowstyle": ArrowStyle.Fancy(head_length=0.4, head_width=0.4, tail_width=0.1),
        "connectionstyle": f"arc3,rad={rad}",
        "linestyle": "-",
        "alpha": 0.8,
        "color": "black",
        "linewidth": 1.2,
    }
    if arrow_props:
        default_arrow.update(arrow_props)

    ab = AnnotationBbox(
        imagebox,
        (x, y),
        xybox=xybox,
        frameon=False,
        xycoords="data",
        boxcoords="offset points",
        pad=0.1,
        arrowprops=default_arrow,
    )
    ax.add_artist(ab)
    ab.set_zorder(80)


# --- Path Plotting Helpers ---


def plot_energy_path(
    ax,
    rc,
    energy,
    f_para,
    color,
    alpha,
    zorder,
    method="hermite",
    smoothing=None,
    label=None,
    *,
    markersize: float | None = None,
    markeredgewidth: float | None = None,
    markeredgecolor: ColorType | None = None,
    samples: int | None = None,
) -> Any:
    """Plots 1D energy profile with optional spline interpolation.

    Parameters
    ----------
    method :
        ``"hermite"`` — cubic Hermite using ``-f_para`` as dE/d(rc) (path-length
        coordinates only). Missing slopes select the shape-preserving curve.
        ``"pchip"`` — shape-preserving cubic through the measured energies.
        ``"spline"`` — cubic spline through the energy points.
        ``"none"`` — markers joined by straight segments only (no interpolant).
    markersize, markeredgewidth :
        Image marker size and edge width in points; default the
        ``lines.markersize`` and ``lines.markeredgewidth`` rcParams, which
        :func:`chemparseplot.plot.journal.apply_style` sets.
    markeredgecolor :
        Marker edge colour, default the line colour. The background colour
        keeps neighbouring markers apart.
    samples :
        Points on the interpolant. The default is one per pixel across the
        figure at ``savefig.dpi``, or at the figure's dpi when that is
        ``"figure"``, plus one.

    ```{versionadded} 0.1.0
    ```

    ```{versionchanged} 1.14.0
    Marker size and edge width follow the rcParams; added *markersize*,
    *markeredgewidth*, *markeredgecolor* and *samples*. The number of
    samples follows ``savefig.dpi``; it was 300.
    ```
    """
    if smoothing is None:
        smoothing = SmoothingParams()
    marker_kw = {
        "marker": "o",
        "color": color,
        "ms": mpl.rcParams["lines.markersize"] if markersize is None else markersize,
        "alpha": alpha,
        "zorder": zorder + 1,
        "markerfacecolor": color,
        "markeredgewidth": (
            mpl.rcParams["lines.markeredgewidth"]
            if markeredgewidth is None
            else markeredgewidth
        ),
    }
    if markeredgecolor is not None:
        marker_kw["markeredgecolor"] = markeredgecolor

    # Points only / piecewise linear: no smooth interpolant.
    # Use this when the abscissa is image index (force derivatives are not dE/dindex).
    if method in ("none", "linear", "raw"):
        ax.plot(rc, energy, ls="-", label=label, **marker_kw)
        return

    # Derivative is negative force
    deriv = None if f_para is None else -np.asarray(f_para, dtype=float)
    if samples is None:
        dpi = mpl.rcParams["savefig.dpi"]
        dpi = ax.figure.dpi if dpi == "figure" else dpi
        samples = math.ceil(ax.figure.get_figwidth() * dpi) + 1

    try:
        x_fine, y_fine = _energy_interpolant(
            rc, energy, deriv, method, smoothing, samples
        )
        ax.plot(x_fine, y_fine, color=color, alpha=alpha, zorder=zorder, label=label)
        ax.plot(rc, energy, ls="None", **marker_kw)

    except Exception as e:
        log.warning(f"Spline failed ({e}), plotting raw lines.")
        ax.plot(rc, energy, color=color, alpha=alpha, zorder=zorder, label=label)


def _energy_interpolant(rc, energy, deriv, method, smoothing, samples):
    """Hermite (through ``deriv`` = dE/drc) or cubic-spline curve through the
    images, ``samples`` points long. ``smoothing`` None uses ``deriv`` as given."""
    rc = np.asarray(rc, dtype=float)
    energy = np.asarray(energy, dtype=float)
    if len(rc) < 2 or not np.all(np.isfinite(rc)) or not np.all(np.isfinite(energy)):
        msg = "Interpolation requires two or more finite coordinates and energies"
        raise ValueError(msg)
    idx = np.argsort(rc)
    rc_s = rc[idx]
    e_s = energy[idx]

    rc_min, rc_max = rc_s.min(), rc_s.max()
    path_length = rc_max - rc_min

    if path_length <= MIN_PATH_LENGTH or np.any(np.diff(rc_s) <= 0):
        return rc, energy
    rc_norm = (rc_s - rc_min) / path_length

    rc_fine_norm = np.linspace(0, 1, samples)

    # A missing force carries no slope information. Interpolate the measured
    # energy values without assigning zero slopes to unmeasured frames.
    if method == "hermite" and (deriv is None or not np.isfinite(deriv).all()):
        method = "pchip"
    if method == "pchip":
        y_fine = PchipInterpolator(rc_norm, e_s)(rc_fine_norm)
    elif method == "hermite":
        deriv = np.asarray(deriv, dtype=float)[idx]
        if smoothing is not None and smoothing.window_length <= len(deriv):
            deriv = savgol_filter(deriv, smoothing.window_length, smoothing.polyorder)
        # Scale derivative to the normalized coordinate.
        deriv_scaled = deriv * path_length
        y_fine = CubicHermiteSpline(rc_norm, e_s, deriv_scaled)(rc_fine_norm)
    else:
        tck = splrep(rc_norm, e_s, k=3)
        y_fine = splev(rc_fine_norm, tck)

    return rc_fine_norm * path_length + rc_min, y_fine


# A cubic spline needs one more point than its degree.
_SPLINE_MIN_POINTS = 4


def _band_curve(ax, rc, energy, f_para, *, method, smoothing, samples, **line_kw):
    """Draw a band with straight segments for undersampled cubic splines."""
    if len(rc) < 2:
        return ax.plot(rc, energy, **line_kw)[0]
    if method == "spline" and len(rc) < _SPLINE_MIN_POINTS:
        method = "none"
    if method in ("none", "linear", "raw"):
        return ax.plot(rc, energy, **line_kw)[0]
    deriv = None if f_para is None else -np.asarray(f_para, dtype=float)
    x_fine, y_fine = _energy_interpolant(rc, energy, deriv, method, smoothing, samples)
    return ax.plot(x_fine, y_fine, **line_kw)[0]


def _tick_decimals(axis) -> int:
    """Decimals the major tick labels of ``axis`` show, in data units."""
    decimals = 0
    for text in axis.get_majorticklabels():
        digits = "".join(ch for ch in text.get_text() if ch.isdigit() or ch == ".")
        if "." in digits:
            decimals = max(decimals, len(digits.split(".", 1)[1]))
    magnitude = getattr(axis.get_major_formatter(), "orderOfMagnitude", 0)
    return max(decimals - magnitude, 0)


def _fit_above(ax, annotation, gap: float = 0.0) -> None:
    """Raise the top of the y range until ``annotation``, placed above its
    data point, ends inside the axes with its frame and ``gap`` points to
    spare. The range still follows data that is added afterwards."""
    fig = ax.figure.canvas.figure
    fig.draw_without_rendering()
    label = annotation.get_bbox_patch() or annotation
    over = (
        label.get_window_extent().y1
        + gap * fig.dpi / 72.0
        - ax.transData.transform(annotation.xy)[1]
    )
    if over >= ax.bbox.height:
        return
    y0, y1 = ax.get_ylim()
    needed = y0 + (annotation.xy[1] - y0) / (1.0 - over / ax.bbox.height)
    if needed > y1:
        ax.set_ylim(y0, needed, auto=None)


def plot_neb_profile(
    rc: ArrayLike,
    energy: ArrayLike,
    f_para: ArrayLike | None = None,
    *,
    history: Sequence | None = None,
    iterations: Sequence[int] | None = None,
    reference: float | None = None,
    reference_label: str = "Reference",
    ax: Axes | None = None,
    journal: str | JournalPreset | None = None,
    columns: str = "single",
    method: str = "hermite",
    smoothing: SmoothingParams | None = None,
    color: ColorType | None = None,
    label: str | None = None,
    energy_unit: str = "eV",
    xlabel: str = "Path length (Å)",
    ylabel: str | None = None,
    barrier: bool = True,
) -> Figure:
    """NEB energy profile in the journal style of :mod:`chemparseplot.plot.journal`.

    The band is a wide line in the first Ruhi line colour through its images,
    drawn as markers outlined in the background colour. The curve is a cubic
    Hermite interpolant whose slopes are minus the forces along the path
    (``-f_para``), or a shape-preserving cubic if any force is missing. ``smoothing``
    applies a Savitzky-Golay filter to the forces first (default: forces as
    computed). It is sampled once per output pixel at the journal's raster
    resolution, so no segment shows.

    Earlier bands (``history``, oldest first, each ``(rc, energy)`` or
    ``(rc, energy, f_para)``) are narrow lines coloured from light to dark
    along the part of ``ruhi_seq`` that reaches the WCAG 3:1 contrast for
    graphics, with an iteration colour bar (``iterations``, default 0, 1,
    ...). The barrier, the highest image above the first, is written above
    the peak with one decimal more than the energy ticks show, since the
    axis already gives the reader the coarser digits, on a halo of the
    background colour so earlier bands do not cross it. ``reference`` draws
    a dashed (ISO 128-2 type 02) line at that energy with a direct label,
    for a saddle energy known by other means.

    Without ``ax`` a figure one ``columns`` of ``journal`` wide is created
    and the journal style goes into the global rcParams, as
    :func:`~chemparseplot.plot.journal.journal_figure` does, so the figure
    saves in that style; with ``ax`` the caller's rcParams are kept and the
    journal only sets line and marker sizes.

    Returns the figure.

    ```{versionadded} 1.14.0
    ```
    """
    if ax is None:
        style = apply_style(journal or DEFAULT_JOURNAL)
        fig, ax = journal_figure(columns=columns, style=style)
    else:
        style = figure_style(journal or DEFAULT_JOURNAL)
        fig = ax.figure
    rc = np.asarray(rc, dtype=float)
    energy = np.asarray(energy, dtype=float)
    color = color or RUHI_CYCLE[0]
    samples = math.ceil(fig.get_figwidth() * style.preset.raster_dpi) + 1
    curve_kw = {"method": method, "smoothing": smoothing, "samples": samples}

    context = []
    if history:
        cmap = contrast_limited(RUHI_SEQUENTIAL, background=style.facecolor).reversed()
        steps = np.arange(len(history)) if iterations is None else np.asarray(iterations)
        lo, hi = float(steps.min()), float(steps.max())
        norm = Normalize(lo, hi if hi > lo else lo + 1.0)
        for step, band in zip(steps, history, strict=True):
            h_rc, h_e, *h_f = band
            context.append(
                _band_curve(
                    ax,
                    np.asarray(h_rc, dtype=float),
                    np.asarray(h_e, dtype=float),
                    h_f[0] if h_f else None,
                    color=cmap(norm(step)),
                    linewidth=style.narrow,
                    zorder=10,
                    **curve_kw,
                )
            )
        cbar = fig.colorbar(ScalarMappable(norm, cmap), ax=ax, label="Iteration")
        cbar.locator = MaxNLocator(integer=True)
        cbar.update_ticks()

    ref_line = None
    if reference is not None:
        ref_line = ax.axhline(
            reference,
            color=style.textcolor,
            linewidth=style.narrow,
            linestyle=LINE_TYPES[1][2],
            zorder=15,
        )

    band = _band_curve(
        ax,
        rc,
        energy,
        f_para,
        color=color,
        linewidth=style.wide,
        zorder=20,
        label=label,
        **curve_kw,
    )
    ax.plot(
        rc,
        energy,
        ls="None",
        marker="o",
        ms=style.marker,
        color=color,
        markeredgecolor=style.facecolor,
        markeredgewidth=style.narrow,
        zorder=21,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or energy_axis_label(energy_unit, label="Relative energy"))

    peak = int(np.argmax(energy))
    if barrier and 0 < peak < len(energy) - 1:
        fig.draw_without_rendering()
        decimals = _tick_decimals(ax.yaxis) + 1
        value = energy[peak] - energy[0]
        text = ax.annotate(
            rf"$\Delta E^{{\ddagger}} = {value:.{decimals}f}$ {energy_unit}",
            xy=(rc[peak], energy[peak]),
            xytext=(0.0, style.gap + style.marker / 2.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=style.small,
            color=style.textcolor,
            path_effects=style.halo(style.facecolor),
            zorder=30,
        )
        _fit_above(ax, text)
    if ref_line is not None:
        label_hline(ax, ref_line, reference_label, ignore=context)
    if label:
        label_lines(ax, [band])
    please_cite()
    return fig


def plot_eigenvalue_path(ax, rc, eigenvalue, color, alpha, zorder, grid_color="white"):
    """Plots 1D eigenvalue profile.

    ```{versionadded} 0.1.0
    ```
    """
    try:
        idx = np.argsort(rc)
        rc_s = rc[idx]
        ev_s = eigenvalue[idx]
    except ValueError:
        rc_s, ev_s = rc, eigenvalue

    # Standard spline
    rc_fine = np.linspace(rc.min(), rc.max(), 300)
    tck = splrep(rc_s, ev_s, k=3)
    y_fine = splev(rc_fine, tck)

    ax.plot(rc_fine, y_fine, color=color, alpha=alpha, zorder=zorder)
    ax.plot(
        rc,
        eigenvalue,
        marker="s",
        ls="None",
        color=color,
        ms=6,
        alpha=alpha,
        zorder=zorder + 1,
        markerfacecolor=color,
        markeredgewidth=0.5,
    )
    ax.axhline(0, color=grid_color, linestyle=":", linewidth=1.5, alpha=0.8, zorder=1)


def _augment_minima_points(rmsd_r, rmsd_p, z_data, radius=0.01, d_e=0.02, num_pts=12):
    """
    Creates a 'collar' of synthetic points around the endpoints.
    This forces the RBF interpolator to curve upwards around these points, preventing
    artificial wells (overshooting) where the physics dictates a minimum.
    """
    # Explicitly handle endpoints to ensure they use their own energy
    indices = {0, len(z_data) - 1}

    aug_r, aug_p, aug_z = [rmsd_r], [rmsd_p], [z_data]

    for idx in indices:
        r0, p0, z0 = rmsd_r[idx], rmsd_p[idx], z_data[idx]

        # Generate a ring of points
        angles = np.linspace(0, 2 * np.pi, num_pts, endpoint=False)
        ring_r = r0 + radius * np.cos(angles)
        ring_p = p0 + radius * np.sin(angles)
        # Force energy higher to create a bowl shape
        ring_z = np.full_like(ring_r, z0 + d_e)

        aug_r.append(ring_r)
        aug_p.append(ring_p)
        aug_z.append(ring_z)

    return np.concatenate(aug_r), np.concatenate(aug_p), np.concatenate(aug_z)


def _augment_with_gradients(r, p, z, gr, gp, epsilon=0.05):
    """
    Uses projected gradients to create helper points slightly offset from the path.
    This effectively tells the RBF interpolator the local slope.

    Creates 4 helper points for every real point:
      (r +/- eps, p) and (r, p +/- eps)
    """
    if gr is None or gp is None:
        return r, p, z

    # Helper 1: Step in R
    r1, p1, z1 = r + epsilon, p, z + epsilon * gr
    r2, p2, z2 = r - epsilon, p, z - epsilon * gr

    # Helper 2: Step in P
    r3, p3, z3 = r, p + epsilon, z + epsilon * gp
    r4, p4, z4 = r, p - epsilon, z - epsilon * gp

    return (
        np.concatenate([r, r1, r2, r3, r4]),
        np.concatenate([p, p1, p2, p3, p4]),
        np.concatenate([z, z1, z2, z3, z4]),
    )


def surface_fit_indices(n: int, max_points: int) -> np.ndarray:
    """Return indices for evenly spaced surface-fit observations.

    Always includes the first and last indices when ``n > 0``. When
    ``n <= max_points``, returns ``arange(n)``. Used by
    :func:`plot_landscape_surface` when ``auto_thin`` is enabled.

    ```{versionadded} 1.9.9
    ```
    """
    if n <= 0:
        return np.array([], dtype=int)
    if max_points < 2:
        msg = "max_points must be >= 2 to keep both endpoints"
        raise ValueError(msg)
    if n <= max_points:
        return np.arange(n, dtype=int)
    idx = np.unique(np.linspace(0, n - 1, num=max_points, dtype=int))
    if idx[-1] != n - 1:
        idx = np.unique(np.append(idx, n - 1))
    return idx


@dataclass(frozen=True, slots=True)
class SurfaceFitConfig:
    """Declarative surface-fit knobs (TOML-friendly mapping).

    Prefer this over growing positional/flag lists. Key names match
    rgpycrumbs eOn plot TOML (``[shared]`` / ``[min]`` / ``[neb]``)::

        auto_thin = false
        max_surface_points = 64

    Set ``optimize=False`` to hold the kernel length and smoothing variance
    fixed. A zero variance requests the model's numerical noise floor. With
    optimization enabled the variance initializes the fit. IDW uses neither
    parameter. The default retains every observation.

    ```{versionadded} 1.9.10
    ```
    """

    auto_thin: bool = False
    max_surface_points: int = 64
    optimize: bool = True
    smoothing: float = 1e-2

    def __post_init__(self):
        if not isinstance(self.optimize, bool):
            msg = "optimize must be a boolean"
            raise TypeError(msg)
        if not np.isfinite(self.smoothing) or self.smoothing < 0:
            msg = "smoothing must be a finite nonnegative variance"
            raise ValueError(msg)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any] | None) -> SurfaceFitConfig:
        """Build from a TOML table or plain dict (unknown keys ignored)."""
        if not data:
            return cls()
        return cls(
            auto_thin=bool(data.get("auto_thin", False)),
            max_surface_points=int(data.get("max_surface_points", 64)),
            optimize=data.get("optimize", True),
            smoothing=float(data.get("smoothing", 1e-2)),
        )


@dataclass(frozen=True)
class LandscapeSurface:
    """Numerical data behind the contours, in the coordinates of the plot.

    ``values`` stores predictions before any fading. ``relative_variance``
    ranges from zero to one over this grid, or is absent for a flat field
    or a model without variance. ``distance`` is the distance from each
    grid node to the nearest observation, in plane units. ``residuals`` is
    prediction minus measurement in input units and display-table order.
    ``method`` reports the kernel actually used, including any fallback.
    """

    x: np.ndarray
    y: np.ndarray
    relative_variance: np.ndarray | None
    norm: mpl.colors.Normalize | None = None
    values: np.ndarray | None = None
    distance: np.ndarray | None = None
    residuals: np.ndarray | None = None
    method: str | None = None


def landscape_colorbar(ax, label):
    """Use the field's physical range even when the fit misses a measured extremum."""
    field = next(
        (c for c in ax.collections if getattr(c, "filled", False)),
        ax.collections[0] if ax.collections else None,
    )
    if field is None:
        msg = "A landscape colour bar needs a plotted field"
        raise ValueError(msg)
    # A contour set limits its own colour bar to the contour levels. A
    # continuous mappable covers the full range shared with the markers.
    scale = ScalarMappable(norm=field.norm, cmap=field.get_cmap())
    return ax.figure.colorbar(scale, ax=ax, fraction=0.046, pad=0.04, label=label)


def _variance_labels(
    ax, contours, xgrid, ygrid, observations, formatter, references=None
):
    """Label one branch per variance level away from measured sites.

    Choose a short leader in grid fractions. This keeps the labels clear
    of data even when a colour bar or molecular strip resizes the axes.
    """
    origin = np.array([xgrid.min(), ygrid.min()])
    extent = np.array([np.ptp(xgrid), np.ptp(ygrid)])
    if not extent.all():
        return
    observations = (observations - origin) / extent
    tree = KDTree(observations)
    # Sample across the width of each proposed label.
    centres = np.stack(
        np.meshgrid(np.linspace(0.19, 0.81, 19), np.linspace(0.08, 0.92, 24)), axis=-1
    ).reshape(-1, 2)
    offsets = np.column_stack((np.linspace(-0.15, 0.15, 9), np.zeros(9)))
    boxes = centres[:, None, :] + offsets
    clearance = tree.query(boxes)[0].min(axis=1)
    if references is None:
        # The path key sits in the lower left. Maps with labelled
        # references use that space for contours instead.
        occupied = (centres[:, 0] < 0.39) & (centres[:, 1] < 0.2)
    else:
        # Reference names extend inward from the marker. Allow a tighter
        # fit near text than over a cloud of measured sites.
        anchors = (references - origin) / extent
        inward = np.where(anchors < 0.5, 1.0, -1.0)
        reserved = np.vstack(
            (anchors, anchors + inward * [0.10, 0.06], anchors + inward * [0.21, 0.06])
        )
        occupied = KDTree(reserved).query(boxes)[0].min(axis=1) < 0.065
        occupied |= clearance < 0.05
    for level, path in zip(contours.levels, contours.get_paths(), strict=True):
        points = path.vertices[np.isfinite(path.vertices).all(axis=1)]
        if not len(points):
            continue
        curve = (points - origin) / extent
        # The leader meets the contour outside the text box.
        distance, nearest = KDTree(curve).query(centres)
        delta = np.abs(centres - curve[nearest])
        inside = (delta[:, 0] < 0.16) & (delta[:, 1] < 0.046)
        score = (
            np.abs(distance - 0.078)
            + np.maximum(0.0, 0.085 - clearance) * 7
            + occupied * 3.0
            + inside * 0.4
        )
        chosen = int(score.argmin())
        centre = centres[chosen]
        dx, dy = np.abs(centres - centre).T
        occupied |= (dx < 0.36) & (dy < 0.11)
        leader = ax.annotate(
            formatter(level),
            xy=points[nearest[chosen]],
            xytext=origin + extent * centre,
            va="center",
            ha="center",
            fontsize=8.5,
            color="#152633",
            zorder=15,
            bbox={
                "boxstyle": "round,pad=0.22",
                "fc": "white",
                "ec": "none",
                "alpha": 0.91,
            },
            arrowprops={
                "arrowstyle": "-",
                "lw": 0.8,
                "shrinkB": 0,
                "color": "#152633",
            },
        )
        leader.arrow_patch.set_path_effects(
            [path_effects.withStroke(linewidth=2.1, foreground="white")]
        )


def plot_landscape_surface(
    ax,
    rmsd_r,
    rmsd_p,
    grad_r,
    grad_p,
    z_data,
    step_data=None,
    method="grad_matern",
    rbf_smooth=None,
    cmap="ruhi_diverging",
    show_pts=True,
    variance_threshold=0.05,
    project_path=True,
    extra_points=None,
    n_inducing=None,
    xlim=None,
    ylim=None,
    basis=None,
    auto_thin: bool = False,
    max_surface_points: int = 64,
    surface_fit: SurfaceFitConfig | Mapping[str, Any] | None = None,
    variance_label: Callable[[float], str] | None = None,
    show_variance_contours: bool = True,
    fade_variance_above: float | None = None,
    fade_distance_above: float | None = None,
    color_observations: bool = False,
    observations: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    evaluate_observations: bool = False,
) -> LandscapeSurface:
    """Plot the 2D landscape surface using reaction valley projection.

    If project_path evaluates to True, the plot maps into
    reaction valley coordinates
    (Progress $s$ vs Orthogonal Distance $d$).

    See the RMSD projection in https://doi.org/10.1016/j.mex.2026.103851.
    The method rotates the RMSD plane into reaction progress and orthogonal
    deviation coordinates.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or None
        Pass None to compute the grid, relative variance and distance to data
        without constructing any artists. This lets several views of a
        reaction path share exactly one fitted field.
    rbf_smooth : float or None
        Initial kernel length in the plane's coordinate units for Matérn and
        inverse multiquadric fits. The fitted scale carries over to the grid.
    basis : ProjectionBasis or None
        Pre-computed projection basis. When provided, this basis is used
        instead of computing one from ``rmsd_r``/``rmsd_p``. Pass this
        when the surface data is a subset (e.g. last step only) but the
        basis should come from the full path.
    auto_thin : bool, default False
        If True and the number of observations exceeds
        ``max_surface_points``, subsample for the GP surface fit only
        (first/last + evenly spaced intermediates). Viewport and scatter
        points still use the full cloud. Off by default so callers must
        opt in (dense eOn min movies can otherwise yield non-finite grids).
    max_surface_points : int, default 64
        Cap on fit observations when ``auto_thin`` is True.
    variance_label : callable, optional
        Text of a contour label from the relative variance on the displayed
        grid, scaled from zero at the smallest variance to one at the largest.
    show_variance_contours : bool, default True
        Draw and label the dashed predictive-variance contours. Disabling
        them does not disable ``fade_variance_above`` or variance calculation.
    fade_variance_above : float, optional
        Relative variance level in (0, 1) (the same scale as the labelled
        contours: 0 the smallest variance on the grid, 1 the largest). Where
        the relative variance is above it the surface is faded to the
        background, so the plot does not show a confident surface where the
        model has no data. Default None: no fading (the NEB behaviour).
    fade_distance_above : float, optional
        Distance in the plotted coordinate units. Surface cells farther than
        this from every observation are faded to the background. This gives a
        deterministic data-support mask independent of model uncertainty.
    color_observations : bool
        Colour markers by measured values on the same scale as the fitted field.
    evaluate_observations : bool
        Evaluate the model at all observation coordinates, including points
        omitted from the fit, and compute the distance grid. Off by default.
    observations : tuple of arrays, optional
        Full x, y and measurement vectors for rendering when the caller
        supplies a subset for fitting. Coordinates use the input basis.
    surface_fit : SurfaceFitConfig or mapping, optional
        TOML-friendly config object. When given, overrides *auto_thin* and
        *max_surface_points* (prefer this over ad-hoc kwargs).

    ```{versionadded} 0.1.0
    ```

    ```{versionchanged} 1.1.0
    Added the *project_path* parameter for reaction-valley coordinate projection.
    ```

    ```{versionadded} 1.9.9
    Added *auto_thin* and *max_surface_points*.
    ```

    ```{versionadded} 1.9.10
    Added *surface_fit* (:class:`SurfaceFitConfig` / mapping).
    ```

    ```{versionchanged} 1.14.0
    The default *cmap* is ``ruhi_diverging``. Release 1.14.0 had pointed
    it at ``ruhi_seq``.
    ```
    """
    from rgpycrumbs.surfaces import (
        NYSTROM_N_INDUCING_DEFAULT,
        NYSTROM_THRESHOLD,
        get_surface_model,
        nystrom_paths_needed,
    )

    fit_cfg = SurfaceFitConfig()
    if surface_fit is not None:
        if isinstance(surface_fit, SurfaceFitConfig):
            fit_cfg = surface_fit
        else:
            fit_cfg = SurfaceFitConfig.from_mapping(surface_fit)
        auto_thin = fit_cfg.auto_thin
        max_surface_points = fit_cfg.max_surface_points

    rmsd_r = np.asarray(rmsd_r, dtype=float)
    rmsd_p = np.asarray(rmsd_p, dtype=float)
    z_data = np.asarray(z_data, dtype=float)
    if grad_r is not None:
        grad_r = np.asarray(grad_r, dtype=float)
    if grad_p is not None:
        grad_p = np.asarray(grad_p, dtype=float)
    if step_data is not None:
        step_data = np.asarray(step_data)
    if fade_distance_above is not None:
        fade_distance_above = float(fade_distance_above)
        if not np.isfinite(fade_distance_above) or fade_distance_above <= 0:
            msg = "fade_distance_above must be positive"
            raise ValueError(msg)

    if method.startswith("grad_") and any(
        g is None or not np.isfinite(g).all() for g in (grad_r, grad_p)
    ):
        log.warning("Incomplete gradients. Fitting the measured energies with rbf.")
        method = "rbf"

    n_obs = len(rmsd_r)
    fit_idx = np.arange(n_obs, dtype=int)
    if auto_thin and n_obs > max_surface_points:
        fit_idx = surface_fit_indices(n_obs, max_surface_points)
        log.warning(
            "auto_thin: fitting surface on %d of %d points (max_surface_points=%d)",
            len(fit_idx),
            n_obs,
            max_surface_points,
        )

    fit_r = rmsd_r[fit_idx]
    fit_p = rmsd_p[fit_idx]
    fit_z = z_data[fit_idx]
    fit_grad_r = grad_r[fit_idx] if grad_r is not None else None
    fit_grad_p = grad_p[fit_idx] if grad_p is not None else None
    fit_step = step_data[fit_idx] if step_data is not None else None

    if observations is not None:
        rmsd_r, rmsd_p, z_data = (
            np.asarray(values, dtype=float).reshape(-1) for values in observations
        )
        if not (rmsd_r.size == rmsd_p.size == z_data.size > 0) or not all(
            np.isfinite(values).all() for values in (rmsd_r, rmsd_p, z_data)
        ):
            msg = "Display observations need matching finite x, y, z vectors"
            raise ValueError(msg)

    log.info(f"Generating 2D surface using {method} (Projected: {project_path})...")

    if basis is None and project_path:
        basis = compute_projection_basis(rmsd_r, rmsd_p)

    # --- 1. Grid Setup (Handles both Projection and Standard RMSD) ---
    if project_path:
        s_data, d_data = project_to_sd(rmsd_r, rmsd_p, basis)

        if xlim is not None and ylim is not None:
            # Caller pre-computed the viewport -- build grid to match exactly
            xg_1d = np.linspace(xlim[0], xlim[1], 150)
            yg_1d = np.linspace(ylim[0], ylim[1], 150)
        else:
            s_min, s_max = s_data.min(), s_data.max()
            d_min, d_max = d_data.min(), d_data.max()

            if extra_points is not None and len(extra_points) > 0:
                extra_s, extra_d = project_to_sd(
                    extra_points[:, 0], extra_points[:, 1], basis
                )
                s_min, s_max = min(s_min, extra_s.min()), max(s_max, extra_s.max())
                d_min, d_max = min(d_min, extra_d.min()), max(d_max, extra_d.max())

            s_pad = (s_max - s_min) * 0.1
            xg_1d = np.linspace(s_min - s_pad, s_max + s_pad, 150)
            # Y-grid centered on 0, covering at least the data range
            x_span = xg_1d.max() - xg_1d.min()
            y_half = max(x_span / 2, abs(d_max), abs(d_min)) * 1.1
            # If extra points pushed Y much larger, expand X to match
            if 2 * y_half > x_span:
                x_center = (s_min + s_max) / 2
                xg_1d = np.linspace(x_center - y_half, x_center + y_half, 150)
            yg_1d = np.linspace(-y_half, y_half, 150)

        xg, yg = np.meshgrid(xg_1d, yg_1d)
    else:
        r_min, r_max = rmsd_r.min(), rmsd_r.max()
        p_min, p_max = rmsd_p.min(), rmsd_p.max()
        if extra_points is not None and len(extra_points):
            r_min, r_max = (
                min(r_min, extra_points[:, 0].min()),
                max(r_max, extra_points[:, 0].max()),
            )
            p_min, p_max = (
                min(p_min, extra_points[:, 1].min()),
                max(p_max, extra_points[:, 1].max()),
            )

        # A map can require equal spatial scales even on the unrotated axes.
        r_pad = (r_max - r_min) * 0.1
        p_pad = (p_max - p_min) * 0.1
        if xlim is None:
            xlim = r_min - r_pad, r_max + r_pad
        if ylim is None:
            ylim = p_min - p_pad, p_max + p_pad
        xg_1d = np.linspace(*xlim, 150)
        yg_1d = np.linspace(*ylim, 150)
        xg, yg = np.meshgrid(xg_1d, yg_1d)

    if fit_step is not None:
        actual_nimags = int(np.sum(fit_step == fit_step.max()))
    else:
        actual_nimags = None

    # --- 2. Hyperparameter Optimization (on thinned fit set when auto_thin) ---
    if method == "grad_imq" and len(fit_r) > NYSTROM_THRESHOLD:
        log.warning(
            "More than %d points, switching to Nystrom",
            NYSTROM_THRESHOLD,
        )
        method = method + "_ny"
    if method == "idw":
        # A factory that falls back to a gradient kernel for unknown names
        # cannot establish that inverse-distance interpolation is available.
        try:
            from rgpycrumbs.surfaces import InverseDistanceSurface

            model_class = InverseDistanceSurface
        except ImportError as exc:
            msg = "IDW requires rgpycrumbs.surfaces.InverseDistanceSurface"
            raise ImportError(msg) from exc
    else:
        model_class = get_surface_model(method)
    is_gradient_model = method.startswith("grad_")
    has_scale = is_gradient_model or method in {"matern", "imq"}
    if rbf_smooth is not None and (not np.isfinite(rbf_smooth) or rbf_smooth <= 0):
        msg = "rbf_smooth must be finite and positive"
        raise ValueError(msg)
    hint = rbf_smooth
    h_ls = hint or 0.5
    h_noise = fit_cfg.smoothing

    mask_opt = (
        (fit_step == fit_step.max())
        if fit_step is not None
        else np.ones(len(fit_z), dtype=bool)
    )
    # Build extra kwargs for Nystrom model
    _approx_kwargs = {}
    if "_ny" in method and n_inducing is not None:
        _approx_kwargs["n_inducing"] = n_inducing

    opt_kwargs = {
        "x": np.column_stack([fit_r, fit_p])[mask_opt],
        "y": fit_z[mask_opt],
        "length_scale": hint,
        "smoothing": h_noise,
        "nimags": len(fit_z),
        "optimize": True,
        **_approx_kwargs,
    }
    if is_gradient_model:
        opt_kwargs["gradients"] = np.column_stack([fit_grad_r, fit_grad_p])[mask_opt]

    best_ls, best_noise = h_ls, h_noise
    if fit_cfg.optimize and method != "idw":
        try:
            learner = (
                model_class(**opt_kwargs)
                if is_gradient_model
                else model_class(
                    x_obs=opt_kwargs["x"],
                    y_obs=opt_kwargs["y"],
                    smoothing=opt_kwargs["smoothing"],
                    optimize=opt_kwargs["optimize"],
                    **({"length_scale": hint} if has_scale else {}),
                )
            )
            best_ls = getattr(learner, "ls", getattr(learner, "epsilon", h_ls))
            best_noise = getattr(learner, "noise", getattr(learner, "sm", h_noise))
            if best_ls is None or not np.isfinite(best_ls) or float(best_ls) <= 0.0:
                log.warning("Invalid fitted length scale. Using hint %s", h_ls)
                best_ls = h_ls
            if (
                best_noise is None
                or not np.isfinite(best_noise)
                or float(best_noise) < 0.0
            ):
                best_noise = h_noise
        except Exception as e:
            log.warning("Optimization failed: %s", e)
            best_ls, best_noise = h_ls, h_noise

    # --- 3. Prediction and Variance ---
    if project_path:
        eval_a, eval_b = inverse_sd_to_ab(xg.ravel(), yg.ravel(), basis)
        grid_pts_eval = np.column_stack([eval_a, eval_b])
    else:
        grid_pts_eval = np.column_stack([xg.ravel(), yg.ravel()])

    _grad_stack = np.column_stack([fit_grad_r, fit_grad_p]) if is_gradient_model else None

    # Convergence-based heteroscedastic noise: early (unconverged) NEB steps
    # get higher noise so the GP trusts the converged data more. This allows
    # using all optimization steps for off-path coverage without corrupting
    # the surface fit near the converged path.
    noise_per_obs = None
    if fit_step is not None:
        max_s = int(fit_step.max())
        if max_s > 0:
            last_mask = fit_step == max_s
            last_z = fit_z[last_mask]
            n_imgs = int(last_mask.sum())
            noise_per_obs = np.full(len(fit_z), best_noise)
            for s in np.unique(fit_step[fit_step >= 0]):
                s_mask = fit_step == s
                s_z = fit_z[s_mask]
                if len(s_z) == n_imgs:
                    dev = np.mean(np.abs(s_z - last_z))
                else:
                    dev = 10.0
                noise_per_obs[s_mask] = best_noise + dev

    if is_gradient_model:
        rbf = model_class(
            x=np.column_stack([fit_r, fit_p]),
            y=fit_z,
            gradients=_grad_stack,
            length_scale=best_ls,
            smoothing=best_noise,
            optimize=False,
            nimags=actual_nimags,
            noise_per_obs=noise_per_obs,
            **_approx_kwargs,
        )
    else:
        rbf = model_class(
            x_obs=np.column_stack([fit_r, fit_p]),
            y_obs=fit_z,
            smoothing=best_noise,
            optimize=False,
            **({"length_scale": best_ls} if has_scale else {}),
        )

    zg = np.array(rbf(grid_pts_eval).reshape(xg.shape))
    var_grid = (
        np.array(rbf.predict_var(grid_pts_eval).reshape(xg.shape))
        if hasattr(rbf, "predict_var")
        else None
    )
    if var_grid is not None:
        var_grid = ndimage.gaussian_filter(var_grid, sigma=2)
        span = float(np.ptp(var_grid))
        # Express labels and the uncertainty mask in the same dimensionless units.
        var_grid = (var_grid - var_grid.min()) / span if span > 0 else None

    # --- 4. Plotting ---
    z_finite = zg[np.isfinite(zg)]
    if z_finite.size == 0:
        msg = "Surface prediction produced no finite values for contourf."
        raise ValueError(msg)
    # The measured path, fitted contours and colour bar share a physical scale.
    z_min = min(float(z_finite.min()), float(np.nanmin(z_data)))
    z_max = max(float(z_finite.max()), float(np.nanmax(z_data)))
    if z_min == z_max:
        pad = max(abs(z_min) * 1e-12, 1e-9)
        z_min, z_max = z_min - pad, z_max + pad
    # Resolve weak variation in the fit even when a measured point is far away.
    fit_min, fit_max = float(z_finite.min()), float(z_finite.max())
    z_levels = np.unique(np.linspace(fit_min, fit_max, 32))
    if len(z_levels) < 2:
        z_levels = np.array([z_min, z_max])
    norm = mpl.colors.Normalize(z_min, z_max)

    residuals = support_distance = None
    if evaluate_observations:
        measured = np.column_stack((rmsd_r, rmsd_p))
        residuals = np.asarray(rbf(measured), dtype=float).reshape(-1) - z_data
    if ax is None or evaluate_observations or fade_distance_above is not None:
        support_x = s_data if project_path else rmsd_r
        support_y = d_data if project_path else rmsd_p
        # Bound storage by grid size plus sample count, even for long movies.
        samples = KDTree(np.column_stack((support_x, support_y)))
        support_distance, _ = samples.query(np.stack((xg, yg), axis=-1))

    surface = LandscapeSurface(
        x=xg,
        y=yg,
        relative_variance=var_grid,
        norm=norm,
        values=zg,
        distance=support_distance,
        residuals=residuals,
        method=method,
    )
    please_cite()
    if ax is None:
        return surface

    ax.contourf(
        xg,
        yg,
        zg,
        levels=z_levels,
        norm=norm,
        cmap=cmap,
        alpha=0.75,
        zorder=10,
        extend="both",
    )
    if support_distance is not None:
        if (
            fade_distance_above is not None
            and support_distance.max() > fade_distance_above
        ):
            ax.contourf(
                xg,
                yg,
                support_distance,
                levels=[fade_distance_above, support_distance.max() + 1e-9],
                colors="white",
                alpha=0.78,
                zorder=11,
            )
    if var_grid is not None:
        if fade_variance_above is not None and var_grid.max() > fade_variance_above:
            ax.contourf(
                xg,
                yg,
                var_grid,
                levels=[fade_variance_above, 1.0],
                colors="white",
                alpha=0.78,
                zorder=11,
            )
        if show_variance_contours:
            v_con = ax.contour(
                xg,
                yg,
                var_grid,
                levels=sorted({0.05, variance_threshold, 0.95}),
                colors="black",
                linestyles="dashed",
                linewidths=0.85,
                alpha=0.78,
                zorder=12,
            )
            v_con.set_path_effects(
                [path_effects.withStroke(linewidth=1.7, foreground="white")]
            )
            locations = (s_data, d_data) if project_path else (rmsd_r, rmsd_p)
            refs = None
            if extra_points is not None and len(extra_points):
                refs = extra_points
                if project_path:
                    refs = np.column_stack(
                        project_to_sd(extra_points[:, 0], extra_points[:, 1], basis)
                    )
            _variance_labels(
                ax,
                v_con,
                xg,
                yg,
                np.column_stack(locations),
                variance_label or (lambda x: f"rel. variance {x:.2g}"),
                references=refs,
            )

    if show_pts:
        plot_x = s_data if project_path else rmsd_r
        plot_y = d_data if project_path else rmsd_p

        # When Nystrom is active, fade non-inducing points so the user
        # can see which steps actually feed the surface fit.
        if color_observations:
            ax.scatter(
                plot_x,
                plot_y,
                c=z_data,
                cmap=cmap,
                norm=norm,
                s=24 if len(z_data) < 100 else 8,
                edgecolors="#182a31",
                linewidths=0.55 if len(z_data) < 100 else 0.25,
                zorder=40,
            )
        elif (
            "_ny" in method
            and observations is None
            and step_data is not None
            and actual_nimags is not None
        ):
            n_ind = n_inducing if n_inducing is not None else NYSTROM_N_INDUCING_DEFAULT
            keep = nystrom_paths_needed(n_ind, actual_nimags)
            max_step = step_data.max()
            inducing_mask = step_data >= (max_step - keep + 1)
            # Background (non-inducing) points
            ax.scatter(
                plot_x[~inducing_mask],
                plot_y[~inducing_mask],
                c="k",
                s=8,
                marker=".",
                alpha=0.15,
                zorder=39,
            )
            # Inducing points
            ax.scatter(
                plot_x[inducing_mask],
                plot_y[inducing_mask],
                c="k",
                s=12,
                marker=".",
                alpha=0.6,
                zorder=40,
            )
        else:
            ax.scatter(
                plot_x,
                plot_y,
                c="k",
                s=12,
                marker=".",
                alpha=0.6,
                zorder=40,
            )

    return surface


def plot_landscape_path_overlay(
    ax,
    r,
    p,
    z,
    cmap,
    z_label,
    project_path=True,
    all_r=None,
    all_p=None,
    all_z=None,
    basis=None,
    norm=None,
) -> Any:
    """Overlay the colored path line on the landscape.

    Mapped to the chosen coordinate basis. When ``all_r/all_p/all_z`` arrays
    are provided (all NEB iterations), a triangulated filled contour is drawn
    as the background. Pass the fitted surface's ``norm`` to keep the bar
    and path on the same scale as its filled contours.

    ```{versionadded} 0.1.0
    ```

    ```{versionchanged} 1.1.0
    Added the *project_path* parameter for reaction-valley coordinate projection.
    ```

    ```{versionchanged} 1.6.0
    Added *all_r*, *all_p*, *all_z* for triangulated background contours.
    ```
    """
    if project_path:
        if basis is None:
            basis = compute_projection_basis(r, p)
        plot_x, plot_y = project_to_sd(r, p, basis)
    else:
        plot_x = r
        plot_y = p

    try:
        colormap = plt.get_cmap(cmap)
    except ValueError:
        colormap = plt.get_cmap("ruhi_diverging")

    z = np.asarray(z)
    if norm is None:
        values = z if all_z is None else np.concatenate((z, np.asarray(all_z)))
        norm = mpl.colors.Normalize(np.nanmin(values), np.nanmax(values))

    # --- Triangulated background contours from all iterations ---
    if all_r is not None and all_p is not None and all_z is not None:
        if project_path:
            bg_x, bg_y = project_to_sd(all_r, all_p, basis)
        else:
            bg_x, bg_y = all_r, all_p
        try:
            triang = tri.Triangulation(bg_x, bg_y)
            ax.tricontourf(
                triang,
                all_z,
                levels=20,
                cmap=colormap,
                alpha=0.6,
                norm=norm,
                zorder=5,
            )
            ax.tricontour(
                triang,
                all_z,
                levels=10,
                colors="k",
                alpha=0.15,
                linewidths=0.4,
                zorder=6,
            )
        except (RuntimeError, ValueError):
            log.debug("Degenerate path coordinates prevent triangulation.")

    points = np.array([plot_x, plot_y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    lc = LineCollection(segments, cmap=colormap, norm=norm, zorder=30)

    # Color segments by average Z of endpoints
    lc.set_array((z[:-1] + z[1:]) / 2)
    lc.set_linewidth(3.2)
    lc.set_path_effects(
        [
            path_effects.Stroke(linewidth=5.8, foreground="white"),
            path_effects.Normal(),
        ]
    )
    ax.add_collection(lc)

    ax.scatter(
        plot_x,
        plot_y,
        c=z,
        cmap=colormap,
        norm=norm,
        s=42,
        edgecolors="white",
        linewidths=0.9,
        zorder=40,
    )

    cb = ax.figure.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=colormap),
        ax=ax,
        fraction=0.046,
        pad=0.02,
    )
    cb.set_label(z_label, rotation=270, labelpad=16)
    please_cite("rmsd_map")
    return cb


def plot_mmf_peaks_overlay(
    ax,
    peak_rmsd_r,
    peak_rmsd_p,
    peak_energies,
    project_path=True,
    path_rmsd_r=None,
    path_rmsd_p=None,
    cmap: str = "ruhi_diverging",
) -> None:
    """Overlay MMF (mode-following) refinement peak positions on the landscape.

    Used for OCI-NEB/RONEB visualization to show where dimer refinement
    was applied along the band. Peaks are coloured by energy with ``cmap``,
    by default the ``ruhi_diverging`` map of the landscape itself.

    Parameters
    ----------
    ax
        Matplotlib axes (same as the landscape plot).
    peak_rmsd_r, peak_rmsd_p
        RMSD coordinates of MMF peak structures.
    peak_energies
        Energy values at the peak positions.
    project_path
        Whether to project into (s, d) coordinates.
    path_rmsd_r, path_rmsd_p
        RMSD arrays of the main NEB path, used to define the projection
        basis. Required when ``project_path=True``. If None, falls back
        to computing basis from the peaks themselves (less accurate).

    ```{versionadded} 1.5.0
    ```

    ```{versionchanged} 1.14.0
    Added *cmap*. The default is ``ruhi_diverging``. Release 1.14.0 had
    pointed it at ``ruhi_seq``.
    ```
    """
    if len(peak_rmsd_r) == 0:
        return

    peak_r = np.asarray(peak_rmsd_r)
    peak_p = np.asarray(peak_rmsd_p)
    peak_e = np.asarray(peak_energies)

    if project_path:
        if path_rmsd_r is not None and path_rmsd_p is not None:
            basis = compute_projection_basis(
                np.asarray(path_rmsd_r), np.asarray(path_rmsd_p)
            )
        else:
            basis = compute_projection_basis(peak_r, peak_p)
        plot_x, plot_y = project_to_sd(peak_r, peak_p, basis)
    else:
        plot_x, plot_y = peak_r, peak_p

    ax.scatter(
        plot_x,
        plot_y,
        c="black",
        marker="o",
        s=110,
        alpha=0.75,
        linewidths=0,
        zorder=49,
    )
    ax.scatter(
        plot_x,
        plot_y,
        c=peak_e,
        cmap=cmap,
        marker="o",
        s=48,
        edgecolors="black",
        linewidths=0.8,
        zorder=50,
        label="MMF peaks",
    )


def plot_phase_points_overlay(
    ax,
    rmsd_r,
    rmsd_p,
    *,
    project_path=True,
    path_rmsd_r=None,
    path_rmsd_p=None,
    phase_color="#FF8F00",
    label=None,
) -> None:
    """Overlay a second phase of sampled points on top of the NEB landscape.

    This is intended for OCI-NEB / RONEB refinement trajectories, where the
    main NEB band points are already shown as dark background samples and the
    dimer/MMF phase needs a distinct inner marker to remain legible.
    """
    if len(rmsd_r) == 0:
        return

    phase_r = np.asarray(rmsd_r)
    phase_p = np.asarray(rmsd_p)

    if project_path:
        if path_rmsd_r is not None and path_rmsd_p is not None:
            basis = compute_projection_basis(
                np.asarray(path_rmsd_r), np.asarray(path_rmsd_p)
            )
        else:
            basis = compute_projection_basis(phase_r, phase_p)
        plot_x, plot_y = project_to_sd(phase_r, phase_p, basis)
    else:
        plot_x, plot_y = phase_r, phase_p

    ax.scatter(
        plot_x,
        plot_y,
        c="black",
        s=34,
        alpha=0.75,
        linewidths=0,
        zorder=45,
    )
    ax.scatter(
        plot_x,
        plot_y,
        c=phase_color,
        s=13,
        edgecolors="white",
        linewidths=0.35,
        zorder=46,
        label=label,
    )


def plot_neb_evolution(
    ax,
    step_rmsd_r_list: list[np.ndarray],
    step_rmsd_p_list: list[np.ndarray],
    project_path=True,
    cmap=None,
) -> None:
    """Show NEB band evolution across optimization iterations.

    Older bands are drawn with lower opacity; the final band is most visible.
    All bands are projected using the *final* band's basis so they share
    one consistent coordinate frame.

    Parameters
    ----------
    ax
        Matplotlib axes.
    step_rmsd_r_list
        List of RMSD-R arrays, one per NEB iteration.
    step_rmsd_p_list
        List of RMSD-P arrays, one per NEB iteration.
    project_path
        Whether to project into (s, d) coordinates.
    cmap
        Colormap for fading bands (older = lighter). Default: the entries
        of ``ruhi_seq`` that reach the WCAG 3:1 graphics contrast on the
        axes background, light to dark.

    ```{versionadded} 1.5.0
    ```

    ```{versionchanged} 1.14.0
    The default *cmap* changed from ``Blues`` to contrast-limited ``ruhi_seq``.
    ```
    """
    n_steps = len(step_rmsd_r_list)
    if n_steps == 0:
        return

    if cmap is None:
        colormap = contrast_limited(
            RUHI_SEQUENTIAL, background=ax.get_facecolor()
        ).reversed()
    else:
        colormap = plt.get_cmap(cmap)

    # Use the final band to define the projection basis for all bands
    final_basis = None
    if project_path:
        final_r = np.asarray(step_rmsd_r_list[-1])
        final_p = np.asarray(step_rmsd_p_list[-1])
        final_basis = compute_projection_basis(final_r, final_p)

    pairs = zip(step_rmsd_r_list, step_rmsd_p_list, strict=False)
    for i, (rr_raw, rp_raw) in enumerate(pairs):
        rr = np.asarray(rr_raw)
        rp = np.asarray(rp_raw)

        if project_path:
            px, py = project_to_sd(rr, rp, final_basis)
        else:
            px, py = rr, rp

        alpha = 0.15 + 0.85 * (i / max(n_steps - 1, 1))
        color = colormap(0.3 + 0.7 * (i / max(n_steps - 1, 1)))
        ax.plot(
            px, py, "o-", color=color, alpha=alpha, markersize=2, linewidth=1, zorder=20
        )


def convert_neb_values(values, plot_mode: str, energy_unit: str):
    """Convert NEB values for the active plotted quantity."""

    if plot_mode == "energy":
        return convert_energy(values, energy_unit)
    return convert_energy_curvature(values, energy_unit)


def default_neb_ylabel(plot_mode: str, energy_unit: str) -> str:
    """Return the canonical label for NEB energy-like axes."""

    if plot_mode == "energy":
        return energy_axis_label(energy_unit, label="Relative Energy")
    return eigenvalue_axis_label(energy_unit, label="Lowest Eigenvalue")


def landscape_projection_basis(global_basis, final_r, final_p):
    """Reuse the full-dataset basis whenever projected overlays need one."""

    if global_basis is not None:
        return global_basis
    return compute_projection_basis(final_r, final_p)


def landscape_half_span(
    x_limits,
    final_r,
    final_p,
    additional_atoms_data,
    global_basis,
    *,
    path_pad: float = 1.15,
    min_half: float = 0.02,
    equal_metric: bool = True,
):
    """Symmetric |d| half-span for a projected (s, d) landscape.

    With ``equal_metric=True`` (default), the half-span is at least half the
    *s* window so that ``Δs = Δd`` and ``set_aspect('equal')`` yields a square
    panel where 1 Å of progress matches 1 Å of orthogonal deviation (same RMSD
    metric). Path/overlay markers still expand the span when they exceed that.
    """

    basis = landscape_projection_basis(global_basis, final_r, final_p)
    _s, _d = project_to_sd(np.asarray(final_r), np.asarray(final_p), basis)
    half_span = max(abs(float(_d.max())), abs(float(_d.min())), min_half) * path_pad
    for overlay in additional_atoms_data or []:
        _, add_d = project_to_sd(np.array([overlay.r]), np.array([overlay.p]), basis)
        half_span = max(half_span, abs(float(add_d[0])) * path_pad)
    if equal_metric and x_limits is not None:
        s_half = 0.5 * max(float(x_limits[1] - x_limits[0]), 1e-9)
        half_span = max(half_span, s_half)
    return max(half_span, min_half)


def mark_saddle_point(
    ax,
    x,
    y,
    *,
    label: str = "SP",
    font_size: float = 12.0,
    vline: bool = False,
    annotate: bool = True,
):
    """Draw a high-contrast saddle marker (gold star) on a profile or landscape.

    ``vline`` adds the vertical guide of a profile. The y range of a profile
    then grows until the label ends inside the axes, because the saddle is the
    top of the curve. A landscape keeps its window.
    """

    ax.scatter(
        float(x),
        float(y),
        marker="*",
        s=max(280, int(font_size**2 * 3.2)),
        c=RUHI_COLORS["sunshine"],
        edgecolors="black",
        linewidths=1.8,
        zorder=100,
        label=label,
    )
    if vline:
        ax.axvline(
            float(x),
            color="black",
            linestyle="--",
            linewidth=1.4,
            alpha=0.75,
            zorder=50,
        )
    if annotate:
        text = ax.annotate(
            label,
            xy=(float(x), float(y)),
            xytext=(10, 14),
            textcoords="offset points",
            fontsize=int(font_size * 1.05),
            fontweight="bold",
            color="black",
            zorder=101,
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": "black",
                "linewidth": 0.8,
                "alpha": 0.92,
            },
        )
        if vline:
            _fit_above(ax, text, gap=0.4 * font_size)


def save_plot(output_file, dpi, *, has_strip):
    """Save plots, cropping unused figure canvas (including strip layouts)."""

    # Strips use imshow+Text (not unclipped AnnotationBbox growth), so tight
    # bbox is safe and removes the large whitespace left by equal-aspect
    # landscape axes inside a tall/wide figure.
    del has_strip  # kept for API compatibility with callers
    plt.savefig(
        output_file,
        transparent=False,
        dpi=dpi,
        bbox_inches="tight",
        # Enough pad for vertical axis labels / colorbar titles on equal-aspect
        # (s,d) landscapes; still crops large empty canvas from the figure.
        pad_inches=0.25,
    )


def profile_structure_indices(atoms_list, y_values, plot_structures, plot_mode):
    """Select profile structures to render as a strip payload."""

    if plot_structures == "all":
        return list(range(len(atoms_list)))
    saddle_idx = (
        int(np.argmax(y_values[1:-1]) + 1)
        if plot_mode == "energy"
        else int(np.argmin(y_values))
    )
    return sorted({0, saddle_idx, len(atoms_list) - 1})


def profile_strip_payload(atoms_list, x_values, y_values, plot_structures, plot_mode):
    """Build an ordered strip payload for profile plots."""

    payload = []
    saddle_idx = (
        int(np.argmax(y_values[1:-1]) + 1)
        if plot_mode == "energy" and len(y_values) > 2
        else int(np.argmin(y_values))
    )
    for index in profile_structure_indices(
        atoms_list, y_values, plot_structures, plot_mode
    ):
        if index == 0:
            label = "R"
        elif index == len(atoms_list) - 1:
            label = "P"
        elif index == saddle_idx:
            label = "SP"
        elif plot_structures == "all":
            label = str(index)
        else:
            label = "SP"
        payload.append(
            StructurePlacement(
                atoms=atoms_list[index],
                x=float(x_values[index]),
                label=label,
            )
        )
    return payload


def plot_orca_neb_profile(
    neb_data: Mapping[str, Any] | OrcaNebResult,
    output: Path,
    *,
    width: float = 7.0,
    height: float = 5.0,
    dpi: int = 200,
    energy_unit: str = "eV",
) -> None:
    """Plot ORCA NEB energy profile from OPI-parsed data.

    Parameters
    ----------
    neb_data
        Mapping-like ORCA NEB result from parse_orca_neb()
    output
        Output file path
    width, height
        Figure dimensions in inches
    dpi
        Output resolution

    Example
    -------
    >>> from chemparseplot.parse.orca.neb import parse_orca_neb
    >>> from chemparseplot.plot.neb import plot_orca_neb_profile
    >>> data = parse_orca_neb("job", Path("calc"))
    >>> plot_orca_neb_profile(data, "neb_profile.pdf")
    """
    import matplotlib.pyplot as plt

    payload = _normalize_orca_neb_plot_payload(neb_data, energy_unit)
    energies = payload.energies
    n_images = payload.n_images

    # Create figure
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)

    # Plot energy profile
    image_indices = list(range(n_images))
    ax.plot(image_indices, energies, "o-", linewidth=2, markersize=8)

    _plot_orca_profile_keypoints(
        ax,
        x_values=np.asarray(image_indices, dtype=float),
        energies=energies,
        payload=payload,
        energy_unit=energy_unit,
        reactant_markersize=12,
        product_markersize=12,
        saddle_markersize=12,
    )

    # Labels and formatting
    ax.set_xlabel("Image Index")
    ax.set_ylabel(energy_axis_label(energy_unit))
    ax.set_title("ORCA NEB energy profile")
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        fontsize=9,
        columnspacing=0.9,
        handletextpad=0.3,
    )
    ax.grid(True, alpha=0.3)
    ax.minorticks_on()

    _save_orca_figure(fig, output, dpi=dpi)


def _orca_profile_coordinates(payload):
    """Choose a monotone abscissa and its conjugate force, if measured."""
    if payload.path_length is not None and np.all(np.diff(payload.path_length) > 0):
        return payload.path_length, None, r"Path length ($\AA$)"
    r, p = payload.rmsd_r, payload.rmsd_p
    if r is not None and len(r) > 1 and np.all(np.diff(r) > 0):
        force = None
        if p is not None and payload.grad_r is not None and payload.grad_p is not None:
            # dE/dr along the path includes the motion of the product distance.
            force = -(payload.grad_r + payload.grad_p * np.gradient(p) / np.gradient(r))
        return r, force, r"RMSD from reactant ($\AA$)"
    return np.arange(payload.n_images), None, "Image index"


def plot_orca_neb_energy_profile(
    neb_data: Mapping[str, Any] | OrcaNebResult,
    output: Path,
    *,
    width: float = 5.37,
    height: float = 5.37,
    dpi: int = 200,
    method: str = "hermite",
    smoothing: Any = None,
    energy_unit: str = "eV",
) -> None:
    """Plot ORCA NEB energy profile using existing eOn-style plotting.

    Creates publication-quality energy profile similar to eOn NEB plots.
    Uses the same plotting functions as eOn NEB for consistency.

    Parameters
    ----------
    neb_data
        Mapping-like ORCA NEB result from parse_orca_neb()
    output
        Output file path
    width, height
        Figure dimensions in inches
    dpi
        Output resolution
    method
        Interpolation method: 'hermite' or 'spline'
    smoothing
        Smoothing parameters

    Example
    -------
    >>> from chemparseplot.parse.orca.neb import parse_orca_neb
    >>> from chemparseplot.plot.neb import plot_orca_neb_energy_profile
    >>> data = parse_orca_neb("job", Path("calc"))
    >>> plot_orca_neb_energy_profile(data, "orca_neb_profile.pdf")
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    payload = _normalize_orca_neb_plot_payload(neb_data, energy_unit)
    energies = payload.energies
    rc, f_para, xlabel = _orca_profile_coordinates(payload)

    # Create figure
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    gs = GridSpec(1, 1, figure=fig)
    ax = fig.add_subplot(gs[0])

    color = RUHI_CYCLE[0]
    plot_energy_path(
        ax,
        rc,
        energies,
        f_para,
        color=color,
        alpha=1.0,
        zorder=10,
        method=method,
        smoothing=smoothing,
    )

    _plot_orca_profile_keypoints(
        ax,
        x_values=np.asarray(rc, dtype=float),
        energies=energies,
        payload=payload,
        energy_unit=energy_unit,
        reactant_markersize=10,
        product_markersize=10,
        saddle_markersize=12,
        use_math_text=True,
        zorder=20,
        barrier_zorder=30,
    )

    # Labels and formatting
    ax.set_xlabel(xlabel)
    ax.set_ylabel(energy_axis_label(energy_unit))
    ax.set_title("ORCA NEB energy profile")
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        fontsize=9,
        columnspacing=0.9,
        handletextpad=0.3,
    )
    ax.grid(True, alpha=0.3, linestyle="--")
    ax.minorticks_on()

    _save_orca_figure(fig, output, dpi=dpi)


def plot_orca_neb_landscape(
    neb_data: Mapping[str, Any] | OrcaNebResult,
    output: Path,
    *,
    width: float = 5.37,
    height: float = 5.37,
    dpi: int = 200,
    method: str = "grad_matern",
    project_path: bool = True,
    energy_unit: str = "eV",
) -> None:
    """Plot ORCA NEB 2D landscape using existing eOn-style plotting.

    Creates publication-quality landscape plot similar to eOn NEB plots.
    Uses the same plotting functions as eOn NEB for consistency.

    Parameters
    ----------
    neb_data
        Mapping-like ORCA NEB result from parse_orca_neb()
    output
        Output file path
    width, height
        Figure dimensions in inches
    dpi
        Output resolution
    method
        Surface interpolation method
    project_path
        Whether to project into reaction valley coordinates

    Example
    -------
    >>> from chemparseplot.parse.orca.neb import parse_orca_neb
    >>> from chemparseplot.plot.neb import plot_orca_neb_landscape
    >>> data = parse_orca_neb("job", Path("calc"))
    >>> plot_orca_neb_landscape(data, "orca_neb_landscape.pdf")
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    payload = _normalize_orca_neb_plot_payload(neb_data, energy_unit)
    if payload.rmsd_r is None or payload.rmsd_p is None:
        msg = (
            "RMSD coordinates required for landscape plot. "
            "Re-run ORCA calculation with geometry output enabled."
        )
        raise ValueError(msg)

    rmsd_r = payload.rmsd_r
    rmsd_p = payload.rmsd_p

    # Create figure
    fig = plt.figure(figsize=(width, height), dpi=dpi)
    gs = GridSpec(1, 1, figure=fig)
    ax = fig.add_subplot(gs[0])

    # Get theme
    from chemparseplot.plot.theme import get_theme

    theme = get_theme("ruhi")
    cmap = theme.cmap_landscape

    # Plot 2D landscape surface using same function as eOn
    surface = plot_landscape_surface(
        ax,
        rmsd_r,
        rmsd_p,
        payload.grad_r,
        payload.grad_p,
        payload.energies,
        method=method,
        cmap=cmap,
        show_pts=True,
        project_path=project_path,
    )

    # Overlay path using same function as eOn
    plot_landscape_path_overlay(
        ax,
        rmsd_r,
        rmsd_p,
        payload.energies,
        cmap=cmap,
        z_label=energy_axis_label(energy_unit),
        project_path=project_path,
        norm=surface.norm,
    )

    # Labels and formatting
    if project_path:
        ax.set_xlabel(r"Reaction progress $s$ ($\AA$)")
        ax.set_ylabel(r"Orthogonal deviation $d$ ($\AA$)")
        ax.set_title("ORCA NEB Reaction Landscape")
    else:
        ax.set_xlabel(r"RMSD from Reactant ($\AA$)")
        ax.set_ylabel(r"RMSD from Product ($\AA$)")
        ax.set_title("ORCA NEB RMSD Landscape")

    ax.grid(True, alpha=0.3, linestyle="--")
    ax.minorticks_on()

    _save_orca_figure(fig, output, dpi=dpi)


def _normalize_orca_neb_plot_payload(
    neb_data: Mapping[str, Any] | OrcaNebResult,
    energy_unit: str,
) -> _OrcaNebPlotPayload:
    """Normalize ORCA NEB inputs for plotting entrypoints."""

    typed_result = (
        neb_data
        if isinstance(neb_data, OrcaNebResult)
        else OrcaNebResult.from_mapping(neb_data)
    )

    energies = convert_energy(np.asarray(typed_result.energies), energy_unit)
    if energies.size == 0:
        msg = "No energy data in neb_data"
        raise ValueError(msg)

    if energies.ndim != 1 or not np.isfinite(energies).all():
        msg = "ORCA energies must be a finite vector"
        raise ValueError(msg)
    if typed_result.n_images != len(energies):
        msg = "ORCA image count does not match the energies"
        raise ValueError(msg)
    for field in ("path_length", "rmsd_r", "rmsd_p", "grad_r", "grad_p"):
        values = getattr(typed_result, field)
        if values is not None and np.shape(values) != energies.shape:
            msg = f"Expected one {field} per ORCA image"
            raise ValueError(msg)

    def _maybe_energy(values: np.ndarray | None) -> np.ndarray | None:
        if values is None:
            return None
        return convert_energy(values, energy_unit)

    return _OrcaNebPlotPayload(
        energies=energies,
        n_images=int(typed_result.n_images or len(energies)),
        barrier_forward=typed_result.barrier_forward,
        path_length=typed_result.path_length,
        rmsd_r=typed_result.rmsd_r,
        rmsd_p=typed_result.rmsd_p,
        grad_r=_maybe_energy(typed_result.grad_r),
        grad_p=_maybe_energy(typed_result.grad_p),
    )


def _orca_saddle_index(energies: np.ndarray) -> int | None:
    """Return the internal saddle index for a NEB profile, if any."""

    if len(energies) < 3:
        return None
    saddle_idx = int(np.argmax(energies))
    if saddle_idx in {0, len(energies) - 1}:
        return None
    return saddle_idx


def _annotate_orca_barrier(
    ax,
    *,
    x: float,
    y: float,
    barrier_forward: float | None,
    energy_unit: str,
    use_math_text: bool = False,
    zorder: int | None = None,
) -> None:
    """Annotate the forward barrier on an ORCA NEB profile plot."""

    if barrier_forward is None or barrier_forward <= 0:
        return

    converted = convert_energy([barrier_forward], energy_unit)[0]
    text = (
        f"$\\Delta E^\\ddagger = {converted:.2f}$ {energy_unit}"
        if use_math_text
        else f"ΔE‡ = {converted:.2f} {energy_unit}"
    )
    ax.margins(y=0.25)
    annotation_kwargs = {"fontsize": 10 if not use_math_text else 9}
    if zorder is not None:
        annotation_kwargs["zorder"] = zorder
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(0.5, 0.96),
        textcoords="axes fraction",
        ha="center",
        va="top",
        arrowprops={"arrowstyle": "->", "color": "black", "lw": 1.5},
        **annotation_kwargs,
    )


def _plot_orca_profile_keypoints(
    ax,
    *,
    x_values: np.ndarray,
    energies: np.ndarray,
    payload: _OrcaNebPlotPayload,
    energy_unit: str,
    reactant_markersize: float,
    product_markersize: float,
    saddle_markersize: float,
    use_math_text: bool = False,
    zorder: int | None = None,
    barrier_zorder: int | None = None,
) -> int | None:
    """Plot reactant/product/saddle markers for ORCA NEB profile-like plots."""

    if len(energies) < 2:
        return None

    plot_kwargs = {}
    if zorder is not None:
        plot_kwargs["zorder"] = zorder

    ax.plot(
        x_values[0],
        energies[0],
        "o",
        color=RUHI_COLORS["sky"],
        markersize=reactant_markersize,
        label="Reactant",
        **plot_kwargs,
    )
    ax.plot(
        x_values[-1],
        energies[-1],
        "o",
        color=RUHI_COLORS["magenta"],
        markersize=product_markersize,
        label="Product",
        **plot_kwargs,
    )

    saddle_idx = _orca_saddle_index(energies)
    if saddle_idx is None:
        return None

    ax.plot(
        x_values[saddle_idx],
        energies[saddle_idx],
        "s",
        color=RUHI_COLORS["sunshine"],
        markeredgecolor="black",
        markersize=saddle_markersize,
        label="Highest image",
        **plot_kwargs,
    )
    _annotate_orca_barrier(
        ax,
        x=float(x_values[saddle_idx]),
        y=float(energies[saddle_idx]),
        barrier_forward=payload.barrier_forward,
        energy_unit=energy_unit,
        use_math_text=use_math_text,
        zorder=barrier_zorder,
    )
    return saddle_idx


def _save_orca_figure(fig, output: Path, *, dpi: int) -> None:
    """Save an ORCA plotting figure with the standard settings."""

    output = Path(output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
