# SPDX-License-Identifier: MIT
"""Portable, keyboard-operable views of an evaluated NEB band."""

from __future__ import annotations

import base64
import hashlib
import html
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from chemparseplot import __version__, citation_bibtex, please_cite
from chemparseplot._geometry import pairwise_distances, row_norms
from chemparseplot.parse.eon.contacts import _identity, band_contacts
from chemparseplot.plot.neb_map import (
    _TERRAIN,
    BandMap,
    _check_path,
    _field_display,
    _geometry_view,
    _names,
    _site_colors,
    _variance_lines,
    plot_neb_map,
)


def _atoms(data, atoms, cutoff, color_by_id):
    frames, colors, radii, limits = _geometry_view(atoms, reference=data.highest)
    ids, _ = _identity(atoms[0])
    labels = list(map(str, ids))
    indices = {label: i for i, label in enumerate(ids)}
    if color_by_id:
        colors = _site_colors(atoms[0])
    graph = None if cutoff is None else band_contacts(atoms, cutoff=cutoff)
    geometries = []
    for i, frame in enumerate(frames):
        if graph is None:
            distance = pairwise_distances(frame.positions)
            pairs = np.argwhere(np.triu((distance > 0) & (distance < limits), 1)).tolist()
            note = {}
        else:
            record = graph[i]
            pairs = [[indices[a], indices[b]] for a, b in record.pairs]
            note = {
                "count": len(pairs),
                "rings": record.rings,
                "entered": [(str(a), str(b)) for a, b in record.entered],
                "left": [(str(a), str(b)) for a, b in record.left],
            }
            # A contact across a periodic face must not become a long stick
            # through the cell. The contact table retains the full graph.
            if pairs:
                a, b = np.asarray(pairs).T
                lengths = row_norms(frame.positions[a] - frame.positions[b])
                pairs = [p for p, d in zip(pairs, lengths, strict=True) if d <= cutoff]
        geometries.append({"positions": frame.positions.tolist(), "links": pairs, **note})
    return {
        "symbols": frames[0].get_chemical_symbols(),
        "labels": labels,
        "radii": radii.tolist(),
        "colors": [[round(v * 255) for v in to_rgb(color)] for color in colors],
        "frames": geometries,
        "cutoff": cutoff,
        "by_id": color_by_id,
        "periodic": any(a.pbc.any() for a in atoms),
    }


def _values(data, cmap):
    z, alpha, norm = _field_display(data)
    levels = 65535
    # Only the colour mesh is quantised. Path observations retain the
    # original float values and supply both the readouts and the profile.
    grid = np.empty((*z.shape, 3), dtype=np.uint8)
    quantised = np.rint(norm(z).filled(0) * levels).astype(np.uint16)
    grid[..., 0] = quantised >> 8
    grid[..., 1] = quantised & 255
    grid[..., 2] = np.rint(np.where(z.mask, 0, alpha) * 255).astype(np.uint8)
    palette = mpl.colormaps.get_cmap(cmap) if cmap is not None else _TERRAIN
    colors = palette(np.linspace(0, 1, 256), bytes=True)[:, :3].tolist()
    field = data.field
    return {
        "grid": base64.b64encode(grid.tobytes()).decode("ascii"),
        "shape": z.shape,
        "limits": [field.x.min(), field.x.max(), field.y.min(), field.y.max()],
        "scale": [norm.vmin, norm.vmax],
        "colorscale": colors,
        "method": field.method,
        "contours": [
            {"level": level, "dash": pattern, "vertices": points.round(9).tolist()}
            for level, pattern, points in _variance_lines(field)
        ],
        "radius": data.support_radius,
        "points": data.positions.tolist(),
        "samples": data.samples.tolist(),
        "energy": data.energy.tolist(),
        "peak": data.highest,
        "references": [
            {"label": ref.label, "point": point.tolist()}
            for ref, point in zip(data.references, data.reference_xy, strict=True)
        ],
    }


def write_neb_explorer(
    destination: str | Path,
    data: BandMap,
    atoms,
    *,
    title: str = "Nudged elastic band",
    energy_unit: str = "eV",
    contact_cutoff: float | None = None,
    color_by_id: bool = False,
    cmap=None,
) -> Path:
    """Save a self-contained HTML explorer for a fitted map and its final band.

    Move through the measured images using the slider, the graph or the
    keyboard. Drag a molecular view to rotate all geometries in the same
    frame. The optional contact cutoff (angstrom) uses the d-SEAMS graph
    and retains atom IDs in the change list. Without it, molecular sticks
    follow the same geometric convention as the printed map. For up to
    eight atoms, use ``color_by_id`` to distinguish sites of the same element.

    Values in ``data`` must already be in the requested energy unit.
    The document contains all measured geometries and plotted coordinates.
    Share it only where those data may be shared.
    """
    _check_path(data, atoms)
    axes, names = _names(data.projected)
    packet = _values(data, cmap)
    packet.update(_atoms(data, atoms, contact_cutoff, color_by_id))
    packet.update(axes=axes, names=names, unit=energy_unit)
    # Script elements are parsed as HTML even when the type is application/json.
    payload = json.dumps(packet, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    rows = "".join(
        f'<tr><th scope="row">{i}</th><td>{x:.7g}</td>'
        f"<td>{y:.7g}</td><td>{z:.8g}</td></tr>"
        for i, ((x, y), z) in enumerate(zip(data.positions, data.energy, strict=True))
    )
    template = Path(__file__).with_name("neb_viewer.html").read_text(encoding="utf-8")
    fields = {
        "title": html.escape(str(title)),
        "unit": html.escape(str(energy_unit)),
        "first": axes[0],
        "second": axes[1],
        "rows": rows,
        "data": payload,
    }
    parts = template.split("@@")
    document = "".join(fields[part] if i % 2 else part for i, part in enumerate(parts))
    path = Path(destination)
    path.write_text(document, encoding="utf-8")
    please_cite("rmsd_map")
    return path


def write_neb_atlas(
    destination: str | Path,
    data: BandMap,
    atoms,
    *,
    title: str = "Nudged elastic band",
    energy_unit: str = "eV",
    contact_cutoff: float | None = None,
    color_by_id: bool = False,
    cmap=None,
    include_bibtex: bool = True,
) -> Path:
    """Publish the plan, relief, viewer and numerical data from one fitted map.

    Supply a new directory. Its index.html contains the final geometries.
    The print PDFs, full-size PNGs and light and dark web previews share
    one fitted field. Both plan and height have -web.png and -web-dark.png
    previews.
    path.csv contains measured images, field.npz preserves the entire grid
    without display fading. The manifest includes SHA-256 digests, units and
    the highest interior image. references.bib lists the methods recorded by
    chemparseplot in this process. No network connection is required.
    """
    output = Path(destination)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    images = list(atoms)
    _check_path(data, images)
    labels, axes = _names(data.projected)
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "atlas"
        stage.mkdir()
        style = {
            "title": title,
            "energy_unit": energy_unit,
            "color_by_id": color_by_id,
            "cmap": cmap,
        }
        write_neb_explorer(
            stage / "index.html", data, images, contact_cutoff=contact_cutoff, **style
        )
        for stem, height in (("plan", False), ("height", True)):
            fig = plot_neb_map(data, images, show_height=height, **style)
            try:
                fig.savefig(stage / f"{stem}.pdf", dpi=210)
                fig.savefig(stage / f"{stem}.png", dpi=200)
                fig.savefig(stage / f"{stem}-web.png", dpi=108, facecolor="auto")
            finally:
                plt.close(fig)
            fig = plot_neb_map(
                data, images, show_height=height, theme="ruhi-dark", **style
            )
            try:
                fig.savefig(stage / f"{stem}-web-dark.png", dpi=108, facecolor="auto")
            finally:
                plt.close(fig)

        np.savetxt(
            stage / "path.csv",
            np.column_stack((np.arange(len(images)), data.positions, data.energy)),
            delimiter=",",
            header=",".join(("image", *axes, "energy")),
            comments="",
            fmt=["%d", "%.17g", "%.17g", "%.17g"],
        )
        field = data.field
        arrays = {
            "x": field.x,
            "y": field.y,
            "prediction": field.values,
            "relative_variance": field.relative_variance,
            "distance": field.distance,
            "samples": data.samples,
        }
        np.savez_compressed(
            stage / "field.npz", **{k: v for k, v in arrays.items() if v is not None}
        )
        if include_bibtex:
            (stage / "references.bib").write_text(citation_bibtex(), encoding="utf-8")
        manifest = {
            "title": title,
            "chemparseplot": __version__,
            "method": field.method,
            "axes": dict(zip(axes, labels, strict=True)),
            "length_unit": "angstrom",
            "energy_unit": energy_unit,
            "contact_cutoff": contact_cutoff,
            "support_radius": data.support_radius,
            "images": len(images),
            "samples": len(data.samples),
            "highest_interior_image": data.highest,
            "sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(stage.iterdir())
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return output
