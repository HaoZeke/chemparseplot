# SPDX-License-Identifier: MIT
"""Orthographic sphere images from Cartesian sites, using NumPy and Matplotlib.

The eye looks down the positive z axis towards the origin. Positive y goes
up the page. A shared field width keeps a trajectory at a fixed scale.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgba_array

from chemparseplot import please_cite
from chemparseplot._numerics import blue_norm2, blue_norm2_rows


def _draw_sticks(centers, radii, palette, pairs, radius, pixels, zbuffer, key, half):
    """Intersect the viewing rays with finite cylinders capped by the atom balls."""
    edges = np.asarray(list(pairs))
    if not edges.size:
        return
    if (
        edges.shape[1:] != (2,)
        or not np.issubdtype(edges.dtype, np.integer)
        or edges.min() < 0
        or edges.max() >= len(centers)
        or np.any(edges[:, 0] == edges[:, 1])
    ):
        msg = "Bonds must be pairs of distinct, zero-based atom indices"
        raise ValueError(msg)
    if not np.isfinite(radius) or not 0 < radius <= radii[edges].min():
        msg = "Bond radius must be positive and fit inside both atoms"
        raise ValueError(msg)

    n = len(zbuffer)
    for i, j in edges:
        a, b = centers[i], centers[j]
        dx, dy, dz = b - a
        span = np.hypot(dx, dy)
        if span <= np.finfo(float).eps:
            # Looking along the axis, both ends lie under an atom.
            continue
        length = np.hypot(span, dz)
        x0, y0 = np.maximum(0, np.ceil(np.minimum(a, b)[:2] - radius)).astype(int)
        x1, y1 = np.minimum(n, np.floor(np.maximum(a, b)[:2] + radius) + 1).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        along = ((xx - a[0]) * dx + (yy - a[1]) * dy) / span
        across = ((yy - a[1]) * dx - (xx - a[0]) * dy) / span
        rise = np.sqrt(np.maximum(radius**2 - across**2, 0))
        # Near intersection in the plane normal to the stick axis. The
        # closest point on that axis locates the split between elements.
        fraction = (along + rise * dz / length) / span
        depth = a[2] + (along * dz + rise * length) / span
        tile = zbuffer[y0:y1, x0:x1]
        visible = (
            (np.abs(across) <= radius)
            & (fraction >= 0)
            & (fraction <= 1)
            & (depth > tile)
        )
        if not visible.any():
            continue
        tile[visible] = depth[visible]
        side = across[visible] / (radius * span)
        slope = -rise[visible] * dz / (length * radius * span)
        normals = np.column_stack(
            (
                dx * slope - dy * side,
                dy * slope + dx * side,
                rise[visible] * span / (radius * length),
            )
        )
        diffuse = 0.18 + 0.82 * np.maximum(0, normals @ key)
        glint = 0.28 * np.maximum(0, normals @ half) ** 28
        midpoint = 0.5
        atom = np.where(fraction[visible] < midpoint, i, j)
        base = palette[atom, :3] ** 2.2
        linear = diffuse[:, None] * base + glint[:, None]
        block = pixels[y0:y1, x0:x1]
        block[visible, :3] = np.minimum(1, linear) ** (1 / 2.2)
        block[visible, 3] = 1


def render_spheres(
    positions,
    *,
    radii=0.5,
    colors="#57b2bf",
    size: int = 480,
    width: float | None = None,
    samples: int = 2,
    bonds=(),
    bond_radius: float = 0.095,
) -> np.ndarray:
    """Return a float32 straight-alpha RGBA image of opaque spheres and optional sticks.

    Supply a radius and color for each site or broadcast one value to
    every site. Positions and radii share units. The view is centered on
    the arithmetic mean. A specified width crops to a square of that side.
    Each pixel samples a ``samples`` by ``samples`` grid. Lighting is for
    depth perception and carries no physical quantity.

    Supply zero-based atom pairs as ``bonds`` to draw cylinders of radius
    ``bond_radius`` in the same units. The two halves take the endpoint
    colours. Spheres and sticks share the same per-sample depth buffer.
    """
    xyz = np.asarray(positions, dtype=float)
    if xyz.shape[1:] != (3,) or not xyz.size or not np.isfinite(xyz).all():
        msg = "Expected a nonempty finite (n, 3) table of positions"
        raise ValueError(msg)
    r = np.broadcast_to(np.asarray(radii, dtype=float), (len(xyz),))
    if not np.isfinite(r).all() or np.any(r <= 0):
        msg = "Sphere radii must be finite and positive"
        raise ValueError(msg)
    if not all(
        isinstance(value, (int, np.integer)) and value >= 1 for value in (samples, size)
    ):
        msg = "Image size and samples must be positive integers"
        raise ValueError(msg)
    palette = np.broadcast_to(to_rgba_array(colors), (len(xyz), 4))
    if not np.isfinite(palette).all() or np.any(palette[:, 3] != 1):
        msg = "Supply an opaque color for every site"
        raise ValueError(msg)
    xyz = xyz - xyz.mean(axis=0)
    if width is None:
        width = 2.12 * np.max(np.abs(xyz[:, :2]) + r[:, None])
    if not np.isfinite(width) or width <= 0:
        msg = "View width must be finite and positive"
        raise ValueError(msg)

    n = size * samples
    scale = n / width
    centers = xyz * scale
    centers[:, 1] *= -1
    centers[:, :2] += n / 2 - 0.5
    radii_px = r * scale
    zbuffer = np.full((n, n), -np.inf)
    pixels = np.zeros((n, n, 4), dtype=np.float32)
    # A key above and to the left, a soft blue rim and a broad fill.
    key = np.array([-0.44, -0.65, 0.62])
    key /= blue_norm2(key)
    half = key + np.array([0, 0, 1])
    half /= blue_norm2(half)
    _draw_sticks(
        centers, radii_px, palette, bonds, bond_radius * scale, pixels, zbuffer, key, half
    )
    for index in np.argsort(-centers[:, 2], kind="stable"):
        x, y, z = centers[index]
        radius = radii_px[index]
        x0, x1 = max(0, int(np.ceil(x - radius))), min(n, int(np.floor(x + radius)) + 1)
        y0, y1 = max(0, int(np.ceil(y - radius))), min(n, int(np.floor(y + radius)) + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        nx = (xx - x) / radius
        ny = (yy - y) / radius
        nz2 = 1 - nx * nx - ny * ny
        nz = np.sqrt(np.maximum(nz2, 0))
        depth = z + radius * nz
        tile = zbuffer[y0:y1, x0:x1]
        visible = (nz2 >= 0) & (depth > tile)
        if not visible.any():
            continue
        tile[visible] = depth[visible]
        # An analytic ray/sphere intersection resolves overlaps within
        # each tile. Nearby sites shade the inward-facing hemisphere.
        delta = centers - centers[index]
        distance = blue_norm2_rows(delta)
        close = (distance > 0) & (distance < 1.65 * (radius + radii_px))
        shade = np.zeros_like(nz)
        for neighbor in np.flatnonzero(close):
            dx, dy, dz = delta[neighbor] / distance[neighbor]
            facing = np.maximum(0, nx * dx + ny * dy + nz * dz)
            shade += facing**4 * (radii_px[neighbor] / distance[neighbor]) ** 2
        ambient = np.exp(-2.4 * shade)
        diffuse = np.maximum(0, nx * key[0] + ny * key[1] + nz * key[2])
        glint = np.maximum(0, nx * half[0] + ny * half[1] + nz * half[2]) ** 38
        rim = (1 - nz) ** 3 * (0.65 + 0.35 * nx)
        light = (0.18 + 0.95 * diffuse) * ambient
        color = palette[index, :3] ** 2.2
        linear = light[..., None] * color
        linear += (0.48 * glint * ambient)[..., None]
        linear += rim[..., None] * np.array([0.11, 0.17, 0.21])
        block = pixels[y0:y1, x0:x1]
        block[visible, :3] = np.clip(linear[visible], 0, 1) ** (1 / 2.2)
        block[visible, 3] = 1

    # Composite samples on a transparent ground, then unpremultiply.
    rgba = pixels.reshape(size, samples, size, samples, 4).mean(axis=(1, 3))
    alpha = rgba[..., 3:]
    np.divide(rgba[..., :3], alpha, out=rgba[..., :3], where=alpha > 0)
    please_cite()
    return rgba
