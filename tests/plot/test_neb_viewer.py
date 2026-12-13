# SPDX-License-Identifier: MIT
"""The HTML companion must expose exactly the measured band, including atom labels."""

import base64
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest
from ase import Atoms

from chemparseplot.plot.neb_map import MapReference, fit_neb_map, plot_neb_map
from chemparseplot.plot.neb_viewer import write_neb_explorer


def _example():
    atoms = []
    for x in (1.5, 2.5, 1.65):
        image = Atoms("O4", positions=[[0, 0, 0], [x, 0, 0], [1.5, 1.5, 0], [0, 1.5, 0]])
        image.set_array("atom_id", np.array([4, 97, 30, 2]))
        atoms.append(image)
    label = "</script><script>1</script>"
    view = fit_neb_map(
        [0, 0.41, 0.5],
        [0.5, 0.46, 0],
        [-4, -3.3210987654, -4.0222222222],
        references=[MapReference(label, 0.35, 0.46, atoms[1])],
        rbf_smooth=0.25,
        surface_fit={"optimize": False, "smoothing": 0.01},
    )
    return atoms, view


def test_portable_data_and_escaped_text(tmp_path):
    atoms, view = _example()
    name = view.references[0].label
    path = write_neb_explorer(
        tmp_path / "view.html",
        view,
        atoms,
        title=name,
        energy_unit=name,
        color_by_id=True,
        contact_cutoff=2.0,
    )
    text = path.read_text(encoding="utf-8")
    assert name not in text
    assert "&lt;/script&gt;&lt;script&gt;1&lt;/script&gt;" in text
    assert text.count('<th scope="row">') == len(atoms)
    raw = text.split('id="pathData">', 1)[1].split("</script>", 1)[0]
    packet = json.loads(raw)
    assert packet["references"][0]["label"] == packet["unit"] == name
    np.testing.assert_array_equal(packet["samples"], view.samples)
    np.testing.assert_array_equal(packet["points"], view.positions)
    np.testing.assert_array_equal(packet["energy"], view.energy)
    assert packet["peak"] == 1
    assert len(base64.b64decode(packet["grid"])) == 3 * view.field.values.size
    assert packet["labels"] == ["4", "97", "30", "2"]
    assert len({tuple(c) for c in packet["colors"]}) == 4
    first, peak, end = packet["frames"]
    assert first["rings"] == end["rings"] == {"4": 1}
    assert peak["rings"] == {}
    assert peak["left"] == end["entered"] == [["4", "97"]]
    for frame, image in zip(packet["frames"], atoms, strict=True):
        xyz = np.asarray(frame["positions"])
        distances = np.linalg.norm(xyz[None] - xyz[:, None], axis=2)
        np.testing.assert_allclose(distances, image.get_all_distances(), atol=1e-12)


def test_printed_site_key_matches_the_identifiers():
    atoms, view = _example()
    fig = plot_neb_map(view, atoms, color_by_id=True)
    try:
        assert [x.get_text() for x in fig.legends[0].get_texts()] == [
            "4",
            "97",
            "30",
            "2",
        ]
    finally:
        plt.close(fig)


def test_invalid_site_ids_do_not_replace_an_export(tmp_path):
    atoms, view = _example()
    path = tmp_path / "view.html"
    path.write_text("keep", encoding="utf-8")
    for image in atoms:
        image.arrays["atom_id"][1] = 4
    with pytest.raises(ValueError, match="unique"):
        write_neb_explorer(path, view, atoms, color_by_id=True)
    assert path.read_text(encoding="utf-8") == "keep"
