# SPDX-License-Identifier: MIT
"""The public BibTeX entry is available on an ordinary package import."""

import pytest

import chemparseplot


@pytest.mark.pure
def test_package_citation_has_software_doi():
    entry = chemparseplot.citation_bibtex()
    assert "@software{goswami_chemparseplot," in entry
    assert "10.5281/zenodo.18529752" in entry
