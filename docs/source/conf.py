"""Settings of the manual. CITATION.cff and meerkat.toml give the rest."""

extensions = [
    "sphinx_ookcite",
    "autodoc2",
    "myst_nb",
    "sphinx.ext.viewcode",
    "sphinxcontrib.mermaid",
    "meerkat.sphinx_site",
]

ookcite_collections = {"eon": "vHUlEf95XzN2"}
myst_enable_extensions = [
    "fieldlist",
    "dollarmath",
    "colon_fence",  # ::: {note} style fences for design/admonitions
    "attrs_block",
]
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "rgpycrumbs": ("https://rgpycrumbs.rgoswami.me", None),
    "pychum": ("https://pychum.rgoswami.me", None),
    "eon": ("https://eondocs.org", None),
}

html_theme_options = {
    "accent_color": "cyan",
    "og_image_url": "https://chemparseplot.rgoswami.me/_images/cage-web.png",
}

autodoc2_render_plugin = "myst"
autodoc2_packages = ["../../chemparseplot"]

# A name that a module exports again links to the module that defines it.
viewcode_follow_imported_members = False

# Each viewer is a page of its own.
html_extra_path = [
    f"_figures/interactive/{name}.html"
    for name in ("diels-alder", "pentamer", "bicyclobutane", "grignard", "cycloaddition")
]

meerkat_nav_links = [
    {
        "title": "PyPI",
        "url": "https://pypi.org/project/chemparseplot/",
        "external": True,
    },
]
