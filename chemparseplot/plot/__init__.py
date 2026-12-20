# SPDX-FileCopyrightText: 2023-present Rohit Goswami <rog32@hi.is>
#
# SPDX-License-Identifier: MIT

from chemparseplot.plot.theme import (
    RUHI_COLORS,
    RUHI_THEME,
    PlotTheme,
    get_theme,
    publication_style,
    setup_global_theme,
    setup_publication_theme,
)

__all__ = [
    "RUHI_COLORS",
    "RUHI_THEME",
    "PlotTheme",
    "get_theme",
    "publication_style",
    "setup_global_theme",
    "setup_publication_theme",
]


# Lazy imports for submodules with heavy deps (cmcrameri, pint, etc.)
def __getattr__(name):
    import importlib

    lazy_submodules = {
        "geomscan",
        "structs",
        "chemgp",
        "optimization",
        "landscape",
        "landfold",
        "fes",
        "representation",
        "representer",
        "molecule",
        "spectral_instanton",
        "spheres",
        "disconnectivity",
        "descriptor",
        "rings",
        "surrogate",
        "qmcpack",
    }
    if name in lazy_submodules:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    if name == "ureg":
        from chemparseplot.units import ureg as _ureg

        _ureg.setup_matplotlib(True)
        _ureg.mpl_formatter = "{:~P}"
        globals()[name] = _ureg
        return _ureg
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)
