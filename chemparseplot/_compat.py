"""Optional dependency helpers using public ``rgpycrumbs.api`` without private ``_aux`` imports."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path
from types import ModuleType


def import_from_parent_env(module_name: str) -> ModuleType:
    """Import an optional module from the active environment or parent conda/venv site-packages.

    Tries standard ``importlib.import_module`` first, then probes standard
    ``CONDA_PREFIX`` / ``VIRTUAL_ENV`` site-packages paths if present, and
    finally delegates to the public ``rgpycrumbs.api.ensure_import`` when
    ``rgpycrumbs`` is installed.
    """
    try:
        return importlib.import_module(module_name)
    except ImportError:
        pass

    for env_var in ("CONDA_PREFIX", "VIRTUAL_ENV"):
        prefix = os.environ.get(env_var)
        if not prefix:
            continue
        lib_dir = Path(prefix) / "lib"
        if not lib_dir.is_dir():
            continue
        for site in sorted(lib_dir.glob("python*/site-packages")):
            site_str = str(site)
            if site_str not in sys.path:
                sys.path.insert(0, site_str)
                try:
                    return importlib.import_module(module_name)
                except ImportError:
                    pass

    from rgpycrumbs.api import ensure_import

    return ensure_import(module_name)
