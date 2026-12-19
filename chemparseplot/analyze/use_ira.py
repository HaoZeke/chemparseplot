"""Match the structures in archived saddle search comparisons."""

from __future__ import annotations

from importlib import import_module


def _ira():
    # A uv script can inherit the native bindings from its Pixi environment.
    import_module("rgpycrumbs.api").ensure_import("ira_mod")
    return import_module("rgpycrumbs.geom.ira")


def calculate_rmsd(atm1, atm2, k_factor: float = 2.8) -> float:
    """Return the per-atom RMSD for the correspondence found by IRA."""
    return _ira().calculate_rmsd(atm1, atm2, k_factor=k_factor)


def is_ira_pair(atm1, atm2, hd_tol: float = 1, k_factor: float = 2.8) -> bool:
    """Compare the IRA Hausdorff distance with the strict cutoff ``hd_tol``."""
    return _ira().is_ira_pair(atm1, atm2, hd_tol=hd_tol, k_factor=k_factor)
