"""Fragment analysis for archived eOn and Sella calculations."""

from importlib import import_module


def analyze_structure(atoms, covalent_scale: float = 1.2):
    """Return distances, bonds, fragments, centroid distances and closest pairs.

    Each closest pair includes the separation, both element symbols, the
    sum of the covalent radii and the separation relative to the bond cutoff.
    """
    analysis = import_module("rgpycrumbs.geom.analysis")
    return analysis.analyze_structure(atoms, covalent_scale=covalent_scale)
