"""Fragment analysis for archived eOn and Sella calculations."""


def analyze_structure(atoms, covalent_scale: float = 1.2):
    """Return distances, bonds, fragments, centroid distances and closest pairs.

    Each closest pair includes the separation, both element symbols, the
    sum of the covalent radii and the separation relative to the bond cutoff.
    """
    from rgpycrumbs.geom.analysis import analyze_structure as analyze

    return analyze(atoms, covalent_scale=covalent_scale)
