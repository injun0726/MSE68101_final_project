"""Candidates for the live oracle: cubic ABX3 halides nobody has computed.

The frozen campaign runs on compositions the Materials Project already has.
To produce new labels rather than reproduce old ones, the live campaign runs
on compositions that are absent from it.

Each candidate is a charge-balanced A(+1) B(+2) X(-1)_3 combination whose
Goldschmidt tolerance factor is in the range where the cubic perovskite is
plausible.  The structure handed over is a starting point for a cell
relaxation, not a final geometry: the lattice constant comes from ionic
radii and is typically a few percent too large.
"""

import itertools

import numpy as np
import pandas as pd
from pymatgen.core import Element, Lattice, Species, Structure

# Monovalent A sites, divalent B sites, halide X sites.
A_SITES = ["Li", "Na", "K", "Rb", "Cs", "Cu", "Ag", "Tl", "In"]
B_SITES = ["Be", "Mg", "Ca", "Sr", "Ba", "Mn", "Fe", "Co", "Ni", "Cu",
           "Zn", "Cd", "Hg", "Ge", "Sn", "Pb", "Pd", "Pt", "Eu", "Yb"]
X_SITES = ["F", "Cl", "Br", "I"]

# Cubic perovskites sit near a tolerance factor of 1; outside this range the
# cubic cell is not a sensible starting structure.
TOLERANCE_RANGE = (0.80, 1.10)

# Fractional coordinates of the ideal cubic perovskite, A at the origin.
PEROVSKITE_SITES = [
    [0.0, 0.0, 0.0],        # A
    [0.5, 0.5, 0.5],        # B
    [0.5, 0.5, 0.0],        # X
    [0.5, 0.0, 0.5],        # X
    [0.0, 0.5, 0.5],        # X
]


def ionic_radius(symbol: str, charge: int) -> float:
    """Ionic radius in angstrom, falling back when the table has no entry."""
    try:
        radius = Species(symbol, charge).ionic_radius
        if radius:
            return float(radius)
    except (ValueError, KeyError):
        pass
    element = Element(symbol)
    for attribute in ("average_ionic_radius", "atomic_radius"):
        value = getattr(element, attribute, None)
        if value:
            return float(value)
    return np.nan


def tolerance_factor(r_a: float, r_b: float, r_x: float) -> float:
    """Goldschmidt tolerance factor."""
    return (r_a + r_x) / (np.sqrt(2.0) * (r_b + r_x))


def cubic_lattice_constant(r_b: float, r_x: float) -> float:
    """Edge length of the ideal cubic cell from the B-X contact distance."""
    return 2.0 * (r_b + r_x)


def make_structure(a_site: str, b_site: str, x_site: str) -> Structure:
    """Ideal cubic ABX3 as a starting geometry for a cell relaxation."""
    r_b = ionic_radius(b_site, 2)
    r_x = ionic_radius(x_site, -1)
    lattice = Lattice.cubic(cubic_lattice_constant(r_b, r_x))
    species = [a_site, b_site, x_site, x_site, x_site]
    return Structure(lattice, species, PEROVSKITE_SITES)


def enumerate_candidates() -> pd.DataFrame:
    """Every charge-balanced ABX3 whose tolerance factor is plausible."""
    rows = []
    for a_site, b_site, x_site in itertools.product(A_SITES, B_SITES, X_SITES):
        r_a = ionic_radius(a_site, 1)
        r_b = ionic_radius(b_site, 2)
        r_x = ionic_radius(x_site, -1)
        if not np.isfinite([r_a, r_b, r_x]).all():
            continue
        t = tolerance_factor(r_a, r_b, r_x)
        if not (TOLERANCE_RANGE[0] <= t <= TOLERANCE_RANGE[1]):
            continue
        rows.append({
            "formula": f"{a_site}{b_site}{x_site}3",
            "A": a_site, "B": b_site, "X": x_site,
            "tolerance": round(float(t), 4),
            "a_start": round(cubic_lattice_constant(r_b, r_x), 4),
        })
    return pd.DataFrame(rows).sort_values("formula").reset_index(drop=True)
