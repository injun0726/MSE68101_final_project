"""Composition-only descriptors.

One row per candidate, built from the chemical formula alone.
No structural information is used, so polymorphs of the same composition
would be indistinguishable here -- the pool is deduplicated by composition
before featurization (see DECISIONS.md).
"""

import warnings

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

# pymatgen warns for every element that lacks a tabulated electronegativity;
# those become NaN and are handled below, so the warning is noise here.
warnings.filterwarnings("ignore", message="No Pauling electronegativity")

# Element properties used as the basis of every descriptor.
# Each is a plain physical quantity so that any feature can be named in words.
ELEMENT_PROPS = [
    "Z",                    # atomic number
    "X",                    # Pauling electronegativity
    "atomic_mass",
    "atomic_radius",
    "average_ionic_radius",
    "row",                  # period in the periodic table
    "group",
    "electron_affinity",
    "melting_point",
]


def _prop(el: Element, name: str) -> float:
    """One element property as a bare float, or NaN when undefined.

    Some properties are missing for some elements; pymatgen signals that
    either by returning None or by raising, so both are caught here.
    """
    if name == "Z":
        return float(el.Z)
    try:
        value = getattr(el, name, None)
    except (KeyError, AttributeError, ValueError):
        return np.nan
    if value is None:
        return np.nan
    try:
        # pymatgen returns unit-carrying objects for some properties
        return float(getattr(value, "real", value))
    except (TypeError, ValueError):
        return np.nan


def _element_table() -> pd.DataFrame:
    """Property table for every element pymatgen knows, indexed by symbol."""
    rows = {}
    for el in Element:
        rows[el.symbol] = [_prop(el, p) for p in ELEMENT_PROPS]
    return pd.DataFrame.from_dict(rows, orient="index", columns=ELEMENT_PROPS)


_TABLE = _element_table()


def featurize_formula(formula: str) -> dict:
    """Fraction-weighted statistics of the element properties of one formula.

    For each property we record five numbers:
      mean  - fraction-weighted average over the elements present
      std   - fraction-weighted standard deviation
      min   - smallest value among the elements present
      max   - largest value
      range - max - min

    9 properties x 5 statistics = 45 features.
    """
    comp = Composition(formula)
    symbols = [str(sp.symbol) for sp in comp.elements]
    fracs = np.array([comp.get_atomic_fraction(sp) for sp in comp.elements])

    table = _TABLE.loc[symbols]
    out = {}
    for prop in ELEMENT_PROPS:
        values = table[prop].to_numpy(dtype=float)
        ok = ~np.isnan(values)
        if not ok.any():
            mean = std = lo = hi = np.nan
        else:
            v, w = values[ok], fracs[ok]
            w = w / w.sum()
            mean = float((w * v).sum())
            std = float(np.sqrt((w * (v - mean) ** 2).sum()))
            lo, hi = float(v.min()), float(v.max())
        out[f"{prop}_mean"] = mean
        out[f"{prop}_std"] = std
        out[f"{prop}_min"] = lo
        out[f"{prop}_max"] = hi
        out[f"{prop}_range"] = hi - lo if ok.any() else np.nan
    return out


def build_features(formulas) -> pd.DataFrame:
    """Feature matrix for a list of formulas, in the order given."""
    records = [featurize_formula(f) for f in formulas]
    frame = pd.DataFrame.from_records(records)
    # A handful of elements lack some tabulated property; fill with the
    # column median so that every candidate stays in the pool.
    #
    # The median is taken over the whole pool, not over the queried subset.
    # It is computed from the DESCRIPTORS, which are known for every
    # candidate before any query, and never from gap or direct, so no label
    # crosses here.  It does mean the phrase "everything is fit on the
    # queried subset only" is true of the surrogate and the scaler but not
    # of this fill, and the documents say so.
    return frame.fillna(frame.median(numeric_only=True))


def element_fractions(formulas, elements=None):
    """Atomic fraction of every element that appears anywhere in the pool.

    Band gaps of halides depend strongly on which halide is present
    (F > Cl > Br > I), so the plain element identity is worth giving the
    model directly rather than only through weighted averages.
    """
    comps = [Composition(f) for f in formulas]
    if elements is None:
        elements = sorted({str(sp.symbol) for c in comps for sp in c.elements})
    index = {el: i for i, el in enumerate(elements)}
    matrix = np.zeros((len(comps), len(elements)))
    for row, comp in enumerate(comps):
        for sp in comp.elements:
            matrix[row, index[str(sp.symbol)]] = comp.get_atomic_fraction(sp)
    frame = pd.DataFrame(matrix, columns=[f"frac_{el}" for el in elements])
    return frame, elements


def build_all_features(formulas):
    """The full descriptor block: 45 weighted statistics + element fractions."""
    stats = build_features(formulas)
    fracs, _ = element_fractions(formulas)
    return pd.concat([stats, fracs], axis=1)
