"""Reproducibility check: run the live protocol on a compound MP already has.

The live round produced band gaps 1.87 eV below what the surrogate predicted,
every one of them in the same direction.  Two things could cause that: the
surrogate is wrong about hypothetical cubic structures, or our DFT protocol
is wrong.  This script separates them.

It picks cubic (Pm-3m) ternary halide perovskites that the Materials Project
HAS, builds the starting geometry exactly the way the live pool does -- ideal
cubic cell from ionic radii -- and prints MP's own relaxed lattice constant,
band gap and directness as the reference.

Run the same relaxation on the POSCAR it writes.  If our relaxed lattice and
gap land on MP's, the protocol reproduces MP and the live error belongs to
the surrogate.  If they do not, the protocol is what needs fixing.

Nothing here touches data/live_labels.csv: this is not a new label, MP
already holds it, so it cannot count against the live budget or toward the
bonus.

Needs MP_API_KEY in .env.
"""

import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from mp_api.client import MPRester

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.live_pool import (A_SITES, B_SITES, X_SITES, ionic_radius,  # noqa: E402
                           make_structure, tolerance_factor,
                           cubic_lattice_constant)

load_dotenv()

OUT = Path("live_jobs/validate")
N_WANT = 2

# The elements the live round actually used.  Picking the reference from the
# same set means the same POTCARs, so the check tests the protocol and not a
# potential we have never run.
USED_A = ["Cs", "Rb", "K", "Ag"]
USED_B = ["Zn", "Cd", "Hg", "Sn"]
USED_X = ["I", "Cl"]

chemsys = sorted({f"{a}-{b}-{x}" for a in USED_A for b in USED_B for x in USED_X})
print(f"chemical systems to search: {len(chemsys)}")

with MPRester() as mpr:
    docs = mpr.materials.summary.search(
        chemsys=chemsys,
        fields=["material_id", "formula_pretty", "symmetry", "nsites",
                "band_gap", "is_gap_direct", "energy_above_hull", "structure"],
    )
print(f"entries returned: {len(docs)}")

rows = []
for d in docs:
    sym = getattr(d.symmetry, "symbol", None)
    if d.nsites != 5 or sym != "Pm-3m":
        continue                       # must be the 5-atom cubic perovskite
    rows.append({
        "mid": d.material_id,
        "formula": d.formula_pretty,
        "spacegroup": sym,
        "a_mp": round(d.structure.lattice.a, 4),
        "gap_mp": round(d.band_gap, 4),
        "direct_mp": bool(d.is_gap_direct),
        "ehull": round(d.energy_above_hull, 4),
    })

if not rows:
    print("\nNo 5-atom Pm-3m entry in those systems.")
    print("Widen USED_A/USED_B/USED_X, or pick a reference by hand.")
    sys.exit(1)

ref = pd.DataFrame(rows).sort_values(["ehull", "formula"]).reset_index(drop=True)
print(f"\ncubic (Pm-3m, 5-atom) entries MP has in those systems: {len(ref)}\n")
print(ref.to_string(index=False))

OUT.mkdir(parents=True, exist_ok=True)
chosen = ref.head(N_WANT)
print()
for r in chosen.itertuples():
    from pymatgen.core import Composition
    comp = Composition(r.formula)
    els = [str(e) for e in comp.elements]
    a_site = next(e for e in els if e in A_SITES)
    x_site = next(e for e in els if e in X_SITES)
    b_site = next(e for e in els if e not in (a_site, x_site))

    st = make_structure(a_site, b_site, x_site)
    a_start = st.lattice.a
    t = tolerance_factor(ionic_radius(a_site, 1), ionic_radius(b_site, 2),
                         ionic_radius(x_site, -1))

    folder = OUT / r.formula
    folder.mkdir(exist_ok=True)
    st.to(filename=str(folder / "POSCAR"), fmt="poscar")
    print(f"{r.formula:10s} {r.mid:12s} t={t:.3f}  "
          f"a_start {a_start:.3f} -> MP {r.a_mp:.3f} ({100*(r.a_mp-a_start)/a_start:+.2f}%)   "
          f"MP gap {r.gap_mp:.3f} eV, direct {r.direct_mp}")

chosen.to_csv(OUT / "reference.csv", index=False)
print(f"\nwrote POSCAR per compound under {OUT} and {OUT/'reference.csv'}")
print("\nRun the SAME relaxation you ran for round_01 (twice, ISIF=3),")
print("then compare the relaxed a and the gap against the MP columns above.")
