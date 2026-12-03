"""Build the live pool: cubic ABX3 halides the Materials Project does not have.

Run once.  Needs MP_API_KEY in .env, because the whole point is to keep only
the compositions MP has no entry for.
"""

import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from mp_api.client import MPRester

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.live_pool import enumerate_candidates  # noqa: E402

load_dotenv()

candidates = enumerate_candidates()
print(f"charge-balanced ABX3 with a plausible tolerance factor: {len(candidates)}")

chemsys = sorted({f"{r.A}-{r.B}-{r.X}" for r in candidates.itertuples()})
print(f"chemical systems to check against MP: {len(chemsys)}")

known = set()
with MPRester() as mpr:
    docs = mpr.materials.summary.search(
        chemsys=chemsys, fields=["formula_pretty"])
    known = {d.formula_pretty for d in docs}
print(f"compositions MP already has in those systems: {len(known)}")

from pymatgen.core import Composition  # noqa: E402
reduced = candidates.formula.map(lambda f: Composition(f).reduced_formula)
live = candidates[~reduced.isin(known)].reset_index(drop=True)

print(f"\nlive pool (absent from MP): {len(live)}")
print(live.head(10).to_string(index=False))

Path("data").mkdir(exist_ok=True)
live.to_csv("data/live_pool.csv", index=False)
print("\nsaved data/live_pool.csv")
