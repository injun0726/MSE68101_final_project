from dotenv import load_dotenv
import pandas as pd
from pathlib import Path
from mp_api.client import MPRester

load_dotenv()

FIELDS = ["material_id", "formula_pretty", "formula_anonymous", "band_gap",
          "is_gap_direct", "energy_above_hull", "nsites", "nelements"]
HALIDES = ["F", "Cl", "Br", "I"]

rows = []
with MPRester() as mpr:
    for x in HALIDES:
        try:
            docs = mpr.materials.summary.search(
                elements=[x], num_elements=(3, 3), fields=FIELDS)
        except TypeError:
            docs = mpr.materials.summary.search(
                elements=[x], fields=FIELDS)
            docs = [d for d in docs if d.nelements == 3]
        print(f"{x}: {len(docs)}")
        for d in docs:
            rows.append(dict(
                mid=str(d.material_id), formula=d.formula_pretty,
                anon=d.formula_anonymous, gap=d.band_gap,
                direct=d.is_gap_direct, ehull=d.energy_above_hull,
                nsites=d.nsites, halide=x))

df = pd.DataFrame(rows).drop_duplicates("mid")
# A candidate with no computed gap has no label and cannot be queried.
# A metal has a gap of exactly zero: that is a label, and it stays in.
df = df[df.gap.notna()].reset_index(drop=True)
print(f"\nmetals (gap = 0): {(df.gap == 0).sum()}"
      f"  = {100 * (df.gap == 0).mean():.1f}% of entries")
print("\nraw entries:", len(df))
print("\nunique compositions:", df["formula"].nunique())
print("\n--- 화학량론 분포 (상위 15) ---")
print(df["anon"].value_counts().head(15))

Path("data").mkdir(exist_ok=True)
df.to_csv("data/pool_raw_ternary_halides.csv", index=False)
print("\nsaved data/pool_raw_ternary_halides.csv")