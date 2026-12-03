from dotenv import load_dotenv
load_dotenv()

from mp_api.client import MPRester

with MPRester() as mpr:
    docs = mpr.materials.summary.search(
        elements=["Cs", "Pb", "Br"],
        fields=["material_id", "formula_pretty", "band_gap",
                "is_gap_direct", "energy_above_hull", "nsites"],
    )
    print("n =", len(docs))
    for d in docs[:5]:
        print(d)
