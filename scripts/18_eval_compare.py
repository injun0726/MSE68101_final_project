"""Score every model at its own best five, on labels it chose for itself.

This is the comparison entry 14 could not make.  The ten labels the project
started with are the full-pool model's own top ten, so scoring the smaller
models there puts only the full-pool model at its most optimistic point.
scripts/17 proposed the missing compositions and froze every model's
prediction before any of them was calculated; this script reads that frozen
file and the labels, and fits nothing.  Nothing here depends on the library
versions, only on the two csv files.

    python scripts/18_eval_compare.py

Writes results/eval_compare.csv.
"""

import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]

pred_path = Path("results/live_predictions_all.csv")
if not pred_path.exists():
    sys.exit("results/live_predictions_all.csv is missing -- "
             "run scripts/17_eval_propose.py --write first")
pred = pd.read_csv(pred_path)
# K comes from the file scripts/17 wrote, so the two cannot disagree.
if "top_k" not in pred.columns or pred.top_k.nunique() != 1:
    sys.exit("results/live_predictions_all.csv has no single top_k -- rerun scripts/17_eval_propose.py --write")
TOP = int(pred.top_k.iloc[0])
labels = pd.read_csv("data/live_labels.csv").dropna(subset=["gap"])
truth = dict(zip(labels.formula, labels.gap.astype(float)))
direct = dict(zip(labels.formula, labels.direct.astype(str).str.lower() == "true"))

rows, uncovered = [], []
for name, g in pred.groupby("model", sort=True):
    top = g.sort_values("score", ascending=False).head(TOP)
    missing = [f for f in top.formula if f not in truth]
    if missing:
        uncovered.append((name, missing))
        continue
    mu = top.mu.to_numpy(float)
    y = np.array([truth[f] for f in top.formula])
    tgt = sum(direct[f] and lo <= truth[f] <= hi for f in top.formula)
    rows.append({"model": name, "mae": float(np.abs(mu - y).mean()),
                 "bias": float((mu - y).mean()), "n_over": int((mu > y).sum()),
                 "targets": int(tgt),
                 "picks": " ".join(top.formula)})

out = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
out.to_csv("results/eval_compare.csv", index=False)

if uncovered:
    print(f"{len(uncovered)} model(s) still missing a label in their top {TOP}:")
    for name, miss in uncovered:
        print(f"   {name}: {' '.join(miss)}")
    print()

camp = out[out.model.str.startswith("pt_seed_")]
full = out[out.model == "full_3678"]
if full.empty or camp.empty:
    sys.exit("need both the campaign models and the full-pool model to compare")
f_mae = float(full.mae.iloc[0])
a = camp.mae.to_numpy(float)
n = len(a)
k = int((a < f_mae).sum())
p = min(1.0, 2 * sum(comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n)

print(f"every model scored on its own top {TOP} of the {pred.formula.nunique()} "
      f"live candidates\n")
print(f"  campaign 150, {n} single models : {a.mean():.3f} +- {a.std(ddof=1):.3f} eV"
      f"   (range {a.min():.3f} to {a.max():.3f})")
print(f"  all 3,678,  single model        : {f_mae:.3f} eV")
print(f"  difference                      : {a.mean() - f_mae:+.3f} eV")
print(f"  lower than the full model       : {k} of {n}, sign test p = {p:.3f}")
print(f"  seed spread                     : {a.std(ddof=1):.3f} eV"
      f"   -- compare with the difference above")
print()
print(f"  models over-predicting all {TOP}   : "
      f"{int((out.n_over == TOP).sum())} of {len(out)}")
print(f"  targets found, summed over every model's top {TOP}: "
      f"{int(out.targets.sum())}")
print(f"  distinct compositions in any top {TOP}: "
      f"{len(set(w for s in out.picks for w in s.split()))}")
print("\nwrote results/eval_compare.csv")
