"""Score every model on the same random sample, and compare them pairwise.

scripts/17 drew the sample and froze every model's prediction before any of it
was calculated.  This reads those two files and the labels and fits nothing,
so the result cannot be refit once the answers are known and does not depend
on library versions.

Because every model is scored on the same compounds, a compound that is hard
for one is hard for all, and the campaign models can be compared with the
full-pool model compound by compound rather than through two separate means.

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

for p in ("results/live_predictions_all.csv", "results/eval_sample.csv"):
    if not Path(p).is_file():
        sys.exit(f"{p} is missing -- run scripts/17_eval_propose.py --write first")
pred = pd.read_csv("results/live_predictions_all.csv")
draw = pd.read_csv("results/eval_sample.csv")
labels = pd.read_csv("data/live_labels.csv").dropna(subset=["gap"])
truth = dict(zip(labels.formula, labels.gap.astype(float)))
is_direct = dict(zip(labels.formula,
                     labels.direct.astype(str).str.lower() == "true"))

sample = list(draw.formula)
missing = [f for f in sample if f not in truth]
test = [f for f in sample if f in truth]
if missing:
    print(f"{len(missing)} of the {len(sample)} drawn have no label yet: "
          f"{' '.join(missing)}")
    print("scored on the rest; rerun once they are collected.\n")
if not test:
    sys.exit("none of the sample is labelled yet")

y = np.array([truth[f] for f in test])
wide = (pred[pred.formula.isin(test)]
        .pivot(index="model", columns="formula", values="mu")[test])
err = wide.to_numpy(float) - y                       # models x compounds
mae = np.abs(err).mean(axis=1)
out = pd.DataFrame({"model": wide.index, "mae": mae,
                    "bias": err.mean(axis=1),
                    "n_over": (err > 0).sum(axis=1)})
Path("results").mkdir(exist_ok=True)
out.to_csv("results/eval_compare.csv", index=False)

camp_mask = out.model.str.startswith("pt_seed_").to_numpy()
full_mask = (out.model == "full_3678").to_numpy()
if not camp_mask.any() or not full_mask.any():
    sys.exit("need both the campaign models and the full-pool model")
a = out.mae.to_numpy()[camp_mask]
f_mae = float(out.mae.to_numpy()[full_mask][0])
n = len(a)
k = int((a < f_mae).sum())
p_seed = min(1.0, 2 * sum(comb(n, i) for i in range(max(k, n - k), n + 1)) / 2 ** n)

# Paired the other way: per compound, the campaign models' mean absolute error
# against the full model's, on the same compound.
camp_abs = np.abs(err[camp_mask]).mean(axis=0)
full_abs = np.abs(err[full_mask][0])
w = int((camp_abs < full_abs).sum())
m = len(test)
p_cmp = min(1.0, 2 * sum(comb(m, i) for i in range(max(w, m - w), m + 1)) / 2 ** m)

print(f"a random sample of {len(sample)} live candidates, seed "
      f"{int(draw.draw_seed.iloc[0])}, drawn from a frame of "
      f"{int(draw.frame_size.iloc[0])}")
print(f"every model scored on the same {m} labelled compounds\n")
print(f"  campaign 150, {n} single models : {a.mean():.3f} +- {a.std(ddof=1):.3f} eV"
      f"   (range {a.min():.3f} to {a.max():.3f})")
print(f"  all 3,678,  single model        : {f_mae:.3f} eV")
print(f"  difference                      : {a.mean() - f_mae:+.3f} eV")
print(f"  seed spread                     : {a.std(ddof=1):.3f} eV")
print(f"  seeds below the full model      : {k} of {n}, sign test p = {p_seed:.3f}")
print(f"  compounds where the campaign mean is closer: {w} of {m}, "
      f"sign test p = {p_cmp:.3f}")
print()
print(f"  models over-predicting every compound: "
      f"{int((out.n_over == m).sum())} of {len(out)}")
tg = [f for f in test if is_direct[f] and lo <= truth[f] <= hi]
print(f"  targets in the sample (direct, {lo}-{hi} eV): {len(tg)} of {m}"
      + (f"  -- {' '.join(tg)}" if tg else ""))
print()
print(f"  {'compound':11s}{'measured':>10s}{'full':>9s}{'campaign':>10s}"
      f"{'closer':>9s}")
for i, f in enumerate(test):
    print(f"  {f:11s}{y[i]:10.3f}{err[full_mask][0][i] + y[i]:9.3f}"
          f"{err[camp_mask].mean(axis=0)[i] + y[i]:10.3f}"
          f"{'campaign' if camp_abs[i] < full_abs[i] else 'full':>9s}")

# Does the failure travel outside the iodides the ten were made of?
hal = {f: next(h for h in ("Br", "Cl", "F", "I") if f.endswith(h + "3")) for f in test}
print("\n  by halide (campaign-model mean absolute error):")
for h in ("F", "Cl", "Br", "I"):
    g = [i for i, f in enumerate(test) if hal[f] == h]
    if g:
        print(f"    {h:3s} n={len(g)}   {camp_abs[g].mean():.3f} eV"
              f"   full {np.abs(full_abs[g]).mean():.3f} eV")
print("\nwrote results/eval_compare.csv")
