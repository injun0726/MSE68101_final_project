"""Freeze every model's prediction on the live pool, then propose the
compositions needed to score each model at its own best five.

Entry 14 compares a surrogate trained on the campaign's 150 queried labels
against one trained on all 3,678.  Every way of scoring that on the ten labels
this project already holds is confounded: those ten are the full-pool model's
own top ten, so that model is scored exactly where it was most optimistic and
the smaller models are not.  The apparent advantage of the smaller models
shrinks as they are allowed closer to their own best picks, which is the
signature of the confound rather than of a real difference.  Removing it needs
labels the smaller models chose for themselves.

Two things happen here, in this order:

1.  Every model's prediction for all 160 live candidates is written to
    results/live_predictions_all.csv -- one row per model per candidate, for
    the twenty campaign models (the pt arm, one per seed, refit on exactly the
    labels that seed queried) and for the full-pool model.  This is written
    before any new calculation exists, so the comparison cannot be refit once
    the answers are known, and scripts/18 reads it and fits nothing.

2.  A POSCAR is written for every composition that appears in some model's own
    top five and has no label yet, with a row per composition in
    data/live_labels.csv carrying round 2 and pick "eval".

**These are evaluation labels, not search queries.**  They are chosen after the
search ended, nothing is trained on them, and they select nothing.  The live
search budget stays where entry 11 left it, ten of sixteen used; scripts 13 and
16 exclude pick == "eval", so no reported search number moves.

**Why five picks and not one.**  Chosen before any new label exists, on the
stability of the reference rather than on any result.  Refitting the full-pool
model on the same 3,678 labels with only the forest's random_state changed,
and scoring it on its own top K, gives a reference of

    K = 1   1.857 +- 0.476 eV        K = 4   1.897 +- 0.068 eV
    K = 2   1.858 +- 0.174 eV        K = 5   1.874 +- 0.021 eV
    K = 3   1.891 +- 0.166 eV

against a campaign-model seed spread near 0.28 eV and a difference to be
measured near 0.1 to 0.2 eV.  Below K = 4 the reference moves further than the
effect, so the test cannot resolve anything; at K = 5 it is a thirteenth of the
campaign spread.  K = 4 costs about as many labels as K = 5 and is less stable,
so five is the smallest K that anchors the comparison.

    python scripts/17_eval_propose.py             # list only; writes nothing
    python scripts/17_eval_propose.py --write     # freeze, POSCARs, label rows

Then run the calculations and:

    python scripts/09_live_collect.py --round 2
    python scripts/18_eval_compare.py
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_all_features  # noqa: E402
from src.live_pool import make_structure  # noqa: E402
from src.surrogate import TwoLabelSurrogate, p_in_window  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--write", action="store_true",
                    help="freeze the predictions and write POSCARs and rows")
parser.add_argument("--top", type=int, default=5,
                    help="how many of each model's own picks to cover")
parser.add_argument("--max", type=int, default=None,
                    help="cap the proposals, most widely shared first")
parser.add_argument("--round", type=int, default=2)
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]
BUDGET = cfg["campaign"]["budget"]

frozen = pd.read_csv(cfg["pool"]["campaign_file"])
live = pd.read_csv("data/live_pool.csv")
labels = pd.read_csv("data/live_labels.csv")
curves = pd.read_csv("results/curves.csv")
seeds = sorted(curves.seed.unique())

# One featurisation for frozen and live together, the same call scripts/08
# makes, so every model sees the same columns in the same order.
X = build_all_features(frozen.formula.tolist() + live.formula.tolist()).to_numpy(float)
Xf, Xl = X[:len(frozen)], X[len(frozen):]
mid_row = {m: i for i, m in enumerate(frozen.mid)}
gap_all = frozen.gap.to_numpy(float)
dir_all = frozen.direct.astype(bool).to_numpy()


def predict(model, name):
    mu, sd = model.posterior(Xl)
    p = model.p_direct(Xl)
    return pd.DataFrame({"model": name, "top_k": args.top,
                         "formula": live.formula, "mu": mu,
                         "sd": sd, "p_direct": p,
                         "score": p_in_window(mu, sd, lo, hi, beta=1.0) * p})


print(f"fitting {len(seeds)} campaign models and the full-pool model")
rows = []
for seed in seeds:
    q = curves[(curves.method == "pt") & (curves.seed == seed) & (curves.step <= BUDGET)]
    idx = np.array([mid_row[m] for m in q.mid])
    assert len(idx) == BUDGET, f"seed {seed}: {len(idx)} queries, expected {BUDGET}"
    m = TwoLabelSurrogate(random_state=seed).fit(Xf[idx], gap_all[idx], dir_all[idx])
    rows.append(predict(m, f"pt_seed_{seed:02d}"))
# random_state 1 is the round number scripts/08 passed when it proposed the ten.
rows.append(predict(TwoLabelSurrogate(random_state=1).fit(Xf, gap_all, dir_all), "full_3678"))
pred = pd.concat(rows, ignore_index=True)

# Each model's own top picks, and what has no label yet.
known = set(labels.formula)
want, by_model = {}, {}
for name, g in pred.groupby("model", sort=True):
    top = list(g.sort_values("score", ascending=False).formula.head(args.top))
    by_model[name] = top
    for f in top:
        if f not in known:
            want[f] = want.get(f, 0) + 1
order = sorted(want, key=lambda f: (-want[f], f))
if args.max:
    order = order[:args.max]

covered = sum(all(f in known | set(order) for f in t) for t in by_model.values())
search = labels[labels.get("pick", pd.Series(dtype=str)) != "eval"]
print(f"\nmodels: {len(by_model)}   each scored on its own top {args.top}")
print(f"already fully covered: "
      f"{sum(all(f in known for f in t) for t in by_model.values())} of {len(by_model)}")
print(f"covered if these are calculated: {covered} of {len(by_model)}")
print(f"\nsearch labels so far: {len(search)}  (live search budget "
      f"{max(1, int(round(0.1 * len(live))))}, unchanged by this script)")
print(f"evaluation labels proposed here: {len(order)}\n")
for f in order:
    r = live[live.formula == f].iloc[0]
    full = pred[(pred.model == "full_3678") & (pred.formula == f)].iloc[0]
    print(f"  {f:10s} in {want[f]:2d} models' top {args.top}   "
          f"A {r.A:3s} B {r.B:3s} X {r.X:3s}   a_start {r.a_start:.2f} A   "
          f"full-pool model predicts {full.mu:.2f} +- {full.sd:.2f} eV")

if not args.write:
    print("\nnothing written.  Re-run with --write to freeze and propose.")
    raise SystemExit(0)

Path("results").mkdir(exist_ok=True)
pred.round(6).to_csv("results/live_predictions_all.csv", index=False)
print(f"\nfroze {len(pred)} predictions to results/live_predictions_all.csv")

job_dir = Path("live_jobs") / f"round_{args.round:02d}"
job_dir.mkdir(parents=True, exist_ok=True)
stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
new = []
for f in order:
    r = live[live.formula == f].iloc[0]
    folder = job_dir / f
    folder.mkdir(exist_ok=True)
    make_structure(r.A, r.B, r.X).to(filename=str(folder / "POSCAR"), fmt="poscar")
    full = pred[(pred.model == "full_3678") & (pred.formula == f)].iloc[0]
    new.append({"round": args.round, "formula": f, "pick": "eval",
                "pred_gap": round(float(full.mu), 4),
                "pred_sd": round(float(full.sd), 4),
                "p_direct": round(float(full.p_direct), 4),
                "gap": np.nan, "direct": np.nan, "a_relaxed": np.nan,
                "converged": np.nan, "proposed_utc": stamp, "collected_utc": np.nan})
pd.concat([labels, pd.DataFrame(new)], ignore_index=True).to_csv(
    "data/live_labels.csv", index=False)
print(f"POSCARs in {job_dir}/ and {len(new)} rows appended with pick \"eval\"")
print("\nThe pred_gap column on these rows is the full-pool model's prediction;"
      "\nevery model's own prediction is in results/live_predictions_all.csv.")
print("\nMAGMOM: 0.6 per atom, except Mn/Fe/Co/Ni 5.0, Cu 1.73, Eu 10.0 "
      "(POSCAR order: A, B, X, X, X)")
print("When the runs are back: python scripts/09_live_collect.py --round "
      f"{args.round}")
