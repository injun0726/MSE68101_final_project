"""Draw a random evaluation sample from the live pool and freeze every
model's prediction on it, before any of it is calculated.

Entry 14 compares a surrogate trained on the campaign's 150 queried labels
against one trained on all 3,678.  Every way of scoring that on the ten labels
this project already holds is confounded, because those ten are the full-pool
model's own top ten: that model is scored exactly where it was most
optimistic and the smaller ones are not.  The apparent advantage of the
smaller models shrinks as they are allowed closer to their own picks, from
0.235 eV when they cannot choose at all to 0.083 eV when they choose freely,
which is the signature of the confound rather than of a difference in skill.

A random sample removes the confound outright: no model chooses the test set,
every model is scored on the same compounds, so a compound that is hard for
one is hard for all and the comparison is paired.  It has two knobs, the size
and the seed, and nothing else to argue about.

The sample is drawn from the live pool with the f-block B sites removed.
That exclusion is a statement about this project's settings, not about any
result: the INCAR carries no +U, so the f states of europium and ytterbium sit
at the Fermi level and the gap read off such a run would not mean anything.
It is applied to the frame before the draw, and the draw never sees a label.

**These are evaluation labels, not campaign queries.**  No campaign is trained
on them -- scripts/05 reads the frozen oracle only -- and they select nothing.
Scripts 13 and 16 exclude them, so no search number moves.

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
from pymatgen.core import Element

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_all_features  # noqa: E402
from src.live_pool import make_structure  # noqa: E402
from src.surrogate import TwoLabelSurrogate, p_in_window  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--write", action="store_true")
parser.add_argument("--n", type=int, default=10, help="how many to draw")
parser.add_argument("--seed", type=int, default=0, help="the draw's seed")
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

# The frame: every live candidate this project's settings can actually treat.
fblock = sorted({e for col in ("A", "B", "X") for e in live[col].unique()
                 if Element(e).block == "f"})
frame = live[~live[["A", "B", "X"]].isin(fblock).any(axis=1)].reset_index(drop=True)
print(f"live pool {len(live)}   f-block excluded {sorted(fblock)}   frame {len(frame)}")

# The draw, from sorted names so it depends on the seed and nothing else.
names = sorted(frame.formula)
rng = np.random.default_rng(args.seed)
sample = sorted(rng.choice(names, size=args.n, replace=False).tolist())
known = set(labels.formula)
new = [f for f in sample if f not in known]
print(f"drawn {args.n} with seed {args.seed}: {len(sample) - len(new)} already "
      f"labelled, {len(new)} need a calculation\n")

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
    return pd.DataFrame({"model": name, "formula": live.formula, "mu": mu, "sd": sd,
                         "p_direct": p,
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

full = pred[pred.model == "full_3678"].set_index("formula")
camp = pred[pred.model != "full_3678"].groupby("formula").mu.mean()
print(f"\n{'composition':12s}{'A':4s}{'B':4s}{'X':4s}{'a_start':>9s}"
      f"{'full predicts':>15s}{'campaign mean':>15s}   label")
for f in sample:
    r = frame[frame.formula == f].iloc[0]
    print(f"  {f:10s}{r.A:4s}{r.B:4s}{r.X:4s}{r.a_start:9.2f}"
          f"{full.mu[f]:12.2f} eV{camp[f]:12.2f} eV   "
          f"{'have it' if f in known else 'to calculate'}")

if not args.write:
    print("\nnothing written.  Re-run with --write to freeze and propose.")
    raise SystemExit(0)

Path("results").mkdir(exist_ok=True)
pred.round(6).to_csv("results/live_predictions_all.csv", index=False)
pd.DataFrame({"formula": sample, "draw_seed": args.seed, "draw_n": args.n,
              "frame_size": len(frame),
              "already_labelled": [f in known for f in sample]}).to_csv(
    "results/eval_sample.csv", index=False)
print(f"\nfroze {len(pred)} predictions and the draw "
      f"(results/live_predictions_all.csv, results/eval_sample.csv)")

job_dir = Path("live_jobs") / f"round_{args.round:02d}"
job_dir.mkdir(parents=True, exist_ok=True)
stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
added = []
for f in new:
    r = frame[frame.formula == f].iloc[0]
    folder = job_dir / f
    folder.mkdir(exist_ok=True)
    make_structure(r.A, r.B, r.X).to(filename=str(folder / "POSCAR"), fmt="poscar")
    added.append({"round": args.round, "formula": f, "pick": "eval",
                  "pred_gap": round(float(full.mu[f]), 4),
                  "pred_sd": round(float(full.sd[f]), 4),
                  "p_direct": round(float(full.p_direct[f]), 4),
                  "gap": np.nan, "direct": np.nan, "a_relaxed": np.nan,
                  "converged": np.nan, "proposed_utc": stamp, "collected_utc": np.nan})
pd.concat([labels, pd.DataFrame(added)], ignore_index=True).to_csv(
    "data/live_labels.csv", index=False)
print(f"POSCARs in {job_dir}/ and {len(added)} rows appended with pick \"eval\"")
print("\nThe pred_gap column on these rows is the full-pool model's prediction;"
      "\nevery model's own prediction is in results/live_predictions_all.csv.")
print("\nMAGMOM: 0.6 per atom, except Mn/Fe/Co/Ni 5.0, Cu 1.73 "
      "(POSCAR order: A, B, X, X, X)")
print(f"When the runs are back: python scripts/09_live_collect.py --round {args.round}")
