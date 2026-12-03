"""The five numbers the talk quotes.  Reads results/curves.csv only.

N_found @ budget   headline: targets found once the budget is spent.
EF                 enrichment factor: targets found, divided by the random
                   baseline on the same pool, budget and seeds.
AF (conditional)   acceleration factor: the queries random needs to reach K
                   targets, divided by the queries this method needs.  Only
                   seeds where BOTH reached K are averaged, and the number of
                   such seeds is printed beside the value, because an average
                   over survivors is not an average over all seeds.
AF (censored)      the same ratio with a seed that never reached K counted as
                   if it reached K on the last query.  That understates how
                   long random needed and overstates how long the method
                   needed, so it is a conservative lower bound on AF.
success rate       seeds that reached K at all.
paired win rate    per seed, this method against random on the same seed.
                   Same pool, same budget, same random starts, so the seed is
                   the only shared source of variation and pairing removes it.

K is config.yaml metrics.af_threshold.  It was fixed before these results
were read.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
camp = cfg["campaign"]
BUDGET = camp["budget"]
METHODS = camp["methods"]
SEEDS = camp["seeds"]
K = cfg["metrics"]["af_threshold"]
BASE = "random"

curves = pd.read_csv(cfg["paths"]["results"])

# The file must hold exactly one row per query of every run.
expected = len(METHODS) * len(SEEDS) * BUDGET
assert len(curves) == expected, f"expected {expected} rows, found {len(curves)}"
assert set(METHODS) <= set(curves.method.unique()), "a method is missing"


def queries_to(frame, k):
    """First query at which this run had found k targets, else NaN."""
    hit = frame.loc[frame.n_found >= k, "step"]
    return float(hit.min()) if len(hit) else np.nan


# --- one row per run --------------------------------------------------------
runs = []
for method in METHODS:
    for seed in SEEDS:
        run = curves[(curves.method == method) & (curves.seed == seed)]
        final = run[run.step == BUDGET]
        assert len(final) == 1, f"{method} seed {seed}: no row at the budget"
        runs.append({
            "method": method,
            "seed": seed,
            "n_found": int(final.n_found.iloc[0]),
            "first_hit": float(final.first_hit.iloc[0]),
            "q_to_K": queries_to(run, K),
        })
runs = pd.DataFrame(runs)
runs["reached_K"] = runs.q_to_K.notna()

base = runs[runs.method == BASE].set_index("seed")

# --- per-method summary -----------------------------------------------------
summary = []
for method in METHODS:
    me = runs[runs.method == method].set_index("seed")

    both = me.reached_K & base.reached_K
    af_cond = (base.q_to_K[both] / me.q_to_K[both])

    # A run that never reached K is counted as reaching it on the last query.
    q_me = me.q_to_K.fillna(BUDGET)
    q_base = base.q_to_K.fillna(BUDGET)
    af_cens = q_base / q_me

    diff = me.n_found - base.n_found
    wins = int((diff > 0).sum())
    ties = int((diff == 0).sum())
    losses = int((diff < 0).sum())

    summary.append({
        "method": method,
        "n_found_mean": me.n_found.mean(),
        "n_found_sd": me.n_found.std(),
        "EF": me.n_found.mean() / base.n_found.mean(),
        "first_hit_mean": me.first_hit.mean(),
        "AF_cond": af_cond.mean(),
        "AF_cond_sd": af_cond.std(),
        "AF_cond_n": int(both.sum()),
        "AF_censored": af_cens.mean(),
        "success_rate": me.reached_K.mean(),
        "wins": wins, "ties": ties, "losses": losses,
        "win_rate": wins / len(me),
        "mean_diff": diff.mean(),
    })
summary = pd.DataFrame(summary).set_index("method").loc[METHODS]

# --- report -----------------------------------------------------------------
print(f"pool: {cfg['pool']['campaign_file']}   budget: {BUDGET}"
      f"   seeds: {len(SEEDS)}   K: {K}\n")

print("targets found at the budget, and enrichment over random")
for m, r in summary.iterrows():
    print(f"  {m:11s} {r.n_found_mean:5.2f} +- {r.n_found_sd:4.2f}"
          f"   EF {r.EF:4.2f}x   first target at query {r.first_hit_mean:5.1f}")

print(f"\nqueries to {K} targets, and the acceleration factor")
for m, r in summary.iterrows():
    if m == BASE:
        q = runs[runs.method == m].q_to_K
        print(f"  {m:11s} {q.mean():5.1f} queries (baseline),"
              f" reached by {int(r.success_rate * len(SEEDS))}/{len(SEEDS)} seeds")
        continue
    q = runs[runs.method == m].q_to_K
    print(f"  {m:11s} {q.mean():5.1f} queries"
          f"   AF {r.AF_cond:4.2f} +- {r.AF_cond_sd:4.2f} (n = {int(r.AF_cond_n)})"
          f"   AF censored {r.AF_censored:4.2f}"
          f"   reached by {int(r.success_rate * len(SEEDS))}/{len(SEEDS)}")

print(f"\npaired against random, seed by seed ({len(SEEDS)} seeds)")
for m, r in summary.iterrows():
    if m == BASE:
        continue
    print(f"  {m:11s} {int(r.wins):2d} win  {int(r.ties):2d} tie  {int(r.losses):2d} loss"
          f"   mean {r.mean_diff:+5.1f} targets")

out = Path("results/metrics.csv")
summary.round(4).to_csv(out)
runs.to_csv("results/metrics_by_seed.csv", index=False)
print(f"\nsaved {out} and results/metrics_by_seed.csv")
