"""Band gap error measured on a set that no method queried.

The diagnostic recorded during a run scores each method on its own unqueried
remainder.  The methods do not query the same candidates, so those numbers
come from different sets and cannot be compared directly.  This script fixes
the set: within one seed, the common set is every candidate that none of the
four methods queried inside the budget.  All four methods are then scored on
identical rows, so a difference between the curves is a difference between
the models and not between the sets.

The model refit here is the band gap half of TwoLabelSurrogate -- the same
forest, the same tree count, the same random_state as the campaign used.
The directness classifier takes no part in a band gap error, so it is not
refit.  One difference from the in-run diagnostic is deliberate: this refits
on exactly the first `step` queries, whereas the run reported the model as it
stood, last refit five queries earlier.  Every method is treated the same
way, so the comparison is unaffected.

Writes results/mae_common.csv.  Takes a few minutes: one forest per method,
seed and checkpoint.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.surrogate import N_TREES  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
camp = cfg["campaign"]
BUDGET = camp["budget"]
METHODS = camp["methods"]
SEEDS = camp["seeds"]
EVERY = cfg["metrics"]["checkpoint_every"]
CHECKPOINTS = list(range(EVERY, BUDGET + 1, EVERY))

curves = pd.read_csv(cfg["paths"]["results"])
pool = pd.read_csv(cfg["pool"]["campaign_file"])
features = pd.read_csv(cfg["pool"]["features_file"], index_col=0)

assert len(pool) == len(features), "pool and features are misaligned"
assert not ({"gap", "direct", "ehull"} & set(features.columns)), \
    "label column leaked into features"

X = features.to_numpy(dtype=float)
gap_true = pool.gap.to_numpy(dtype=float)
row_of = {mid: i for i, mid in enumerate(pool["mid"])}
n_pool = len(pool)

rows = []
t0 = time.time()
for seed in SEEDS:
    # The order in which each method queried, as row numbers into the pool.
    order = {}
    for method in METHODS:
        run = (curves[(curves.method == method) & (curves.seed == seed)]
               .sort_values("step"))
        assert len(run) == BUDGET, f"{method} seed {seed}: {len(run)} queries"
        order[method] = [row_of[m] for m in run["mid"]]

    queried_any = set().union(*(set(v) for v in order.values()))
    common = np.array(sorted(set(range(n_pool)) - queried_any))
    assert common.size, f"seed {seed}: nothing left unqueried"

    for method in METHODS:
        for step in CHECKPOINTS:
            seen = order[method][:step]
            reg = RandomForestRegressor(
                n_estimators=N_TREES, random_state=seed, n_jobs=-1
            ).fit(X[seen], gap_true[seen])
            mu = reg.predict(X[common])
            rows.append({
                "method": method, "seed": seed, "step": step,
                "n_common": int(common.size),
                "mae": float(np.abs(mu - gap_true[common]).mean()),
                "rmse": float(np.sqrt(((mu - gap_true[common]) ** 2).mean())),
            })
    print(f"seed {seed:2d} done   common set {common.size:5d} candidates"
          f"   {time.time() - t0:5.0f} s elapsed", flush=True)

mae = pd.DataFrame(rows)
out = Path(cfg["metrics"]["mae_common_file"])
out.parent.mkdir(exist_ok=True)
mae.to_csv(out, index=False)

print(f"\ncommon set per seed: {mae.n_common.min()}-{mae.n_common.max()}"
      f" of {n_pool} candidates")
print(f"\nMAE on the common set at {BUDGET} queries (eV)")
final = mae[mae.step == BUDGET]
print(final.groupby("method").mae.agg(["mean", "std"]).round(3).loc[METHODS].to_string())
print(f"\nsaved {out} ({len(mae)} rows)")
