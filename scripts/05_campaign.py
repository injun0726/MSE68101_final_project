"""Run every campaign: each method, each seed, same pool and same budget.

The random baseline uses the same pool, the same budget and the same seeds as
every model-driven method, so the only difference between the curves is how
the next candidate is chosen.
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.campaign import run_campaign  # noqa: E402
from src.oracle import frozen_oracle  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
camp, tgt = cfg["campaign"], cfg["target"]

pool = pd.read_csv(cfg["pool"]["campaign_file"])
features = pd.read_csv(cfg["pool"]["features_file"], index_col=0)

# The campaign must never see a label except through the oracle.
LABELS = {"gap", "direct", "ehull"}
assert not (LABELS & set(features.columns)), "label column leaked into features"
assert len(pool) == len(features), "pool and features are misaligned"

X = features.to_numpy(dtype=float)
window = (tgt["gap_lo"], tgt["gap_hi"])

# The campaign is run with no access to the true gaps at all.
#
# run_campaign can take a diagnostic_gaps array and record how wrong the
# surrogate is about candidates it has not queried.  It reads that array
# only after a pick has been made, so it cannot steer a choice -- but it
# still hands the whole answer key to the function, and that is a weaker
# guarantee than not handing it over.  The same measurement now lives in
# scripts/11_mae_common.py, which refits from the recorded query order
# after the campaign is finished and scores every method on one common
# set, so nothing is lost by passing None here.
diagnostic_gaps = None

Path("results").mkdir(exist_ok=True)
# Only the frozen log is rewritten here.  The live log is a separate file
# so that rerunning this campaign cannot delete the DFT labels.
log_path = Path(cfg["paths"]["frozen_query_log"])
if log_path.exists():
    log_path.unlink()

curves = []
for method in camp["methods"]:
    for seed in camp["seeds"]:
        oracle = frozen_oracle(pool, log_path=log_path)
        curve = run_campaign(
            pool, X, oracle, window, method, seed,
            budget=camp["budget"], n_start=camp["n_start"],
            beta=camp["beta"], refit_every=camp["refit_every"],
            diagnostic_gaps=diagnostic_gaps,   # None: see above
        )
        # One query must mean one revealed candidate.
        assert oracle.n_unique == len(curve), "budget accounting is wrong"
        curves.append(curve)
    done = pd.concat(curves)
    last = done[(done.method == method) & (done.step == camp["budget"])]
    print(f"{method:11s} found {last.n_found.mean():5.2f} +- {last.n_found.std():4.2f}"
          f"   first hit at {last.first_hit.mean():6.1f}")

out = pd.concat(curves, ignore_index=True)
out.to_csv(cfg["paths"]["results"], index=False)
print("\nsaved", cfg["paths"]["results"], f"({len(out)} rows)")
