"""Build the campaign pool and its feature matrix.

The pool is filtered to candidates that are plausibly synthesisable, then
deduplicated by composition (keeping the lowest-hull polymorph) upstream in
scripts/03.  The feature matrix contains no label column.
"""

import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_all_features  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))

pool = pd.read_csv(cfg["pool"]["source"])
pool = pool[pool.ehull <= cfg["pool"]["ehull_max"]].reset_index(drop=True)
print(f"pool after ehull <= {cfg['pool']['ehull_max']}: {len(pool)}")

features = build_all_features(pool.formula.tolist())
print(f"features: {features.shape[1]} columns, {features.isna().sum().sum()} NaNs")

lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]
targets = pool.gap.between(lo, hi) & pool.direct
print(f"targets (direct gap in {lo}-{hi} eV): {int(targets.sum())}"
      f"  = {100 * targets.mean():.2f}% of the pool")

Path("data").mkdir(exist_ok=True)
# The feature matrix carries the material id as its index, so the pairing
# with the pool can be checked instead of assumed.  Row order alone is not
# evidence that row i of one file describes the same candidate as row i of
# the other; tests/test_no_peeking.py compares the ids.
features.index = pool["mid"].to_numpy()
features.index.name = "mid"

pool.to_csv(cfg["pool"]["campaign_file"], index=False)
features.to_csv(cfg["pool"]["features_file"])
print("saved", cfg["pool"]["campaign_file"], "and", cfg["pool"]["features_file"])
