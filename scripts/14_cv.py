"""How well the model does INSIDE the distribution it learned.

The live round is scored against a model trained on the whole frozen pool,
so the comparison it deserves is that same model measured on frozen data it
has not seen.  This is a 5-fold cross-validation: each fold trains on about
80% of the pool and is scored on the held-out fifth.

Two numbers come out.

  band gap MAE    how far off the predictions are, in eV.
  top-10 targets  the acquisition is applied to the held-out fold and the
                  ten highest-scoring candidates are taken.  How many of
                  them are targets is the in-distribution counterpart of
                  the ten live candidates.

Both are internal estimates on frozen data, not a held-out test set reserved
from the start, and the ten live candidates are not the same test paper as a
held-out fold.  The comparison is indicative.

    python scripts/14_cv.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.surrogate import N_TREES  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]
TOP_K = 10
N_FOLDS = 5
SEED = 0

pool = pd.read_csv(cfg["pool"]["campaign_file"])
features = pd.read_csv(cfg["pool"]["features_file"], index_col=0)
assert list(features.index) == list(pool["mid"]), "features are not aligned to the pool"

X = features.to_numpy(dtype=float)
gap = pool.gap.to_numpy(dtype=float)
direct = pool.direct.to_numpy().astype(int)
is_target = (direct == 1) & (gap >= lo) & (gap <= hi)

print(f"pool {len(pool)}   targets {int(is_target.sum())} ({is_target.mean() * 100:.2f}%)")
print(f"{TOP_K} candidates drawn at random would contain {is_target.mean() * TOP_K:.2f} targets\n")

rows = []
for fold, (tr, te) in enumerate(KFold(N_FOLDS, shuffle=True, random_state=SEED).split(X), 1):
    reg = RandomForestRegressor(N_TREES, random_state=SEED, n_jobs=-1).fit(X[tr], gap[tr])
    clf = RandomForestClassifier(N_TREES, random_state=SEED, n_jobs=-1).fit(X[tr], direct[tr])

    per_tree = np.stack([t.predict(X[te]) for t in reg.estimators_])
    mu, sd = per_tree.mean(axis=0), per_tree.std(axis=0) + 1e-9
    p_dir = clf.predict_proba(X[te])[:, 1]

    # The same acquisition the live proposal used: beta = 1.
    score = (norm.cdf((hi - mu) / sd) - norm.cdf((lo - mu) / sd)) * p_dir
    top = np.argsort(-score)[:TOP_K]

    rows.append({
        "fold": fold,
        "n_train": len(tr),
        "n_test": len(te),
        "mae": float(np.abs(mu - gap[te]).mean()),
        "direct_accuracy": float((clf.predict(X[te]) == direct[te]).mean()),
        "targets_in_top10": int(is_target[te][top].sum()),
    })
    r = rows[-1]
    print(f"  fold {fold}  train {r['n_train']}  MAE {r['mae']:.3f} eV"
          f"  directness {r['direct_accuracy'] * 100:.1f}%"
          f"  targets in top {TOP_K}: {r['targets_in_top10']}")

cv = pd.DataFrame(rows)
print(f"\nband gap MAE        {cv.mae.mean():.3f} +- {cv.mae.std():.3f} eV")
print(f"directness accuracy {cv.direct_accuracy.mean() * 100:.1f}%")
print(f"targets in top {TOP_K}   {cv.targets_in_top10.mean():.1f} +- {cv.targets_in_top10.std():.1f}"
      f"   (random would give {is_target.mean() * TOP_K:.2f})")

Path("results").mkdir(exist_ok=True)
cv.to_csv("results/cv_in_distribution.csv", index=False)
print("\nsaved results/cv_in_distribution.csv")
