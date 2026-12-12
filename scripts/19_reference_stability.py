"""How much does the reference in entry 14 move on its own?

Entry 14 compares twenty campaign models against one full-pool model, so the
comparison is only as good as that single reference. This refits the full-pool
model on the same 3,678 labels with nothing changed but the forest's
random_state, and scores each fit on the same random sample. If the reference
moves as much as the difference being claimed, the claim is noise.

    python scripts/19_reference_stability.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_all_features  # noqa: E402
from src.surrogate import TwoLabelSurrogate  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
frozen = pd.read_csv(cfg["pool"]["campaign_file"])
live = pd.read_csv("data/live_pool.csv")
labels = pd.read_csv("data/live_labels.csv").dropna(subset=["gap"]).set_index("formula")
sample = list(pd.read_csv("results/eval_sample.csv").formula)

X = build_all_features(frozen.formula.tolist() + live.formula.tolist()).to_numpy(float)
Xf, Xl = X[:len(frozen)], X[len(frozen):]
row = {f: i for i, f in enumerate(live.formula)}
gap, direct = frozen.gap.to_numpy(float), frozen.direct.astype(bool).to_numpy()
idx = [row[f] for f in sample]
y = np.array([labels.gap[f] for f in sample], dtype=float)

mae = []
for rs in range(6):
    mu, _ = TwoLabelSurrogate(random_state=rs).fit(Xf, gap, direct).posterior(Xl)
    mae.append(float(np.abs(mu[idx] - y).mean()))
    print(f"  random_state {rs}   MAE {mae[-1]:.3f} eV")

a = np.array(mae)
print(f"\nfull-pool model on the same {len(sample)}, forest seed only: "
      f"{a.mean():.3f} +- {a.std(ddof=1):.3f} eV, range {a.max() - a.min():.3f}")
print("compare with the campaign seed spread and the difference in entry 14.")
