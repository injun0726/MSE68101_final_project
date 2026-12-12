"""Do the campaign's own 150 labels predict the live ten worse than all 3,678?

Entry 11 reports that the live surrogate, trained on the whole frozen pool,
over-predicted all ten new compositions.  "It had too little data" is then not
available as an explanation -- but that is an argument, not a measurement,
until the smaller model is scored on the same ten compounds.  This refits the
campaign's own surrogates on exactly the labels they queried and scores them
there.

Three training sets, one test set:

    acquisition 150   the pt arm's queried labels, one model per seed
    random 150        the random arm's queried labels, one model per seed
    all 3,678         the live model itself, refit here as a check

No VASP and no new labels: the ten measured gaps are the same ten throughout,
and nothing here is selected using them.

    python scripts/16_live_model_size.py

Writes results/live_model_size.csv and prints the lines the talk quotes.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.features import build_all_features  # noqa: E402
from src.surrogate import TwoLabelSurrogate, p_in_window  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]
BUDGET = cfg["campaign"]["budget"]

frozen = pd.read_csv(cfg["pool"]["campaign_file"])
live_pool = pd.read_csv("data/live_pool.csv")
_lab = pd.read_csv("data/live_labels.csv")
# Evaluation labels (scripts/17) belong to scripts/18, not to this entry.
_lab = _lab[_lab.get("pick", "") != "eval"]
measured = _lab.dropna(subset=["gap"]).reset_index(drop=True)
curves = pd.read_csv("results/curves.csv")

# One featurisation for everything, so every model sees the same columns in the
# same order -- the same call scripts/08 makes.
all_formulas = frozen.formula.tolist() + live_pool.formula.tolist()
X_all = build_all_features(all_formulas).to_numpy(float)
X_frozen = X_all[:len(frozen)]
X_live = X_all[len(frozen):]

row_of_mid = {m: i for i, m in enumerate(frozen.mid)}
live_row = {f: i for i, f in enumerate(live_pool.formula)}
test_rows = np.array([live_row[f] for f in measured.formula])
X_test = X_live[test_rows]
y_test = measured.gap.to_numpy(float)
measured_set = set(measured.formula)

gap_all = frozen.gap.to_numpy(float)
direct_all = frozen.direct.astype(bool).to_numpy()


def score_model(model, tag, seed):
    """Error on the ten, and what the model would have picked from the 160."""
    mu, sd = model.posterior(X_test)
    err = mu - y_test
    acq = p_in_window(*model.posterior(X_live), lo, hi, beta=1.0) * model.p_direct(X_live)
    top5 = set(live_pool.formula.iloc[np.argsort(-acq)[:5]])
    return {
        "training_set": tag, "seed": seed, "n_train": None,  # set by the caller
        "mae": float(np.abs(err).mean()), "bias": float(err.mean()),
        "n_over": int((err > 0).sum()),
        "top5_in_measured": len(top5 & measured_set),
    }


rows = []
for arm, tag in (("pt", "acquisition 150"), ("random", "random 150")):
    for seed in sorted(curves.seed.unique()):
        q = curves[(curves.method == arm) & (curves.seed == seed) & (curves.step <= BUDGET)]
        idx = np.array([row_of_mid[m] for m in q.mid])
        assert len(idx) == BUDGET, f"{arm} seed {seed}: {len(idx)} queries, expected {BUDGET}"
        m = TwoLabelSurrogate(random_state=seed).fit(X_frozen[idx], gap_all[idx], direct_all[idx])
        r = score_model(m, tag, seed)
        r["n_train"] = len(idx)
        rows.append(r)

# round_no was 1 when scripts/08 proposed the live round, so this is that model.
full = TwoLabelSurrogate(random_state=1).fit(X_frozen, gap_all, direct_all)
r = score_model(full, "all 3,678", -1)
r["n_train"] = len(frozen)
rows.append(r)

out = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
out.to_csv("results/live_model_size.csv", index=False)

print(f"\ntest set: the {len(measured)} measured live compositions\n")
print(f"{'training set':<18}{'n':>6}{'MAE (eV)':>20}{'bias':>18}{'over':>8}{'top5 in the ten':>18}")
for tag in ("acquisition 150", "random 150", "all 3,678"):
    g = out[out.training_set == tag]
    n = int(g.n_train.iloc[0])
    if len(g) > 1:
        print(f"{tag:<18}{n:>6}{g.mae.mean():>13.3f} +- {g.mae.std(ddof=1):<5.3f}"
              f"{g.bias.mean():>12.3f} +- {g.bias.std(ddof=1):<5.3f}"
              f"{g.n_over.mean():>7.1f}{g.top5_in_measured.mean():>18.1f}")
    else:
        print(f"{tag:<18}{n:>6}{g.mae.iloc[0]:>13.3f}       "
              f"{g.bias.iloc[0]:>12.3f}       {g.n_over.iloc[0]:>7.0f}{g.top5_in_measured.iloc[0]:>18.0f}")

pt = out[out.training_set == "acquisition 150"].mae
fullmae = out[out.training_set == "all 3,678"].mae.iloc[0]
print(f"\nseeds whose 150-label model beat the full model: "
      f"{int((pt < fullmae).sum())} of {len(pt)}")
print("wrote results/live_model_size.csv")
