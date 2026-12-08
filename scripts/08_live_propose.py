"""Propose the next few candidates for you to calculate by hand.

    python scripts/08_live_propose.py                 # 4 model picks
    python scripts/08_live_propose.py --model 4 --random 0

The surrogate starts from the whole frozen pool, so it is informed from the
first live round: there is no reason to spend real calculations on random
starts when 3,678 labels already exist. Every round adds the new live labels
to that training set and refits.

--random is kept for completeness and defaults to 0. Random picks are not
part of this campaign: with a handful of candidates they would be neither a
baseline nor a statistic, and the headline comparison against random comes
from the 20-seed frozen campaign where it is measurable.

The predicted gap is recorded for every proposal before the calculation is
run, so the surrogate is on record rather than being judged after the fact.

Writes a POSCAR per candidate to live_jobs/round_NN/<formula>/ and a row per
candidate to data/live_labels.csv. Fill those rows with
scripts/09_live_collect.py once the runs are back.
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
parser.add_argument("--model", type=int, default=4, help="model-picked per round")
parser.add_argument("--random", type=int, default=0, help="random-picked per round")
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]

frozen = pd.read_csv(cfg["pool"]["campaign_file"])
live = pd.read_csv("data/live_pool.csv")

labels_path = Path("data/live_labels.csv")
COLUMNS = ["round", "formula", "pick", "pred_gap", "pred_sd", "p_direct",
           "gap", "direct", "a_relaxed", "converged",
           "proposed_utc", "collected_utc"]
if labels_path.exists():
    labels = pd.read_csv(labels_path)
    for column in COLUMNS:
        if column not in labels.columns:
            labels[column] = np.nan
    # Rows written before the warm-start design have no 'pick'; they were
    # drawn at random, so they join the random group.
    labels["pick"] = labels["pick"].fillna("random")
else:
    labels = pd.DataFrame(columns=COLUMNS)

unfilled = labels[labels.gap.isna()]
if len(unfilled):
    print(f"{len(unfilled)} proposal(s) have no gap yet:")
    print(unfilled[["round", "formula", "pick"]].to_string(index=False))
    print("\nRun scripts/09_live_collect.py first, then try again.")
    sys.exit(0)

# The live budget is 10% of the live pool, and attempts count against it
# whether or not they produced a label.
budget = max(1, int(round(0.1 * len(live))))
spent = len(labels)
if spent + args.model + args.random > budget:
    room = budget - spent
    sys.exit(f"live budget is {budget} and {spent} have been spent; "
             f"asking for {args.model + args.random} more would exceed it "
             f"(room for {max(0, room)})")
print(f"live budget {budget}, spent {spent}, proposing {args.model + args.random}")

round_no = int(labels["round"].max()) + 1 if len(labels) else 1
already = set(labels.formula)
free = live[~live.formula.isin(already)].reset_index(drop=True)
if free.empty:
    sys.exit("every candidate in the live pool has been proposed")

# One featurisation call for frozen and live together, so both end up with
# the same element-fraction columns in the same order.
done = labels.dropna(subset=["gap"])
train_formulas = frozen.formula.tolist() + done.formula.tolist()
all_features = build_all_features(train_formulas + free.formula.tolist())
X_train = all_features.iloc[:len(train_formulas)].to_numpy(float)
X_free = all_features.iloc[len(train_formulas):].to_numpy(float)

gap_train = np.concatenate([frozen.gap.to_numpy(float), done.gap.to_numpy(float)])
direct_train = np.concatenate([
    frozen.direct.astype(bool).to_numpy(),
    done.direct.astype(str).str.lower().isin(["true", "1", "yes"]).to_numpy(),
])

print(f"training on {len(gap_train)} labels "
      f"({len(frozen)} frozen + {len(done)} live)")

model = TwoLabelSurrogate(random_state=round_no).fit(X_train, gap_train, direct_train)
mu, sd = model.posterior(X_free)
p_dir = model.p_direct(X_free)
# beta = 1, the same value the campaign's headline method uses.  The
# acquisition is defined as the probability that a candidate is a target, and
# at beta = 1 the score is that probability, unmodified.  Any other value
# deliberately distorts it, so beta = 1 is the setting that needs no argument
# rather than the one that was chosen.
score = p_in_window(mu, sd, lo, hi, beta=1.0) * p_dir
free = free.assign(pred_gap=mu, pred_sd=sd, p_direct=p_dir, score=score)

rng = np.random.default_rng(round_no)
model_picks = free.nlargest(min(args.model, len(free)), "score")
rest = free[~free.formula.isin(model_picks.formula)]
n_random = min(args.random, len(rest))
random_picks = rest.iloc[rng.choice(len(rest), n_random, replace=False)] if n_random else rest.head(0)

stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
job_dir = Path(f"live_jobs/round_{round_no:02d}")
job_dir.mkdir(parents=True, exist_ok=True)

print(f"\n=== round {round_no} ===")
new_rows = []
for kind, picks in [("model", model_picks), ("random", random_picks)]:
    for row in picks.itertuples():
        folder = job_dir / row.formula
        folder.mkdir(exist_ok=True)
        make_structure(row.A, row.B, row.X).to(
            filename=str(folder / "POSCAR"), fmt="poscar")
        print(f"  [{kind:6s}] {row.formula:12s} a_start {row.a_start:.2f} A  "
              f"predicted gap {row.pred_gap:.2f} +- {row.pred_sd:.2f} eV  "
              f"P(direct) {row.p_direct:.2f}")
        new_rows.append({
            "round": round_no, "formula": row.formula, "pick": kind,
            "pred_gap": round(float(row.pred_gap), 4),
            "pred_sd": round(float(row.pred_sd), 4),
            "p_direct": round(float(row.p_direct), 4),
            "gap": np.nan, "direct": np.nan, "a_relaxed": np.nan,
            "converged": np.nan, "proposed_utc": stamp, "collected_utc": np.nan,
        })

pd.concat([labels, pd.DataFrame(new_rows)], ignore_index=True)[COLUMNS] \
  .to_csv(labels_path, index=False)

print(f"\nPOSCARs in {job_dir}/")
print("MAGMOM: 0.6 per atom, except Mn/Fe/Co/Ni 5.0, Cu 1.73, Eu 10.0 "
      "(POSCAR order: A, B, X, X, X)")
print("When the runs are back: python scripts/09_live_collect.py")
