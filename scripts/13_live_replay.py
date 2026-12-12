"""Recompute every live number from the recorded log, without VASP.

The live labels are the evidence behind the bonus, so there has to be a way
to get from the stored record back to the figures that quote it.  This reads
results/live_query_log.jsonl -- which is what scripts/09 appended as each
calculation came back -- and data/live_labels.csv, which also holds the
prediction that was written down BEFORE each calculation existed.

It recalculates nothing in VASP.  It checks that the two files agree and
prints the numbers the talk uses.

    python scripts/13_live_replay.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]

log_path = Path(cfg["paths"]["live_query_log"])
labels_path = Path("data/live_labels.csv")
for p in (log_path, labels_path):
    if not p.is_file():
        sys.exit(f"{p} not found")

log = [json.loads(line) for line in log_path.open(encoding="utf-8")]
all_labels = pd.read_csv(labels_path)
# The oracle logs every candidate it is asked for, so once scripts/17 has run
# the log also holds the evaluation labels of entry 14. Those belong to
# scripts/18. Split the log the same way rather than comparing it whole.
is_eval = all_labels.get("pick", pd.Series("", index=all_labels.index)) == "eval"
labels = all_labels[~is_eval]
eval_formulas = set(all_labels[is_eval].formula)
done = labels.dropna(subset=["gap"]).reset_index(drop=True)

# --- the two records must agree -------------------------------------------
search_log = [e for e in log if e["mid"] not in eval_formulas]
assert len(search_log) + sum(e["mid"] in eval_formulas for e in log) == len(log), \
    "a log entry belongs to neither the search nor the evaluation set"
by_mid = {e["mid"]: e for e in search_log}
assert len(search_log) == len(by_mid), "the log has a duplicated candidate"
assert set(by_mid) == set(done.formula), "log and labels cover different candidates"
if eval_formulas:
    print(f"({len(eval_formulas)} evaluation labels excluded; see scripts/18)")
for row in done.itertuples():
    entry = by_mid[row.formula]
    assert abs(entry["result"]["gap"] - row.gap) < 1e-9, f"{row.formula}: gap disagrees"
    assert bool(entry["result"]["direct"]) == bool(row.direct), f"{row.formula}: directness disagrees"
print(f"log and labels agree on all {len(done)} candidates\n")

budget = int(0.1 * len(pd.read_csv(cfg["pool"]["live_pool_file"]))) \
    if "live_pool_file" in cfg["pool"] else 16

# --- the numbers ----------------------------------------------------------
err = done.gap - done.pred_gap
within = (err.abs() <= done.pred_sd)
within2 = (err.abs() <= 2 * done.pred_sd)
target = done.gap.between(lo, hi) & done.direct.astype(bool)

print(f"new DFT labels                 {len(done)}  (live budget {budget})")
conv = done.converged.astype(str).str.lower().isin(["true", "1", "1.0"])
print(f"all runs converged             {bool(conv.all())}  ({int(conv.sum())} / {len(done)})")
print(f"targets (direct, {lo}-{hi} eV)  {int(target.sum())} / {len(done)}")
print(f"direct gaps                    {int(done.direct.astype(bool).sum())} / {len(done)}")
print(f"mean predicted P(direct)       {done.p_direct.mean():.2f}")
print()
print(f"band gap MAE against the recorded predictions   {err.abs().mean():.4f} eV")
print(f"candidates over-predicted                       {int((err < 0).sum())} / {len(done)}")
print(f"measured gap within 1 predicted SD              {int(within.sum())} / {len(done)}")
print(f"measured gap within 2 predicted SD              {int(within2.sum())} / {len(done)}")
print(f"predicted gaps   {done.pred_gap.min():.3f} - {done.pred_gap.max():.3f} eV")
print(f"measured gaps    {done.gap.min():.3f} - {done.gap.max():.3f} eV"
      f"   (mean {done.gap.mean():.3f}, window starts at {lo})")
print()
print("per candidate, prediction recorded before the calculation:")
out = done[["formula", "pred_gap", "pred_sd", "p_direct", "gap", "direct", "a_relaxed"]].copy()
out["err"] = err.round(3)
print(out.round(3).to_string(index=False))

Path("results").mkdir(exist_ok=True)
out.to_csv("results/live_replay.csv", index=False)
print("\nsaved results/live_replay.csv")
