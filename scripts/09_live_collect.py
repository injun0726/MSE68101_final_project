"""Read the finished VASP runs and fill data/live_labels.csv.

Looks for a vasprun.xml under each proposed candidate:

    live_jobs/round_NN/<formula>/static/vasprun.xml   (preferred)
    live_jobs/round_NN/<formula>/**/vasprun.xml       (fallback, newest)

and records the band gap and whether that gap is direct, which is exactly
what one static calculation gives. Nothing is entered by hand, so a label in
the campaign and the number in the XML cannot drift apart.

    python scripts/09_live_collect.py
    python scripts/09_live_collect.py --round 1
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from pymatgen.io.vasp.outputs import Vasprun

parser = argparse.ArgumentParser()
parser.add_argument("--round", type=int, default=None,
                    help="only this round; default is every unfilled row")
parser.add_argument("--jobs", default="live_jobs")
args = parser.parse_args()

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
labels_path = Path("data/live_labels.csv")
if not labels_path.exists():
    sys.exit("data/live_labels.csv not found - run scripts/08_live_propose.py first")

labels = pd.read_csv(labels_path)
todo = labels[labels.gap.isna()]
if args.round is not None:
    todo = todo[todo["round"] == args.round]
if todo.empty:
    sys.exit("nothing left to collect")


def find_vasprun(round_no, formula):
    """The static run's vasprun.xml for one candidate, or None."""
    base = Path(args.jobs) / f"round_{int(round_no):02d}" / formula
    preferred = base / "static" / "vasprun.xml"
    if preferred.is_file():
        return preferred
    found = sorted(base.rglob("vasprun.xml"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    return found[0] if found else None


def lattice_from_relax(round_no, formula):
    """Relaxed cubic lattice constant, if the relax output is present."""
    base = Path(args.jobs) / f"round_{int(round_no):02d}" / formula
    for name in ("relax/CONTCAR", "CONTCAR"):
        path = base / name
        if path.is_file():
            try:
                from pymatgen.core import Structure
                return float(Structure.from_file(path).lattice.a)
            except Exception:
                return np.nan
    return np.nan


filled, missing, failed, unconverged = 0, [], [], []
for row in todo.itertuples():
    path = find_vasprun(row.round, row.formula)
    if path is None:
        missing.append(row.formula)
        continue
    try:
        run = Vasprun(str(path), parse_dos=False, parse_eigen=True)
        gap, cbm, vbm, is_direct = run.eigenvalue_band_properties
    except Exception as exc:
        failed.append((row.formula, type(exc).__name__))
        continue

    if not run.converged:
        # A run that did not converge is a spent query but not a label.  It is
        # recorded as an attempt so the budget still counts it, and the gap is
        # left empty so nothing downstream treats it as a result.
        unconverged.append(row.formula)
        mask = (labels["round"] == row.round) & (labels.formula == row.formula)
        labels.loc[mask, "converged"] = False
        labels.loc[mask, "collected_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        print(f"  {row.formula:12s} NOT CONVERGED - recorded as a spent attempt, not a label")
        continue

    mask = (labels["round"] == row.round) & (labels.formula == row.formula)
    labels.loc[mask, "gap"] = round(float(gap), 4)
    labels.loc[mask, "direct"] = bool(is_direct)
    labels.loc[mask, "a_relaxed"] = round(lattice_from_relax(row.round, row.formula), 4)
    labels.loc[mask, "converged"] = bool(run.converged)
    labels.loc[mask, "collected_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    filled += 1
    print(f"  {row.formula:12s} gap {gap:6.3f} eV  "
          f"{'direct' if is_direct else 'indirect':8s}")

labels.to_csv(labels_path, index=False)

# The query log is what makes the live campaign replayable.
with open(cfg["paths"]["live_query_log"], "a", encoding="utf-8") as handle:
    for row in labels[labels.formula.isin(
            [r.formula for r in todo.itertuples()])].dropna(subset=["gap"]).itertuples():
        handle.write(json.dumps({
            "mid": row.formula, "cached": False, "source": "live",
            "round": int(row.round), "result": {"gap": row.gap, "direct": bool(row.direct)},
            "collected_utc": getattr(row, "collected_utc", None),
        }) + "\n")

print(f"\nfilled {filled} row(s)")
if unconverged:
    print("spent but not counted as labels (did not converge):",
          ", ".join(unconverged))
if missing:
    print("no vasprun.xml found for:", ", ".join(missing))
    print("expected at live_jobs/round_NN/<formula>/static/vasprun.xml")
if failed:
    print("could not parse:", ", ".join(f"{f} ({e})" for f, e in failed))

done = labels.dropna(subset=["gap"])
if len(done):
    lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]
    hit = done.gap.between(lo, hi) & done.direct.astype(bool)
    print(f"\nlabels so far: {len(done)}   targets: {int(hit.sum())}")
