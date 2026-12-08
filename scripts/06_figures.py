"""Figures for the talk.  One figure per checklist item it has to support.

Each slide carries a title that states the finding and a figure that shows
the evidence, so every figure here is built to be read on its own: axis
labels with units, a legend, and a shaded band for the seed-to-seed spread.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
FIG = Path(cfg["paths"]["figures"])
FIG.mkdir(exist_ok=True)

curves = pd.read_csv(cfg["paths"]["results"])
pool = pd.read_csv(cfg["pool"]["campaign_file"])
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]

LABEL = {
    "random": "random search",
    "greedy": "greedy (no uncertainty, no distance)",
    "pt_flat": "probability of target, one spread for all",
    "pt": "probability of target",
    "pt_explore": "probability of target, widened",
}
COLOUR = {"random": "0.45", "greedy": "tab:orange", "pt_flat": "tab:red",
          "pt": "tab:blue", "pt_explore": "tab:green"}


def band(ax, frame, column, label, colour):
    stats = frame.groupby("step")[column].agg(["mean", "std"])
    ax.plot(stats.index, stats["mean"], label=label, color=colour, lw=1.8)
    ax.fill_between(stats.index, stats["mean"] - stats["std"],
                    stats["mean"] + stats["std"], color=colour, alpha=0.18, lw=0)


# --- A7: the headline result ------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
for method in cfg["campaign"]["methods"]:
    band(ax, curves[curves.method == method], "n_found",
         LABEL[method], COLOUR[method])
ax.set_xlabel("queries (one query = one DFT calculation)")
ax.set_ylabel(f"targets found\n(direct gap, {lo}-{hi} eV)")
ax.legend(frameon=False, loc="upper left")
ax.margins(x=0)
fig.tight_layout()
fig.savefig(FIG / "a7_targets_vs_queries.png", dpi=200)
plt.close(fig)

# --- A8a: the phenomenon.  Error on a set no method chose -------------------
# The in-run diag_mae column scores every method on its own leftovers, which
# are different rows for every method.  scripts/11_mae_common.py scores them
# all on the candidates none of them queried.  Without that file there is no
# honest version of this figure, so say so and skip it.
mae_path = Path(cfg["metrics"]["mae_common_file"])
if mae_path.exists():
    mae = pd.read_csv(mae_path)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for method in cfg["campaign"]["methods"]:
        band(ax, mae[mae.method == method], "mae", LABEL[method], COLOUR[method])
    ax.set_xlabel("queries")
    ax.set_ylabel("band gap error on candidates\nno method queried (eV)")
    ax.legend(frameon=False)
    ax.margins(x=0)
    fig.tight_layout()
    fig.savefig(FIG / "a8a_mae_common.png", dpi=200)
    plt.close(fig)
    final_mae = mae[mae.step == cfg["campaign"]["budget"]]
    print("band gap error at the budget, common set "
          f"({int(mae.n_common.min())}-{int(mae.n_common.max())} candidates per seed):")
    print(final_mae.groupby("method").mae.agg(["mean", "std"]).round(3).to_string())
else:
    print(f"{mae_path} missing: run scripts/11_mae_common.py for figure A8a")

# --- A8b: the cause.  Where the queries went --------------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.2))
# The bins must cover the whole pool.  An earlier version stopped at 5 eV,
# which dropped 521 candidates (14.2% of the pool, the largest gap is 8.4 eV)
# -- and dropped a different share from each method: 14.5% of what random
# queried against 3.8% of what pt queried.  With density=True each curve is
# then renormalised over a differently truncated support, so the comparison
# the figure is making would be between distributions of different widths.
bins = np.arange(0, np.ceil(pool.gap.max()) + 0.2, 0.2)
ax.hist(pool.gap, bins=bins, density=True, color="0.8",
        label=f"pool (all {len(pool):,} candidates)")
for method in ["random", "greedy", "pt"]:
    ax.hist(curves[curves.method == method].gap, bins=bins, density=True,
            histtype="step", lw=1.8, color=COLOUR[method], label=LABEL[method])
ax.axvspan(lo, hi, color="tab:green", alpha=0.10, lw=0)
ax.set_xlabel("band gap of the queried candidate (eV)")
ax.set_ylabel("density")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "a8b_query_distribution.png", dpi=200)
plt.close(fig)

# The number that ties A8b to A8a: how much of the gap range the training
# data of each method actually covers.
print("\nqueried band gaps, and how much of the pool range they cover:")
print(f"  pool        median {pool.gap.median():4.2f} eV,"
      f" 5-95% {pool.gap.quantile(0.05):4.2f}-{pool.gap.quantile(0.95):4.2f} eV")
for method in cfg["campaign"]["methods"]:
    q = curves[curves.method == method].gap
    inside = ((q >= lo) & (q <= hi)).mean()
    print(f"  {method:11s} median {q.median():4.2f} eV,"
          f" 5-95% {q.quantile(0.05):4.2f}-{q.quantile(0.95):4.2f} eV,"
          f" {inside:5.1%} of queries inside the window")

# --- A9: the resolution the pool itself cannot deliver ----------------------
# The polymorph spread must come from the file that still has every
# polymorph in it; cfg["pool"]["source"] is already deduplicated.
raw = pd.read_csv(cfg["pool"]["raw_source"])
size = raw.groupby("formula")["gap"].size()
spread = (raw.groupby("formula")["gap"].max()
          - raw.groupby("formula")["gap"].min())[size > 1]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
ax.hist(spread, bins=40, color="tab:purple", alpha=0.75)
ax.axvline(0.22, color="k", ls="--", lw=1.4)
ax.annotate("width of one emission colour, 0.22 eV",
            xy=(0.22, ax.get_ylim()[1] * 0.78), xytext=(0.9, ax.get_ylim()[1] * 0.78),
            arrowprops=dict(arrowstyle="->", lw=1.1), fontsize=9, va="center")
ax.set_xlabel("band gap spread between polymorphs of one composition (eV)")
ax.set_ylabel("number of compositions")
fig.tight_layout()
fig.savefig(FIG / "a9_polymorph_spread.png", dpi=200)
plt.close(fig)

# --- the numbers the talk quotes --------------------------------------------
final = curves[curves.step == cfg["campaign"]["budget"]]
print("targets found at budget:")
print(final.groupby("method").n_found.agg(["mean", "std"]).round(2).to_string())
print("\nqueries to the first target:")
print(final.groupby("method").first_hit.agg(["mean", "std"]).round(1).to_string())
base = final[final.method == "random"].n_found.mean()
# Targets found at the same budget, divided by random: that is the
# enrichment factor.  The acceleration factor is a ratio of queries to a
# fixed target count and is reported by scripts/10_metrics.py.
print("\nenrichment over random (targets found at the same budget):")
for method in cfg["campaign"]["methods"]:
    print(f"  {method:11s} {final[final.method == method].n_found.mean() / base:.2f}x")
print(f"\npolymorph spread: mean {spread.mean():.3f} eV, median {spread.median():.3f},"
      f" max {spread.max():.3f}  (n = {len(spread)})")
print("saved figures to", FIG)
