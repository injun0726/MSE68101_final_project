"""The two figures the live part of the talk needs.

s9  what came back, and the two models side by side on the ten nobody chose
s10 where the error sits against the width of the target window

Both are drawn from committed files only -- data/live_labels.csv and
results/live_predictions_all.csv -- and nothing is fitted here.

    python scripts/20_live_figures.py
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]
FIG = Path(cfg["paths"]["figures"]); FIG.mkdir(exist_ok=True)
plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 14, "axes.titlesize": 13.5,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11.5,
    "axes.spines.top": False, "axes.spines.right": False,
})

lab = pd.read_csv("data/live_labels.csv").dropna(subset=["gap"]).set_index("formula")
pred = pd.read_csv("results/live_predictions_all.csv")
full = pred[pred.model == "full_3678"].set_index("formula").mu
camp = pred[pred.model != "full_3678"].groupby("formula").mu.mean()

chosen = lab[lab.pick != "eval"]
drawn = [f for f in pd.read_csv("results/eval_sample.csv").formula if f in lab.index]
lim = (0, 4.35)

# --- s9: what came back, and the two models where neither chose -----------
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.0, 5.4))

ax.axhspan(lo, hi, color="tab:green", alpha=0.16, lw=0)
ax.text(0.1, 0.5 * (lo + hi), "target window", fontsize=12, color="0.25", va="center")
ax.plot(lim, lim, "k--", lw=1.2)
ax.scatter(chosen.pred_gap, chosen.gap, s=95, color="tab:red", zorder=3,
           label=f"the model's picks ({len(chosen)})")
ax.scatter([full[f] for f in drawn], [lab.gap[f] for f in drawn], s=95,
           facecolors="none", edgecolors="tab:orange", linewidths=2, zorder=3,
           label=f"at random ({len(drawn)})")
ax.plot([1.742], [1.701], "D", ms=12, color="tab:blue", zorder=4,
        label="CsCdCl$_3$ control")
ax.annotate("0.041 eV from its database value", xy=(1.742, 1.701),
            xytext=(2.15, 1.44), fontsize=11.5,
            arrowprops=dict(arrowstyle="->", lw=1.2))
ax.text(0.12, 4.25, "targets: 0 of 20\nevery one of the model's own picks\ncame back below its prediction", fontsize=12.5, va="top")
ax.set_xlim(0, 4.35); ax.set_ylim(0, 4.35)
ax.set_xlabel("predicted band gap, recorded first (eV)")
ax.set_ylabel("calculated band gap (eV)")
ax.set_title("twenty calculations of our own")
ax.legend(frameon=False, loc="upper right", borderaxespad=0.6)

# The comparison is single model against single model, so the right panel
# shows each campaign run's own error, not one ensemble averaged first.
ev = pd.read_csv("results/eval_compare.csv")
c_each = ev[ev.model.str.startswith("pt_seed_")].mae.to_numpy(float)
f_mae = float(ev[ev.model == "full_3678"].mae.iloc[0])
c_mae = float(c_each.mean())
rng = np.random.default_rng(0)
bx.axvline(hi - lo, color="k", ls="--", lw=1.4)
bx.text(hi - lo + 0.015, 1.56, f"target window {hi - lo:.2f} eV wide",
        ha="left", va="top", fontsize=12)
bx.scatter(c_each, 1.05 + rng.uniform(-0.13, 0.13, len(c_each)), s=70,
           facecolors="none", edgecolors="tab:purple", linewidths=1.8)
bx.text(0.58, 1.05, "each campaign run\n150 labels", fontsize=12,
        color="tab:purple", va="center")
bx.scatter([f_mae], [0.45], s=190, marker="D", color="tab:blue")
bx.text(0.58, 0.45, "one model\nall 3,678 labels", fontsize=12,
        color="tab:blue", va="center")
bx.plot([c_mae, c_mae], [0.86, 1.24], color="tab:purple", lw=2.5)
bx.text(c_mae, 1.27, f"{c_mae:.2f}", ha="center", fontsize=16,
        fontweight="bold", color="tab:purple")
bx.text(f_mae, 0.27, f"{f_mae:.2f}", ha="center", fontsize=16,
        fontweight="bold", color="tab:blue")
bx.annotate("", xy=(f_mae, 0.74), xytext=(c_mae, 0.74),
            arrowprops=dict(arrowstyle="<->", lw=1.5, color="0.35"))
bx.text(0.5 * (c_mae + f_mae) - 0.085, 0.63, f"{c_mae - f_mae:.2f} eV", ha="center",
        fontsize=13, color="0.25")
bx.set_xlim(0.56, 1.95); bx.set_ylim(0.05, 1.72)
bx.set_yticks([]); bx.spines["left"].set_visible(False)
bx.set_xlabel("mean absolute error on the ten nobody chose (eV)")
bx.set_title(f"twenty-four times the labels, "
             f"{int((c_each < f_mae).sum())} of {len(c_each)} runs below it")
fig.tight_layout(); fig.savefig(FIG / "s9_two_models.png", dpi=200); plt.close(fig)
print("  s9_two_models.png")

# --- s10: the error against the width of the window -----------------------
cv = pd.read_csv("results/cv_in_distribution.csv").mae.mean()
bars = [("inside the pool\nit learned", cv, "tab:blue"),
        ("outside it\nall 3,678 labels", f_mae, "tab:orange"),
        ("outside it\n150 labels", c_mae, "tab:red")]
fig, ax = plt.subplots(figsize=(7.6, 5.2))
for i, (name, v, c) in enumerate(bars):
    ax.bar(i, v, width=0.6, color=c)
    ax.text(i, v + 0.04, f"{v:.2f}", ha="center", fontsize=17, fontweight="bold", color=c)
ax.axhline(hi - lo, color="k", ls="--", lw=1.6)
ax.text(-0.42, hi - lo + 0.045, f"the target window is {hi - lo:.2f} eV wide",
        ha="left", fontsize=12.5)
ax.set_xticks(range(len(bars))); ax.set_xticklabels([b[0] for b in bars], fontsize=12.5)
ax.set_ylabel("mean absolute error (eV)")
ax.set_ylim(0, 1.62)
fig.tight_layout(); fig.savefig(FIG / "s10_inside_outside.png", dpi=200); plt.close(fig)
print("  s10_inside_outside.png")
print(f"\n  inside {cv:.3f} | outside, all labels {f_mae:.3f} | outside, 150 {c_mae:.3f}"
      f" | window {hi - lo:.2f}")
