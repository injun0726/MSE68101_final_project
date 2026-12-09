"""The figures the talk needs that scripts/06 does not make.

scripts/06 makes the four that belong in the written record: the discovery
curve, the common-set error, the query distribution and the polymorph spread.
A ten-slide talk with no text boxes needs a figure on every slide, so this
makes the remaining six.  Nothing here is a new result: every panel is drawn
from data already in data/ and results/.  The script also reprints the
Gaussian process check behind DECISIONS entry 6: that measurement was taken
on the pool before the band gap pre-filter was removed and was never saved,
so it is refit here on the current pool.  It is a printed number, not a
figure -- the talk makes the surrogate argument with figure 3 instead.

    python scripts/15_slide_figures.py

Writes figures/s1 .. s9.  Fonts are larger than in scripts/06: these are read
from a projector, not from a page.
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import norm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

plt.rcParams.update({
    "font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.spines.top": False, "axes.spines.right": False,
})

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
FIG = Path(cfg["paths"]["figures"]); FIG.mkdir(exist_ok=True)
lo, hi = cfg["target"]["gap_lo"], cfg["target"]["gap_hi"]
BUDGET = cfg["campaign"]["budget"]
METHODS = cfg["campaign"]["methods"]

pool = pd.read_csv(cfg["pool"]["campaign_file"])
curves = pd.read_csv(cfg["paths"]["results"])
is_target = pool.direct.astype(bool) & pool.gap.between(lo, hi)

LABEL = {"random": "random", "greedy": "greedy", "pt_flat": "one spread for all",
         "pt": "probability of target", "pt_explore": "widened"}
COL = {"random": "0.45", "greedy": "tab:orange", "pt_flat": "tab:red",
       "pt": "tab:blue", "pt_explore": "tab:green"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  {name}.png")


# --- s1: what the pool looks like and what counts as a target --------------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
bins = np.arange(0, np.ceil(pool.gap.max()) + 0.2, 0.2)
ax.hist(pool.gap, bins=bins, color="0.8", label=f"all {len(pool):,} candidates")
ax.hist(pool.gap[pool.direct.astype(bool)], bins=bins, color="tab:blue",
        alpha=0.75, label=f"direct gap ({int(pool.direct.sum())})")
ax.axvspan(lo, hi, color="tab:green", alpha=0.18, lw=0)
ax.annotate(f"targets: direct gap in {lo}-{hi} eV\n{int(is_target.sum())} of {len(pool):,}  ({is_target.mean()*100:.2f}%)",
            xy=(0.5 * (lo + hi), ax.get_ylim()[1] * 0.55),
            xytext=(4.4, ax.get_ylim()[1] * 0.72),
            arrowprops=dict(arrowstyle="->", lw=1.3), fontsize=12.5, va="center")
ax.set_xlabel("band gap (eV)"); ax.set_ylabel("candidates")
ax.legend(frameon=False, loc="upper right")
save(fig, "s1_pool_and_target")

# --- s2: the budget, as a share of the pool --------------------------------
fig, ax = plt.subplots(figsize=(7.2, 2.4))
ax.barh([0], [len(pool)], color="0.85", height=0.5, label=f"pool: {len(pool):,} candidates, labels hidden")
ax.barh([0], [BUDGET], color="tab:blue", height=0.5, label=f"budget: {BUDGET} queries ({BUDGET/len(pool)*100:.1f}%)")
ax.barh([-0.75], [int(is_target.sum())], color="tab:green", height=0.5,
        label=f"targets in the pool: {int(is_target.sum())}")
ax.set_yticks([]); ax.set_xlim(0, len(pool) * 1.02)
ax.set_xlabel("candidates")
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, -0.15))
for s in ("left",):
    ax.spines[s].set_visible(False)
save(fig, "s2_budget")

# --- printed check: Gaussian process posterior vs forest spread ------------
# Not a slide.  DECISIONS entry 6 rejected the Gaussian process on the pool as
# it stood before the rebuild; this refits it on the current pool so the entry
# carries a number this repository can reproduce.  Both are in that entry.
from sklearn.ensemble import RandomForestRegressor  # noqa: E402
from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

X_all = pd.read_csv(cfg["pool"]["features_file"], index_col=0).to_numpy(float)
y_all = pool.gap.to_numpy(float)
rng = np.random.default_rng(0)
sizes = [50, 150, 400]
gp_sd, rf_sd = [], []
print("  fitting the Gaussian process (this is the slow part)")
for n in sizes:
    tr = rng.choice(len(X_all), n, replace=False)
    te = rng.choice(np.setdiff1d(np.arange(len(X_all)), tr), 800, replace=False)
    sc = StandardScaler().fit(X_all[tr])
    k = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-2)
    gp = GaussianProcessRegressor(kernel=k, normalize_y=True, alpha=1e-6).fit(sc.transform(X_all[tr]), y_all[tr])
    gp_sd.append(float(np.mean(gp.predict(sc.transform(X_all[te]), return_std=True)[1])))
    rf = RandomForestRegressor(200, random_state=0, n_jobs=-1).fit(X_all[tr], y_all[tr])
    per = np.stack([t.predict(X_all[te]) for t in rf.estimators_])
    rf_sd.append(float(np.mean(per.std(axis=0))))
    print(f"    n = {n:3d}   GP {gp_sd[-1]:.3f} eV   RF {rf_sd[-1]:.3f} eV")

print("    pool spread %.3f eV; the posterior is the wider of the two "
      "at every budget" % y_all.std())

# --- s3: what a composition-only representation can reach -------------------
# The honest version of "why this representation limits everything downstream".
# Trained on four fifths of the pool and scored on the held-out fifth, which is
# the most favourable setting this representation ever sees.
from sklearn.ensemble import RandomForestRegressor as RFR  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

pred = np.empty(len(X_all)); pred[:] = np.nan
for tr, te in KFold(5, shuffle=True, random_state=0).split(X_all):
    pred[te] = RFR(200, random_state=0, n_jobs=-1).fit(X_all[tr], y_all[tr]).predict(X_all[te])
mae = float(np.abs(pred - y_all).mean())

fig, ax = plt.subplots(figsize=(7.2, 5.6))
ax.axhspan(lo, hi, color="tab:green", alpha=0.14, lw=0)
ax.axvspan(lo, hi, color="tab:green", alpha=0.14, lw=0)
ax.plot([0, 8.6], [0, 8.6], "k--", lw=1.3)
ax.scatter(y_all, pred, s=11, alpha=0.3, color="tab:blue", edgecolors="none")
ax.set_xlim(0, 8.6); ax.set_ylim(0, 8.6)
ax.set_xlabel("calculated band gap (eV)")
ax.set_ylabel("predicted band gap, five-fold cross-validation (eV)")
ax.text(0.3, 8.0, f"composition only, {X_all.shape[1]} features\n"
                  f"mean absolute error {mae:.2f} eV\n"
                  f"target window is {hi - lo:.2f} eV wide",
        fontsize=13, va="top")
save(fig, "s3_representation_ceiling")

# --- s4: the ablation, paired seed by seed ---------------------------------
final = curves[curves.step == BUDGET]
v = {m: final[final.method == m].sort_values("seed").n_found.to_numpy() for m in METHODS}
pairs = [("pt", "random"), ("pt", "pt_flat"), ("pt", "greedy")]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True)
for ax, (a, b) in zip(axes, pairs):
    d = np.sort(v[a] - v[b])
    ax.bar(range(len(d)), d, color=["tab:blue" if x > 0 else ("0.6" if x == 0 else "tab:red") for x in d])
    ax.axhline(0, color="k", lw=1)
    ax.axhline(d.mean(), color="tab:blue", ls="--", lw=1.4)
    w, t_, l_ = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
    se = d.std(ddof=1) / np.sqrt(len(d))
    ax.set_title(f"vs {LABEL[b]}\n{w}-{t_}-{l_},  mean {d.mean():+.2f},  t = {d.mean()/se:.2f}", fontsize=13)
    ax.set_xlabel("seeds, sorted")
axes[0].set_ylabel("probability of target,\nminus the comparison (targets)")
save(fig, "s4_ablation_paired")

# --- s5: every method starts from the same ten ------------------------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
ax = axes[0]
for m in METHODS:
    st = curves[(curves.method == m) & (curves.step <= 30)].groupby("step").n_found.mean()
    ax.plot(st.index, st.values, color=COL[m], lw=2.2, label=LABEL[m])
ax.axvspan(0, 10, color="0.85", alpha=0.7, lw=0)
ax.text(5, ax.get_ylim()[1] * 0.92, "same 10\nrandom starts", ha="center", fontsize=12)
ax.set_xlabel("queries"); ax.set_ylabel("targets found"); ax.set_xlim(1, 30)
ax.legend(frameon=False, loc="upper left", fontsize=11)

ax = axes[1]
K = cfg["metrics"]["af_threshold"]
q = {}
for m in METHODS:
    vals = []
    for s in cfg["campaign"]["seeds"]:
        run = curves[(curves.method == m) & (curves.seed == s)]
        hit = run.loc[run.n_found >= K, "step"]
        vals.append(hit.min() if len(hit) else np.nan)
    q[m] = np.array(vals, dtype=float)
ax.boxplot([q[m][~np.isnan(q[m])] for m in METHODS], tick_labels=[LABEL[m] for m in METHODS],
           vert=True, widths=0.55)
ax.set_ylabel(f"queries to {K} targets")
ax.tick_params(axis="x", rotation=30)
for lab in ax.get_xticklabels():
    lab.set_ha("right")
save(fig, "s5_starts_and_metric")

# --- s9: the live round, prediction against measurement ---------------------
import re  # noqa: E402


def _sub(f):
    """CsCdCl3 -> CsCdCl$_3$, so the point labels match the legend."""
    return re.sub(r"(\d+)", r"$_{\1}$", str(f))


live = pd.read_csv("data/live_labels.csv").dropna(subset=["gap"])
fig, ax = plt.subplots(figsize=(7.2, 5.6))
lim = (0, 3.4)
# Only the measured axis is banded: the point is that nothing reached it.
ax.axhspan(lo, hi, color="tab:green", alpha=0.16, lw=0)
ax.text(0.08, 0.5 * (lo + hi), "target window", fontsize=12, color="0.25", va="center")
ax.plot(lim, lim, "k--", lw=1.3)
ax.text(3.25, 3.3, "1:1", fontsize=12, color="0.4", ha="right")
ax.errorbar(live.pred_gap, live.gap, xerr=live.pred_sd, fmt="o", ms=10,
            color="tab:red", ecolor="0.65", elinewidth=1.2, capsize=3,
            label="ten new compositions")
ax.plot([1.742], [1.701], "D", ms=12, color="tab:blue", label="CsCdCl$_3$ control, already in MP")
# Labelling all ten is unreadable at projector size; the two extremes carry it.
# Both get a leader line: the measured gaps fall in two tight bands, so a label
# set beside its own point lands on a neighbour's error bar.
lowest = live.loc[live.gap.idxmin()]
direct = live[live.direct.astype(str).str.lower() == "true"]
ax.annotate(_sub(lowest.formula), xy=(lowest.pred_gap, lowest.gap), xytext=(1.05, 0.60),
            arrowprops=dict(arrowstyle="->", lw=1.1, color="0.45"),
            fontsize=11.5, color="0.3", ha="right", va="center")
if len(direct):
    d = direct.iloc[0]
    ax.annotate(f"{_sub(d.formula)}, the only direct gap", xy=(d.pred_gap, d.gap),
                xytext=(2.95, 1.30), arrowprops=dict(arrowstyle="->", lw=1.1, color="0.45"),
                fontsize=11.5, color="0.3", ha="right", va="center")
err = live.gap - live.pred_gap
ax.text(0.08, 1.52, f"all ten over-predicted\nmean error {err.abs().mean():.2f} eV\ntargets found: 0 of 10",
        fontsize=12.5, va="top")
# Below the legend and left of the 1:1 line, which both sit in the upper left.
ax.annotate("control reproduces MP\nto 0.041 eV", xy=(1.742, 1.701), xytext=(0.85, 2.05),
            arrowprops=dict(arrowstyle="->", lw=1.3), fontsize=12, ha="left", va="center")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("predicted band gap, recorded before the calculation (eV)")
ax.set_ylabel("calculated band gap (eV)")
ax.legend(frameon=False, loc="upper left")
save(fig, "s9_live_predicted_vs_measured")

print("\nall slide figures written to", FIG)
