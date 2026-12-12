# Decisions

Each entry: what was chosen, what the alternative was, why. Every claim with
a number next to it was measured, not assumed.

Numbers marked **[pre-rebuild]** were measured on the earlier pool of 2,515
compositions, before the band gap pre-filter was removed (entry 12). They are
kept because the decision they supported was made on them and was not
revisited; they are not current pool statistics.

---

## 1. Application: direct-gap halide semiconductors

**Chosen.** Find halides whose band gap is direct and falls in a fixed energy
window, using as few DFT calculations as possible.

**Alternatives rejected**
- *Superhard materials (shear modulus, Pugh ratio).* The label needs an
  elastic tensor, which is a workflow not already in hand.
- *Oxide redox cycling (oxygen vacancy formation energy).* Needs a relaxed
  40-atom supercell per query; too heavy for the compute available.
- *Specific LED colours (red / green / blue windows).* Rejected on measured
  grounds, see entry 4.

**Why this one.** The label is a band gap and the directness of that gap,
both of which come out of one static DFT calculation at a known geometry.

**Scope.** A direct gap in the visible range is a necessary condition for
visible emission and nothing more. It is an electronic-structure filter, and
the project does not claim to identify emitters, predict luminescence, or
evaluate a device. The target is stated that way throughout.

---

## 2. Pool: Materials Project ternary halides, deduplicated, hull-filtered

**Chosen.** Every ternary compound containing F, Cl, Br or I that has a
computed band gap, **with no filter on the value of that gap** (entry 12).
Deduplicated by composition keeping the lowest energy above hull. Filtered to
`e_above_hull <= 0.05 eV/atom`.

| | value |
|---|---|
| raw entries pulled | 10,020 |
| unique compositions | 5,914 |
| after `e_above_hull <= 0.05` | **3,678** |
| metals (gap = 0) | 597, 16.2% |
| direct-gap candidates | 972 |

Pool size is above 1,500, so the budget is 150 queries rather than 10% of
the pool.

**Alternatives rejected**
- *Restrict to the perovskite stoichiometry ABX3.* 630 entries, around 400
  after deduplication, which forces a budget of 40 queries. Too short a curve
  to separate methods. It also assumes the answer is a perovskite.
- *Keep every polymorph as its own candidate.* The descriptors are
  composition-only, so polymorphs would be identical inputs with different
  labels. Measured: **1,355 compositions have more than one polymorph and
  their band gaps differ by 0.759 eV on average** (median 0.431, max 7.507).

**Why hull-filtered.** Stability is used as a pool filter rather than a hidden
label, so the campaign searches among candidates that are plausibly
synthesisable. This keeps the number of hidden labels at two.

---

## 3. Labels hidden: band gap and directness of the gap

**Chosen.** One query reveals both, because one static calculation produces
both. Stability is not hidden (entry 2).

---

## 4. Target: a direct gap anywhere in the visible range, not a colour

**Chosen.** A target is a candidate with a **direct** gap and
**1.77 eV <= Eg <= 3.10 eV** (400-700 nm). **226 of 3,678 candidates, 6.14%.**

**Alternative rejected: a specific LED colour window.** Blue emission needs
roughly 2.53-2.75 eV, a window 0.22 eV wide. How many direct-gap candidates
a window of each width contains, on the current pool:

| window half-width about 2.64 eV | candidates | target rate |
|---|---|---|
| +-0.11 eV (one colour) | 34 | **0.92%** |
| +-0.30 eV | 89 | 2.42% |
| +-0.50 eV | 152 | 4.13% |
| +-0.75 eV | 244 | 6.63% |

At 0.92% a 150-query budget would be expected to turn up about one target by
chance, which is too few for any curve to separate methods. **[pre-rebuild]**
A campaign measured on the narrowest window found no enrichment over random
at all (0.00x).

The reason is not the budget alone. Two independent measurements both exceed
the 0.22 eV that a colour would require:

- the surrogate's band gap error after 150 queries is **1.57 eV**, measured
  on candidates no method queried (entry 10);
- polymorphs of one composition differ by **0.759 eV** on average (entry 2).

A colour-resolved target is therefore not reachable with composition-only
descriptors at this budget. The limitation is reported in the talk rather
than hidden.

---

## 5. Loop: Bayesian optimisation, not active learning

**Chosen.** BO: choose the candidate most likely to be a target.

**Alternative rejected: active learning (uncertainty sampling).** **[pre-rebuild]**
Measured over 5 seeds at budget 150:

| loop | targets found | band gap error on the unqueried pool |
|---|---|---|
| BO (probability of target) | 22.4 +- 2.4 | 1.052 |
| random | 14.0 +- 3.9 | 0.946 |
| AL (uncertainty sampling) | 11.8 +- 2.8 | 0.981 |

Uncertainty sampling found fewer targets than random *and* did not beat
random on prediction error. It spends its budget on chemically unusual
candidates that do not help elsewhere. The decision was taken on these
numbers and was not re-measured after the pool rebuild; the current
comparison of five methods is entry 10.

---

## 6. Surrogate: random forests, not a Gaussian process

**Chosen.** Random forest regression for the gap, with the spread across
trees as the measure of uncertainty; random forest classification for
directness, with the vote fraction as the probability.

The tree spread is **ensemble disagreement, not a calibrated posterior.** It
is used as if it were a standard deviation in the acquisition, which is an
approximation and is reported as one.

Two later measurements show how weak that estimate is. The live round
recorded a predicted spread for each candidate before the calculation: of ten
candidates, **none** had its true gap inside one predicted standard deviation
and four inside two (entry 11). And removing the spread from the acquisition
entirely costs nothing measurable (entry 7). The spread is kept because the
acquisition is defined in terms of it, not because it has been shown to carry
information.

**Alternative rejected: Gaussian process with a Matern kernel.** **[pre-rebuild]**
Measured: the posterior standard deviation stayed at **1.10-1.14 eV** for 50,
150 and 400 training points, against a pool standard deviation of 1.343 eV.
Held-out R^2 at n = 150: GP 0.19, random forest 0.28.

*Hypothesis for why*, not itself measured: in 45 to 129 standardised
dimensions with at most 150 points, every pair of candidates is far apart
under the kernel, so the posterior stays near the prior and the acquisition
degenerates towards random choice. The numbers above are the grounds for
rejecting the GP; the explanation is offered as the likely mechanism.

**Re-measured on the current pool** for the talk (`scripts/15_slide_figures.py`),
because the numbers above were never saved and the pool has since changed:

| training points | GP posterior | random forest tree spread |
|---|---|---|
| 50 | 2.03 eV | 1.65 eV |
| 150 | 1.84 eV | 1.69 eV |
| 400 | 1.54 eV | 1.38 eV |

against a pool band gap spread of 2.11 eV. **This is a weaker statement than
the one above**: on the current pool the GP posterior does contract, from 96%
of the pool spread at 50 points to 73% at 400. What survives is that it sits
above the forest's at every training size. The decision to use a forest was
taken on the pre-rebuild measurement and was not revisited; the talk does not
claim the posterior never moved.

---

## 7. Acquisition: probability that the candidate is a target

**Chosen.** `P(lo <= Eg <= hi) * P(direct)`, with the first factor read off a
normal approximation to the tree spread.

**The two factors are multiplied as though independent.** The gap and its
directness are not independent, so this is an approximation of convenience,
not a joint probability. It is reported as such.

Four comparisons run alongside it so the role of uncertainty is measured
rather than asserted:
- `random` - the baseline.
- `greedy` - `1[lo <= mu <= hi] * p_direct`, the `sd -> 0` limit of the
  acquisition. **It removes two things at once**: the uncertainty and the
  graded distance to the window, because in that limit a candidate predicted
  at the centre and one predicted just inside the edge score the same. A tie
  between `greedy` and `pt` therefore does not say which of the two mattered,
  which is why the next arm exists.
- `pt_flat` - every candidate is given the **same** predicted spread, the
  median of the predicted ones at that step. The graded distance survives and
  only the candidate-to-candidate variation in uncertainty is gone, so
  `pt` against `pt_flat` isolates what that variation is worth.
- `pt_explore` - the same probability with every predicted uncertainty
  multiplied by `beta = 2`.

**On `beta`: it was never tuned, because `beta = 1` is the definition.** The
acquisition is stated as the probability that a candidate is a target. At
`beta = 1` the score is that probability, unmodified; any other value
deliberately widens a posterior that the model already reported. So `beta = 1`
is the setting that needs no argument, and `beta != 1` is the one that does.
`pt` has used `beta = 1` since it was written; nothing was selected.

`pt_explore` at `beta = 2` is the usual way of buying exploration, run as a
control rather than as a candidate: it found **19.70 +- 5.09 targets against
21.70 +- 5.26**, so the standard heuristic did not help here.

**`beta` is not swept, and that is deliberate.** The premise of the project is
that a query is expensive: one campaign is 150 DFT calculations, so a sweep
over four settings at 20 seeds would be 12,000 of them spent on tuning rather
than on searching. Choosing a value after seeing which one won would also sit
badly beside the rule in entry 10 that the metrics were fixed before the
results were read.

**The per-candidate spread does carry information, and the ablation has to be
done carefully to see it.** Measured over 20 seeds:

| arm | graded distance | per-candidate sd | targets at 150 | paired vs `pt` |
|---|---|---|---|---|
| `greedy` | no | no | 21.45 +- 5.77 | 9-1-10, t = 0.17 |
| `pt_flat` | yes | no | **18.50 +- 2.52** | **4-1-15, t = -2.76** |
| `pt` | yes | yes | 21.70 +- 5.26 | - |

Against `greedy` the full acquisition is indistinguishable. Against `pt_flat`
it wins **15 of 20 seeds by 3.20 targets, t = 2.76**.

`pt_flat` is the arm that supports a claim about the uncertainty, because it
differs from `pt` in one thing. `greedy` differs in two, so its tie says only
that a differently built acquisition reaches the same count -- **why the two
end level was not measured**, and no cancellation between the two changes was
demonstrated. What the pair of comparisons supports is narrow: *within this
probability-shaped acquisition, using a per-candidate spread beats using one
spread for all; a hard in-or-out rule does as well as either.*

**What the spread is doing is sharpening, not exploring.** With one spread for
all candidates -- the median, about 1.7 eV, against a window 1.33 eV wide --
`P(window)` is nearly flat in `mu`, so the ranking falls to `P(direct)`. That
is visible in what each arm queried:

| | inside the window | direct gap |
|---|---|---|
| `pt_flat` | 31.1% | **44.2%** |
| `greedy` | 35.0% | 40.6% |
| `pt` | **40.8%** | 39.1% |

`pt_flat` asked the largest share of its questions about direct gaps and the
smallest about candidates inside the window. That is consistent with the
directness term carrying more of the ranking once the window probability stops
varying from candidate to candidate, **though the ranking was not decomposed
to show it**. `pt`, which keeps the per-candidate spread, landed inside the
window most often. `greedy` reaches the same count as `pt` by a different
route; why the two end level was not measured.

The spread is not an explicit exploration bonus added to the score. It sets
**the width of the predicted probability over the target window**, candidate
by candidate, and so how sharply the mean prediction is trusted. Widening it
uniformly (`beta = 2`) found fewer targets here; that is a result about this
acquisition at this budget and not a general finding that exploration does not
help.

**On `beta`.** It is a **scaling factor on the predicted uncertainty**, not an
exploration dial with a tuned setting. Enlarging the predicted uncertainty
makes the window probability flatter across candidates. `beta = 1` found more
targets than `beta = 2` (21.70 against 19.70; paired 11-1-8, t = 1.49), so the
plain probability is the headline and the widened one is reported as the
comparison it is. Neither widening the uncertainty nor removing it changes the
result much, which is consistent with the spread being a weak estimate to
begin with (entry 6, and the live calibration in entry 11).

---

## 8. Starting points: 10 random picks, counted against the budget

**Chosen.** 10, drawn uniformly from the pool with the campaign seed. Every
method is given the identical 10 starts for a given seed -- verified in
`tests/test_no_peeking.py` -- so the curves differ only in how candidates are
chosen afterwards.

At the 6.14% target rate, 10 starts contain 0.6 targets on average, so most
runs begin with no positive example at all and the classifier falls back to
its smoothed rate until one appears.

**Alternative rejected: a diverse or stratified start.** It would need a
notion of coverage over the pool, which uses information about candidates
whose labels are still hidden.

---

## 9. Refit every 5 queries

**Chosen.** Refitting after every query costs five times the compute and did
not change the curves within their seed-to-seed spread.

---

## 10. Metrics

**Chosen.** Five numbers, all produced by `scripts/10_metrics.py` from
`results/curves.csv`. The random baseline uses the same pool, the same budget
and the same 20 seeds, so the seed is the only shared source of variation.

| metric | random | greedy | pt_flat | pt | pt_explore |
|---|---|---|---|---|---|
| targets found at 150 | 9.10 +- 2.25 | 21.45 +- 5.77 | 18.50 +- 2.52 | **21.70 +- 5.26** | 19.70 +- 5.09 |
| enrichment over random | 1.00x | 2.36x | 2.03x | **2.38x** | 2.16x |
| queries to 5 targets | 83.6 | 49.0 | 52.9 | **44.6** | 48.7 |
| acceleration factor, conditional | - | 1.94 +- 0.87 | 1.72 +- 0.58 | **2.02 +- 0.85** | 1.85 +- 0.73 |
| acceleration factor, censored | - | 2.03 | 1.81 | **2.19** | 1.96 |
| seeds reaching 5 targets | 19/20 | 20/20 | 20/20 | 20/20 | 20/20 |
| record against random, by seed | - | **20-0-0** | 19-0-1 | **19-1-0** | 19-0-1 |

**The threshold K = 5 was fixed before these results were read.** At a 6.14%
target rate the random baseline needs about 163 queries to reach 10 targets,
which is beyond the budget, so a threshold of 10 would have been unreachable
for most seeds.

**Survivorship.** The acceleration factor is a ratio of queries-to-K, so it
exists only for seeds where both methods reached K. One random seed never
did, so the conditional value averages 19 seeds and says so. A censored
version counts a seed that never reached K as reaching it on the last query,
which understates random's need and overstates the method's: pt 2.19,
pt_explore 1.96, greedy 1.50. Both versions are reported.

**Why the paired record.** The standard deviations overlap, so mean +- sd
alone is weak evidence. Compared seed by seed, pt beat random in 19 of 20
seeds and tied in the twentieth, by 12.6 targets on average.

### The cost: prediction away from the target region

`scripts/11_mae_common.py` scores every method on the candidates that **no**
method queried in that seed (3,089-3,247 of 3,678), so all five are measured
on identical rows rather than on their own leftovers.

| | band gap error at 150 queries | worse than random in |
|---|---|---|
| random | 1.369 +- 0.055 eV | - |
| greedy | 1.503 +- 0.061 eV | 17 of 20 seeds |
| pt_flat | 1.545 +- 0.089 eV | **20 of 20 seeds** |
| pt | 1.575 +- 0.088 eV | **20 of 20 seeds** |
| pt_explore | 1.587 +- 0.083 eV | **20 of 20 seeds** |

**No method's model gets worse.** All five improve from 1.75 eV at the tenth
query. The loops that find the most targets improve the least: pt ends
**0.206 eV worse than random**, greedy 0.134 eV worse.

What the queries show. Share of the 150 spent on metals, which are 16.2% of
the pool and can never be targets:

| | random | greedy | pt_flat | pt | pt_explore |
|---|---|---|---|---|---|
| queries on metals | 15.4% | 7.6% | 6.3% | **6.1%** | 6.2% |
| band gap error | 1.369 | 1.503 | 1.545 | 1.575 | 1.587 |

Random queries metals twice as often as any model-driven arm and ends with the
smallest error; the model-driven arms sit together at 6-8% and 1.50-1.59 eV.
**The two columns are not in the same order** -- `pt` queries the fewest metals
and is not the worst -- so this is not evidence that the missing metals cause
the extra error. It is what sampling bias looks like: a target-directed search
queries a narrower slice of the pool and its model of the rest improves less.
Which part of that slice costs how much was not measured.

The target hunter stops sampling metals, so its training set stops containing
them, so it predicts them badly. This is the known exploitation cost of a
Bayesian loop, shown here as a phenomenon (`figures/a8a`) and a cause
(`figures/a8b`), not asserted.

---

## 11. Live oracle: cubic ABX3 compositions absent from the Materials Project

**Chosen.** The bonus asks for new labels, not recomputed ones, so the live
pool is built from charge-balanced A(+1)B(+2)X(-1)3 combinations whose
Goldschmidt tolerance factor lies between 0.80 and 1.10, with every
composition MP already has removed. 321 combinations pass the tolerance
filter; 160 survive the MP check.

**Chemical plausibility is not filtered.** Tolerance factor and charge balance
are the only screens, so the live pool contains combinations no one would
expect to form. This is stated rather than hidden: the point is that the
labels are new, not that the compositions are promising.

**Alternative rejected: recompute candidates already in the frozen pool.**
MP holds the same quantity for those, so the labels would not be new.

**Protocol**, identical for every live candidate: the ideal cubic cell from
ionic radii is the starting geometry, then a cell relaxation (`ISIF = 3`,
`IBRION = 2`, PBE, `ENCUT = 520`, `ISPIN = 1`, Gamma-centred mesh with
`a x N >= 30 A`), run twice -- the second from the first run's CONTCAR, so the
plane-wave basis is rebuilt for the relaxed cell. **The gap is read from the
final electronic structure of that converged relaxation, not from a separate
static run**: the files carry `NSW = 300` and `IBRION = 2`, and describing them
as static calculations would misstate what was run. In the second relaxation
the lattice constant moved by 0.00% and the residual pressure was 0.03-0.42
kBar, so the cell was converged and the basis matches the final cell.

The starting constant from `2(r_B + r_X)` is a few percent off, and in both
directions: measured over the ten candidates it moved by **-5.84% to +11.67%**
(KSnCl3 the largest). That is why the cell is relaxed rather than used as
given.

`ENCUT = 520 eV` is the Materials Project standard value, used here so the
live calculations sit on the same energy scale as the frozen pool. It is not
the result of a convergence test on these compositions. POTCARs follow the MP
set: `Cs_sv`, `Rb_sv`, `K_sv`, `Sn_d` and the plain potentials for the rest.

`ISYM` is left at its default, so the cubic symmetry is held through the
relaxation and only the lattice constant moves. Zero forces and a low residual
pressure under that constraint say nothing about dynamical or thermodynamic
stability, and no such claim is made.

**Batching.** All ten candidates were proposed in one batch. Splitting them
into rounds would have refit the surrogate between batches, but ten labels
cannot show a model improving, so the rounds would have been form without
content. One batch means the selection is concentrated in one chemistry and
there is no chance to correct that mid-way, which is reported as a limitation
rather than as a design feature.

**`beta = 1` for the live proposal** (entry 7): it is the setting that found
more targets over 20 frozen seeds.

**What the ten labels showed.** Predicted gaps 1.75-3.01 eV, measured gaps
0.18-0.92 eV: **every one over-predicted**, MAE 1.868 eV, 0 targets, 1 of 10
direct against a mean predicted `P(direct)` of 0.65. Of the ten, **none** had
its measured gap within one predicted standard deviation and four within two.

**Control.** The same protocol applied to CsCdCl3, which MP holds as a 5-atom
Pm-3m entry (mp-568544): our relaxed lattice constant 5.334 A against MP's
5.264 A (+1.33%), our gap **1.701 eV against MP's 1.742 eV**, both indirect.
**One compound does not establish the accuracy of the other ten**; it lowers
the chance that a gross setting error explains the 1.868 eV, and that is all it
does. A second control, CsSnI3, stopped before its first electronic step and is
excluded.

**What is not claimed.** Three things are plausible contributors to the live
error and **none of them was measured**: composition-only descriptors carry no
structural information; the MP entries the model learned from and an ideal
cubic prototype are not the same structural population; and nine of the ten
candidates share a B site from one group and the same halide, so their errors
need not be independent. A fourth, that the model had too few labels, is
tested in entry 14: on a random sample the fuller model is the better of the
two, so labels do help -- and both remain far outside the window.

In particular the project did **not** compute a distorted structure for any of
these compositions, so it has not shown what the stable phase is, nor which
way tilting would move the gap. The tolerance factors (0.80-0.93) and the held
cubic symmetry are facts about the input, not evidence about the ground state.

No claim is made about generalisation to the whole 160-candidate live pool,
nor about live search efficiency against random, which has no control arm
here, nor about the stability or synthesisability of any of the ten.

---

## 12. The band gap pre-filter was removed from the pool

**Chosen.** Pull every ternary halide that has a computed band gap, whatever
its value.

**What was wrong before.** The pool was built with `band_gap=(0.1, 5.0)`,
which excluded every metal. The band gap is the hidden label, so filtering
the pool by it decides part of the answer before the campaign starts: the
loop was never given a chance to waste a query on a metal, because the metals
had already been removed by hand.

**What changed when it was removed:**

| | before | after |
|---|---|---|
| pool | 2,515 | 3,678 |
| metals | 0 | 597 (16.2%) |
| targets | 229 (9.11%) | 226 (6.14%) |
| enrichment, pt over random | 1.83x | **2.38x** |

The honest pool is harder -- the target rate falls from 9.11% to 6.14% -- and
the result is stronger, because random search suffers more from the extra
metals than the loop does. The leakage was found and removed before the final
numbers were taken; the stale numbers above are kept here so the correction
is on the record.

It is also what makes entry 10's cost measurement meaningful: without metals
in the pool there is nothing for the loop to stop sampling.

---

## 13. Corrections made after external review

Each of these was found by review of the code rather than by a failing test,
and each is recorded here with what it changed.

**The greedy acquisition had a sign error.** It scored
`-|mu - centre| * p_direct`. The first factor is negative, so multiplying by
the directness probability *raised* the score of a candidate the model
believed was indirect: at 0.5 eV from the window centre, `p_direct = 0.1`
scored -0.05 and beat `p_direct = 0.9` at -0.45. Over 20 seeds that arm
picked direct gaps 25.9% of the time, below random choice at 27.0% and below
the pool's own 26.4% -- it was being actively steered away from the thing it
was supposed to look for.

| | before the fix | after |
|---|---|---|
| targets at 150 | 11.3 +- 3.5 | **21.45 +- 5.77** |
| enrichment | 1.24x | **2.36x** |
| direct gaps among its picks | 25.9% | 40.6% |

The claim this project previously made from that number -- that handling the
uncertainty roughly doubles the targets found -- **does not survive the fix**
(entry 7). The `pt` and `random` arms are independent runs and are unchanged.

**The pool-feature alignment test compared row counts only.** Equal lengths do
not show that row *i* of one file describes the same candidate as row *i* of
the other. The feature matrix now carries the material id as its index and the
test compares the ids in order.

**The campaign was handed the answer key.** `run_campaign` accepted the true
gaps to record a diagnostic error, read only after each pick. That cannot
steer a choice, but it is a weaker guarantee than not passing them at all, and
the same measurement already lives in `scripts/11_mae_common.py`, which refits
from the recorded query order after the run. The campaign now receives `None`.

**The query log was one file.** `scripts/05` deletes its log at the start of
every run, and the ten DFT labels were in that file. A rerun would have
destroyed the evidence behind the bonus. Frozen and live logs are now separate
files and only the frozen one is rewritten.

**"Everything is fit on the queried subset only" was too strong.** The missing
descriptor values are filled with the median over the whole pool. The median is
computed from descriptors, which are known for every candidate before any
query, and never from a label, so no label crosses -- but the sentence is true
of the surrogate and the scaler and not of that fill, and now says so.

## 14. Does a fuller model predict these better? Only a random sample can say

**The question.** The live surrogate was trained on all 3,678 frozen labels,
so "it had too little data" was never available as an explanation for entry
11's result -- but that was an argument, not a measurement. Refitting the
campaign's own surrogates on exactly the labels they queried and scoring them
against the full-pool model answers it, provided the test set is fair.

**The ten are not a fair test set.** They are the full-pool model's own top
ten by acquisition. That model is therefore scored exactly where it was most
optimistic, and over-prediction is what optimism looks like when the truth is
0.512 eV; the smaller models never chose those compounds. Any comparison on
the ten is tilted against the fuller model, and `scripts/16_live_model_size.py`
duly finds what that tilt predicts:

| training set | n | MAE on the ten | all ten over-predicted |
|---|---|---|---|
| acquisition 150, `pt`, 20 seeds | 150 | 1.633 +- 0.333 eV | 20 of 20 seeds |
| random 150, 20 seeds | 150 | 1.864 +- 0.271 eV | 20 of 20 seeds |
| all 3,678, the live model | 3,678 | 1.868 eV | yes |

The last row reproduces entry 11's 1.868 eV from an independent refit, which
is the check that the script fits the model the live round used. Nothing else
in this table should be read as a difference in skill.

**A random sample settles it.** `scripts/17_eval_propose.py` drew ten live
candidates with seed 0 from the 149 that carry no f-block site, froze every
model's prediction over the whole live pool before any of them was
calculated, and wrote the inputs; `scripts/18_eval_compare.py` scores from
that frozen file and fits nothing. No model chooses the test set and every
model is scored on the same compounds.

| scored on the random ten | MAE |
|---|---|
| campaign 150, `pt`, 20 single models | 1.401 +- 0.221 eV (0.968 to 1.759) |
| all 3,678, single model | **1.201 eV** |

**The fuller model is the better of the two, by 0.200 eV.** Only 3 of 20
campaign seeds beat it, sign test p = 0.003; compound by compound it is
closer on 7 of 10, which at n = 10 is p = 0.34 and suggestive rather than
decided. The direction is the opposite of the table above, which is the
clearest evidence that the table above measures the confound and not the
models.

**What else the random sample overturns.** Over-prediction is not a property
of these models: only 9 of the 21 over-predict every compound in the sample,
and the full-pool model *under*-predicts AgBeF3 (1.738 against a measured
2.100). Entry 11's "all ten over-predicted" is true of the ten and is a
consequence of how they were chosen.

**What it does not overturn.** Both models are far outside anything useful:
1.2 and 1.4 eV of error against a target window 1.33 eV wide, and **no target
in the sample** -- 0 of 10, as in entry 11, so 0 across all nineteen live
compositions measured. More labels help, and not nearly enough. The frozen
result in entry 10 is untouched; this is about the surrogate's accuracy
outside the snapshot, not about the acquisition, which has no control arm
here.

**The halide family is not the explanation.** Mean absolute error of the
full-pool model by halide: F 0.856 eV (n = 2), Cl 0.854 (n = 1), Br 1.116
(n = 3), I 1.524 (n = 4). The iodides the first ten were made of are the
worst but not dramatically, and the counts are too small for more than a
direction.

**Protocol for the nine new labels.** Identical to entry 11 except two
changes, both recorded before they were run. `ISPIN = 2` with a MAGMOM,
because the sample contains Co, Fe and Ni on the B site, whose non-magnetic
solution is not the ground state and whose gap under `ISPIN = 1` would not
mean anything; and one cell relaxation rather than two, after checking that
the first and second runs of round 1 agree in energy and in gap. The INCAR is
`live_jobs/round_01/INCAR` with `SYSTEM`, `ISPIN` and `MAGMOM` changed and
nothing else; KPOINTS are Gamma-centred `ceil(30 / a)` from the POSCAR
lattice, the rule that reproduces all ten round-1 grids. These differences
affect the labels' absolute values, not the comparison, which scores both
models on the same compounds.

**Budget.** The slide says new labels count toward the same query budget, and
that budget is stated per campaign. The live round is not a campaign -- it has
no baseline, no seed repetition and reports no efficiency metric -- and
`scripts/05_campaign.py` reads the frozen oracle only, so no campaign was ever
trained on a live label. These nine are evaluation labels on top of that:
chosen after the search ended, trained on by nothing, selecting nothing.
Scripts 13 and 16 exclude them, so no search number moves. That reading is
this project's, not something the course confirmed.

**A bug these labels exposed.** Appending rows whose gap was not yet known put
NaN into the boolean `direct` and `converged` columns, and pandas then stored
the existing True and False as 1.0 and 0.0; read back from csv those are the
strings "1.0" and "0.0", and `bool("0.0")` is True. No value was lost -- the
query log and the csv still agreed on every label -- but `scripts/13` caught
the inconsistency on its next run. Both writers now coerce those columns
before saving.

---

## AI policy

Claude (Anthropic) was used for: topic selection and the feasibility
measurements above, the first draft of the code in `src/` and `scripts/`, and
review of the figures. Every design decision in this file was checked against
a measured number before being adopted. The author can explain every line of
the submitted code; anything that could not be explained was rewritten.
