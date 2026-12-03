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
comparison of four methods is entry 10.

---

## 6. Surrogate: random forests, not a Gaussian process

**Chosen.** Random forest regression for the gap, with the spread across
trees as the measure of uncertainty; random forest classification for
directness, with the vote fraction as the probability.

The tree spread is **ensemble disagreement, not a calibrated posterior.** It
is used as if it were a standard deviation in the acquisition, which is an
approximation and is reported as one.

**Alternative rejected: Gaussian process with a Matern kernel.** **[pre-rebuild]**
Measured: the posterior standard deviation stayed at **1.10-1.14 eV** for 50,
150 and 400 training points, against a pool standard deviation of 1.343 eV.
Held-out R^2 at n = 150: GP 0.19, random forest 0.28.

*Hypothesis for why*, not itself measured: in 45 to 129 standardised
dimensions with at most 150 points, every pair of candidates is far apart
under the kernel, so the posterior stays near the prior and the acquisition
degenerates towards random choice. The numbers above are the grounds for
rejecting the GP; the explanation is offered as the likely mechanism.

---

## 7. Acquisition: probability that the candidate is a target

**Chosen.** `P(lo <= Eg <= hi) * P(direct)`, with the first factor read off a
normal approximation to the tree spread.

**The two factors are multiplied as though independent.** The gap and its
directness are not independent, so this is an approximation of convenience,
not a joint probability. It is reported as such.

Three comparisons run alongside it so the role of uncertainty is visible
rather than asserted:
- `random` - the baseline.
- `greedy` - mean prediction only, uncertainty ignored entirely.
- `pt_explore` - the same probability with every predicted uncertainty
  multiplied by `beta = 2`.

**On `beta`.** It is a **scaling factor on the predicted uncertainty**, not an
exploration dial with a tuned setting. Enlarging the predicted uncertainty
makes the window probability flatter across candidates, which indirectly
favours ones the model is unsure about. Measured over 20 seeds, `beta = 1`
found more targets than `beta = 2` (21.7 +- 5.3 against 19.7 +- 5.1), so the
plain probability is the headline method and the widened one is reported as
the comparison it is.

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

| metric | random | greedy | pt | pt_explore |
|---|---|---|---|---|
| targets found at 150 | 9.1 +- 2.3 | 11.3 +- 3.5 | **21.7 +- 5.3** | 19.7 +- 5.1 |
| enrichment over random | 1.00x | 1.24x | **2.38x** | 2.16x |
| queries to 5 targets | 83.6 | 71.8 | **44.6** | 48.7 |
| acceleration factor, conditional | - | 1.44 +- 0.84 | **2.02 +- 0.85** | 1.85 +- 0.73 |
| seeds reaching 5 targets | 19/20 | 20/20 | 20/20 | 20/20 |
| record against random, by seed | - | 14-1-5 | **19-1-0** | 19-0-1 |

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
method queried in that seed (3,137-3,217 of 3,678), so all four are measured
on identical rows rather than on their own leftovers.

| | band gap error at 150 queries |
|---|---|
| random | 1.361 +- 0.054 eV |
| greedy | 1.454 +- 0.091 eV |
| pt | 1.568 +- 0.095 eV |
| pt_explore | 1.576 +- 0.084 eV |

**No method's model gets worse.** All four improve from 1.750 eV at the tenth
query. The loop that finds the most targets improves the least: pt ends
**0.207 eV worse than random, in 20 of 20 seeds.**

The cause is measurable in the queries themselves. Share of the 150 queries
spent on metals, which are 16.2% of the pool and can never be targets:

| random | greedy | pt | pt_explore |
|---|---|---|---|
| 15.4% | 12.7% | **6.1%** | 6.2% |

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
ionic radii is the starting geometry, followed by a cell relaxation
(`ISIF = 3`, `IBRION = 2`) and then a static calculation for the gap and its
directness. The starting constant from `2(r_B + r_X)` is a few percent off --
6.30 A for CsPbBr3 against 5.87 A measured -- which is why the cell is relaxed
rather than used as given. Measured on the first candidates, the relaxation
moved the lattice constant by -3.5% to +5.5%, in both directions.

`ENCUT = 520 eV` is the Materials Project standard value, used here so the
live calculations sit on the same energy scale as the frozen pool. It is not
the result of a convergence test on these compositions.

**Batching.** Four candidates per round, three rounds, 12 new labels. One
query is one calculation either way; batching only changes how often the
surrogate is refit, and it turns 12 round trips to the cluster into 3.

**`beta = 1` for the live rounds** (entry 7): it is the setting that found
more targets over 20 frozen seeds, chosen on that measurement rather than
left at the campaign's comparison value.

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

## AI policy

Claude (Anthropic) was used for: topic selection and the feasibility
measurements above, the first draft of the code in `src/` and `scripts/`, and
review of the figures. Every design decision in this file was checked against
a measured number before being adopted. The author can explain every line of
the submitted code; anything that could not be explained was rewritten.
