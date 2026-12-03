# Decisions

Each entry: what was chosen, what the alternative was, why. Every claim with
a number next to it was measured, not assumed.

---

## 1. Application: visible-light emitters among ternary metal halides

**Chosen.** Find halide semiconductors with a direct band gap in the visible
range using as few DFT calculations as possible.

**Alternatives rejected**
- *Superhard materials (shear modulus, Pugh ratio).* The label needs an
  elastic tensor, which is a workflow not already in hand.
- *Oxide redox cycling (oxygen vacancy formation energy).* Needs a relaxed
  40-atom supercell per query; too heavy for the compute available.
- *Specific LED colours (red / green / blue windows).* Rejected on measured
  grounds, see entry 4.

**Why this one.** The label is a band gap and the directness of that gap,
both of which come out of one static DFT calculation at a known geometry.

---

## 2. Pool: Materials Project ternary halides, deduplicated, hull-filtered

**Chosen.** Ternary compounds containing F, Cl, Br or I with a computed band
gap between 0.1 and 5.0 eV. Deduplicated by composition keeping the lowest
energy above hull. Filtered to `e_above_hull <= 0.05 eV/atom`.

Pool size: **2,515 compositions**. Above 1,500, so the budget is 150 queries
rather than 10% of the pool.

**Alternatives rejected**
- *Restrict to the perovskite stoichiometry ABX3.* 630 entries, around 400
  after deduplication, which forces a budget of 40 queries. Too short a curve
  to separate methods. It also assumes the answer is a perovskite.
- *Keep every polymorph as its own candidate.* The descriptors are
  composition-only, so polymorphs would be identical inputs with different
  labels. Measured: 800 compositions have more than one polymorph and their
  band gaps differ by **0.648 eV on average** (median 0.416, max 4.502).

**Why hull-filtered.** Stability is used as a pool filter rather than a
hidden label, so the campaign searches among candidates that are plausibly
synthesisable. This keeps the number of hidden labels at two.

---

## 3. Labels hidden: band gap and directness of the gap

**Chosen.** One query reveals both, because one static calculation produces
both. Stability is not hidden (entry 2).

---

## 4. Target: a direct gap anywhere in the visible range, not a colour

**Chosen.** A target is a candidate with a **direct** gap and
**1.77 eV <= Eg <= 3.10 eV** (400-700 nm). 229 of 2,515 candidates, 9.11%.

**Alternative rejected: a specific LED colour window.** Blue emission needs
roughly 2.53-2.75 eV, a window 0.22 eV wide. Measured on 150 training points:

| window half-width | target rate | enrichment over random |
|---|---|---|
| +-0.11 eV (one colour) | 1.44% | **0.00x** |
| +-0.30 eV | 3.72% | 1.61x |
| +-0.50 eV | 6.22% | 2.25x |
| +-0.75 eV | 9.85% | 3.05x |

The surrogate predicts the band gap with a mean absolute error of
**0.92 eV**, four times the width of a colour band. Adding 84 element-
fraction features changed that to 0.917 eV, so the limit is the information
in a composition plus the 150-query budget, not the choice of descriptor.

A colour-resolved target is therefore not reachable here. That limitation is
reported in the talk rather than hidden, and it is supported from two
independent directions: the surrogate error above (0.92 eV) and the
polymorph spread in entry 2 (0.648 eV). Both exceed 0.22 eV.

---

## 5. Loop: Bayesian optimisation, not active learning

**Chosen.** BO. Measured over 5 seeds at budget 150:

| loop | targets found | band-gap MAE on the unqueried pool |
|---|---|---|
| BO (probability of target) | **22.4 +- 2.4** | 1.052 |
| random | 14.0 +- 3.9 | 0.946 |
| AL (uncertainty sampling) | 11.8 +- 2.8 | 0.981 |

**Alternative rejected: active learning.** Uncertainty sampling found fewer
targets than random *and* did not beat random on prediction error. It spends
its budget on chemically unusual candidates that do not help elsewhere.

Note the BO row: its prediction error is **worse** than random's. The loop
concentrates on one region of composition space and its model of the rest of
the pool degrades. That is the loop failure reported in the talk.

---

## 6. Surrogate: random forests, not a Gaussian process

**Chosen.** Random forest regression for the gap, with the spread across
trees as the uncertainty; random forest classification for directness, with
the vote fraction as the probability.

**Alternative rejected: Gaussian process with a Matern kernel.** Measured:
the posterior standard deviation stayed at **1.10-1.14 eV** for 50, 150 and
400 training points, against a pool standard deviation of 1.343 eV. In 45 to
129 standardised dimensions with at most 150 points, every pair of candidates
is far apart under the kernel, so the posterior never leaves the prior and
the acquisition degenerates to random choice. Measured R^2 on held-out
candidates: GP 0.19 at n=150, random forest 0.28.

---

## 7. Acquisition: probability that the candidate is a target

**Chosen.** `P(lo <= Eg <= hi) * P(direct)`, with the first factor read off
the normal approximation to the tree spread.

Three comparisons are run alongside it so that the exploration dial is
visible rather than asserted:
- `random` - the baseline.
- `greedy` - mean prediction only, uncertainty ignored.
- `pt_explore` - the same probability with posteriors widened by `beta = 2`,
  which prefers candidates the surrogate is unsure about.

---

## 8. Starting points: 10 random picks, counted against the budget

**Chosen.** 10, drawn uniformly from the pool with the campaign seed. At the
9.11% target rate, 10 starts contain about one target on average, so the
surrogate usually begins with at least one positive example without being
handed a favourable start.

**Alternative rejected: a diverse or stratified start.** It would need a
notion of coverage over the pool, which uses information about candidates
whose labels are still hidden.

---

## 9. Refit every 5 queries

**Chosen.** Refitting after every query costs five times the compute and did
not change the curves within their seed-to-seed spread.

---

## 10. Metric

**Chosen.** Targets found as a function of query count, mean and standard
deviation over 20 seeds, against the random baseline on the same pool, the
same budget and the same seeds. The acceleration factor is the ratio of
queries each method needs to reach the same count.

---

## AI policy

Claude (Anthropic) was used for: topic selection and the feasibility
measurements above, the first draft of the code in `src/` and `scripts/`, and
review of the figures. Every design decision in this file was checked against
a measured number before being adopted. The author can explain every line of
the submitted code; anything that could not be explained was rewritten.

---

## 11. Live oracle: cubic ABX3 compositions absent from the Materials Project

**Chosen.** The bonus asks for new labels, not recomputed ones, so the live
pool is built from charge-balanced A(+1)B(+2)X(-1)3 combinations whose
Goldschmidt tolerance factor lies between 0.80 and 1.10, with every
composition that MP already has removed. 321 combinations pass the tolerance
filter before the MP check.

**Alternative rejected: recompute candidates already in the frozen pool.**
MP holds the same quantity for those, so the labels would not be new.

**Protocol**, identical for every live candidate: the ideal cubic cell from
ionic radii is the starting geometry, followed by a cell relaxation and then
a static calculation for the band gap and its directness. The starting
lattice constant from `2(r_B + r_X)` runs a few percent large -- 6.30 A for
CsPbBr3 against 5.87 A measured -- which is why the cell is relaxed rather
than used as given.

**Batching.** Candidates are proposed five at a time rather than one at a
time. One query is one calculation either way; batching only changes how
many times the surrogate is refit, and it turns 30 round trips to the
cluster into 6.
