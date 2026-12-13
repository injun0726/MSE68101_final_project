# Finding direct-gap halides with a Bayesian loop

MSE68101 Advanced Materials Informatics, final project.

## The question in one paragraph

We have 3,678 ternary metal halides and we pretend we know nothing about any
of them. Asking about one candidate reveals two things: its band gap, and
whether that gap is direct. One question stands for one DFT calculation, so
questions are expensive and we are allowed only 150 of them. **A target is a
candidate whose gap is direct and lies between 1.77 and 3.10 eV.** 226 of the
3,678 are targets, which is 6.14% -- so asking at random, 150 questions would
turn up about 9 of them.

The project asks whether a model that learns as it goes can beat that.

## Run it

**No API key and no network are needed.** The pool and the descriptors are
committed, so reproducing the result starts at the campaign.

```bash
conda env create -f environment.yml      # creates the advmi environment
conda activate advmi

python -m pytest -q                # the label-hiding and alignment checks
python scripts/05_campaign.py      # 5 methods x 20 seeds, about 30 minutes
python scripts/10_metrics.py       # the numbers below
python scripts/11_mae_common.py    # prediction error on a common set
python scripts/12_validate.py      # the pool and the feature matrix agree
python scripts/13_live_replay.py   # the ten DFT labels, from the stored log
python scripts/14_cv.py            # how the model does in-distribution
python scripts/18_eval_compare.py  # model size, on a random ten
python scripts/19_reference_stability.py   # how far the reference moves on its own
python scripts/06_figures.py       # the four figures of the written record
python scripts/15_slide_figures.py # the talk's figures
python scripts/20_live_figures.py  # the two live figures
```

The script numbers are the order the scripts were written, not the order they
are run: the block above is the run order.

Two query logs are kept, not one: `results/frozen_query_log.jsonl` is rewritten
by every campaign run, and `results/live_query_log.jsonl` holds the nineteen DFT
labels and is never touched by it.

**Twenty VASP cell relaxations were run for this project**: ten search labels,
nine evaluation labels and one control on a composition the Materials Project
already holds. `scripts/09_live_collect.py` is the step that reads a finished
calculation and appends it to `data/live_labels.csv`; the control is reported
in `DECISIONS.md` entry 11 and is not a label, so the file holds nineteen rows.

### Rebuilding the pool (not needed, and it changes the answer)

```bash
echo "MP_API_KEY=your_key_here" > .env    # step 02 only

python scripts/02_pool.py          # pull ternary halides from Materials Project
python scripts/03_pool_final.py    # one row per composition
python scripts/04_features.py      # descriptors
```

`data/pool_raw_ternary_halides.csv` is a **snapshot** of one pull. Step 02
fetches whatever the Materials Project holds on the day it runs, so re-running
it gives a different pool and the numbers below no longer apply. The three
steps are kept so the provenance of `data/` is visible, not so they are run.

`data/` is committed, so **everything from step 03 onwards runs without an API
key and without the network.** Step 02 is only there to show where the pool
came from.

## The answer

Five strategies, 20 seeds each, the same pool and the same 150-question budget:

| strategy | targets found | vs random |
|---|---|---|
| **probability of target** | **21.7 +- 5.3** | **2.38x** |
| greedy (hard window test, no uncertainty) | 21.5 +- 5.8 | 2.36x |
| probability of target, widened | 19.7 +- 5.1 | 2.16x |
| probability of target, one spread for all | 18.5 +- 2.5 | 2.03x |
| random | 9.1 +- 2.3 | 1.00x |

Seed by seed, probability-of-target beat random **19 times, tied once, lost
never**, and greedy beat it **20 times out of 20**. To reach 5 targets they
needed 45 and 49 questions where random needed 84 -- averaged over the runs
that got there, since one random seed never reached five. `DECISIONS.md`
entry 10 reports the censored version as well.

**What the uncertainty is for.** Give every candidate the same uncertainty
instead of its own -- the last model row -- and the method loses 3.2 targets,
**15 seeds to 4, level once**. Within this probability-shaped acquisition, the
per-candidate uncertainty raises the count. It is not an exploration bonus
added to the score: widening it uniformly does not help either. What it sets
is the width of the predicted probability over the target window, candidate by
candidate.

With one spread for all, the two factors shift in weight: that arm asked the
largest share of its questions about direct gaps (44%, the most of any) and the
smallest about candidates inside the window (31%, against 41% for the full
method). That is consistent with the directness term carrying more of the
ranking, though the ranking was not decomposed to show it.

Greedy is a different acquisition, not the same one with a part removed: its
hard in-or-out test drops the graded distance as well as the uncertainty. It
reaches the same count as the full method, which says the benefit of using the
uncertainty depends on how the acquisition is built, not that it is worth
nothing. Why the two end level was not measured.

Reproduce with `python scripts/05_campaign.py && python scripts/10_metrics.py`.
Every question asked is recorded in `results/frozen_query_log.jsonl`. The
campaign seeds live in `config.yaml`; the cross-validation seed is fixed in
`scripts/14_cv.py`.

## The catch

A strategy that hunts targets stops learning about everything else. Measured
on the candidates that **no** strategy ever asked about, so all five are
scored on identical material:

| strategy | band gap error after 150 questions | questions spent on metals |
|---|---|---|
| random | 1.37 eV | 15.4% |
| greedy | 1.50 eV | 7.6% |
| one spread for all | 1.55 eV | 6.3% |
| probability of target | 1.58 eV | 6.1% |
| probability of target, widened | 1.59 eV | 6.2% |

Averaged over seeds every strategy's model gets better as it goes; none of
the five ends worse than it started, though probability-of-target does in 2
seeds of 20 and one-spread-for-all in 1. The target hunters improve the
least: probability-of-target ends **0.21 eV
worse than random in 20 seeds out of 20**, greedy 0.13 eV worse in 17 of 20.
Metals are 16.2% of the pool and a metal is never a target, so a strategy
that hunts targets stops sampling them and never learns what one looks like.
That is what sampling bias looks like; the metals are not shown to be the
cause of the extra error. `figures/a8b` shows the same thing as a
distribution.

So the loop buys targets and pays for them in general knowledge. Which is the
right trade depends on what the calculations are for.

## What each file does

| path | what it is |
|---|---|
| `config.yaml` | every number a run depends on |
| `src/oracle.py` | the only way a label can be revealed; logs every call |
| `src/surrogate.py` | random forest over the gap, and over directness |
| `src/campaign.py` | one campaign: random starts, then acquisition |
| `tests/` | the label-hiding and same-seed-same-run checks |
| `DECISIONS.md` | every design choice, the alternative, and the measurement |
| `scripts/01_probe.py` | a one-off Materials Project query, kept for provenance; it needs an API key and nothing in the pipeline reads it |

Figures are not committed. The three scripts above rebuild every one of them
into `figures/` from the data in this repository.

## The live oracle

Everything above uses labels the Materials Project already holds. The live
part produces labels that **do not exist anywhere**: cubic ABX3 halide
compositions MP has no entry for, calculated here with VASP.

**To reproduce what was done, read the stored log -- do not propose again:**

```bash
python scripts/13_live_replay.py     # the ten labels and every number from them
```

The ten candidates were chosen once, in a single batch, and calculated. Running
`08_live_propose.py` again would select *new* compositions and write new
POSCARs; it does not reproduce anything. The commands that produced the ten are
kept here for provenance:

```bash
python scripts/07_live_pool.py                       # once: the live pool
python scripts/08_live_propose.py --model 10 --random 0
```

The proposal script writes a `POSCAR` per candidate into
`live_jobs/round_NN/<formula>/` and records the gap it **predicts** for each one
before the calculation exists. It refuses a new round while an earlier one is
unanswered, and refuses one that would take the live budget past 10% of the
live pool.

The live pool is every charge-balanced cubic ABX3 halide **not found in the
Materials Project snapshot this project used** -- not a claim that no such
entry exists anywhere.

**Nine further labels, for evaluation only.** `scripts/17_eval_propose.py`
drew ten live candidates at random and froze every model's prediction over the
whole live pool before any of them existed; nine of the ten had no label and
were calculated. They carry `eval` in `data/live_labels.csv`, nothing is
trained on them and they select nothing, and `scripts/13_live_replay.py`
leaves them out, so no number above moves. `DECISIONS.md` entry 12 says what
they are for and how their settings differ.

Protocol for the ten: relax the cell from the supplied POSCAR, twice, the
second run from the first run's CONTCAR. **The gap is read from the final
electronic structure of that converged relaxation, not from a separate static
run.** The nine evaluation labels use the same settings with two changes --
spin polarisation, and one relaxation rather than two, the two runs of the ten
having agreed in energy and in gap. `DECISIONS.md` entry 12 states both. The starting lattice constant comes from ionic radii and
is off by -5.8% to +11.7%, which is why the cell is relaxed and not used as
given.

## What this does not show

**It does not find emitters.** A direct gap in the visible range is an
electronic-structure proxy for a candidate that could emit between bands --
nothing more. It says nothing about whether a material emits, how brightly,
whether it is stable, or whether it can be made. The live calculations
constrain none of those either.

**It does not say anything about the structures.** The live cells are held
cubic, so no distorted phase was computed: the project has not shown what the
stable phase of any of those nineteen compositions is.

**It cannot pick a colour.** One emission colour spans about 0.22 eV. The
surrogate's error is 1.57 eV, and polymorphs of the same composition differ
by 0.759 eV on average. Both are far larger than 0.22 eV, so a colour-resolved
target is out of reach with composition-only descriptors and 150 questions.
See `DECISIONS.md`, entries 2 and 4.
