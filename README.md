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

```bash
conda env create -f environment.yml      # creates the advmi environment
conda activate advmi

# Materials Project API key, needed only for step 02
echo "MP_API_KEY=your_key_here" > .env

python scripts/02_pool.py          # pull ternary halides from Materials Project
python scripts/03_pool_final.py    # one row per composition
python scripts/04_features.py      # descriptors
python -m pytest -q                # the label-hiding and reproducibility checks
python scripts/05_campaign.py      # 4 methods x 20 seeds, about 25 minutes
python scripts/10_metrics.py       # the numbers the talk quotes
python scripts/11_mae_common.py    # prediction error on a common set, a few minutes
python scripts/06_figures.py       # figures/
```

`data/` is committed, so **everything from step 03 onwards runs without an API
key and without the network.** Step 02 is only there to show where the pool
came from.

## The answer

Four strategies, 20 seeds each, the same pool and the same 150-question budget:

| strategy | targets found | vs random |
|---|---|---|
| **probability of target** | **21.7 +- 5.3** | **2.38x** |
| probability of target, widened | 19.7 +- 5.1 | 2.16x |
| greedy (ignores uncertainty) | 11.3 +- 3.5 | 1.24x |
| random | 9.1 +- 2.3 | 1.00x |

Seed by seed, the best strategy beat random **19 times, tied once, lost
never**, by 12.6 targets on average. To reach 5 targets it needed 45
questions where random needed 84.

Reproduce with `python scripts/05_campaign.py && python scripts/10_metrics.py`.
Every question asked is recorded in `results/query_log.jsonl`.

## The catch

A strategy that hunts targets stops learning about everything else. Measured
on the candidates that **no** strategy ever asked about, so all four are
scored on identical material:

| strategy | band gap error after 150 questions |
|---|---|
| random | 1.36 eV |
| greedy | 1.45 eV |
| probability of target | 1.57 eV |

Every strategy's model gets better as it goes -- none of them gets worse. But
the target hunter improves the least, and ends up **0.21 eV worse than random
in 20 seeds out of 20.** The reason is visible in `figures/a8b`: random spends
15.4% of its questions on metals (gap = 0), the target hunter only 6.1%, and
metals are 16.2% of the pool. It never learns what a metal looks like, because
a metal is never a target.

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

## The live oracle

Everything above uses labels the Materials Project already holds. The live
part produces labels that **do not exist anywhere**: cubic ABX3 halide
compositions MP has no entry for, calculated here with VASP.

```bash
python scripts/07_live_pool.py                       # once: 160 candidates absent from MP
python scripts/08_live_propose.py --model 4 --random 0
```

The proposal script writes a `POSCAR` per candidate into
`live_jobs/round_NN/<formula>/`, and records the gap it **predicts** for each
one before the calculation exists. Run the calculations, run
`scripts/09_live_collect.py`, then propose the next round. It refuses a new
round while an earlier one is unanswered.

Protocol, identical for every candidate: relax the cell from the supplied
POSCAR, then a static calculation for the gap. The starting lattice constant
comes from ionic radii and is a few percent off, which is why it is relaxed
and not used as given.

## What this does not show

**It does not find emitters.** A direct gap in the visible range is a
necessary condition for visible emission and nothing more -- it says nothing
about whether a material actually emits, how brightly, or whether it survives
being made. The target here is an electronic-structure filter, not a device.

**It cannot pick a colour.** One emission colour spans about 0.22 eV. The
surrogate's error is 1.57 eV, and polymorphs of the same composition differ
by 0.759 eV on average. Both are far larger than 0.22 eV, so a colour-resolved
target is out of reach with composition-only descriptors and 150 questions.
See `DECISIONS.md`, entries 2 and 4.
