# Finding visible-light emitters among ternary metal halides with a Bayesian loop

MSE68101 Advanced Materials Informatics, final project.

**Question.** A pool of 2,515 ternary metal halides is given, with every label
hidden. One query reveals the band gap of one candidate and whether that gap
is direct, and stands for one DFT calculation. Within a budget of 150
queries, does a Bayesian loop find more candidates that can emit visible
light than random search does?

A target is a candidate with a **direct** band gap between **1.77 and
3.10 eV** (400-700 nm). 229 of the 2,515 candidates qualify, 9.11%.

## Run it

```bash
conda env create -f environment.yml      # creates the advmi environment
conda activate advmi

# Materials Project API key, needed only for steps 02 and 03
echo "MP_API_KEY=your_key_here" > .env

python scripts/02_pool.py          # pull ternary halides from Materials Project
python scripts/03_pool_final.py    # deduplicate by composition, report polymorph spread
python scripts/04_features.py      # build the pool and its descriptors
python -m pytest -q                # the no-peeking and reproducibility checks
python scripts/05_campaign.py      # 4 methods x 20 seeds, about 25 minutes
python scripts/06_figures.py       # figures/ for the talk
```

`data/pool_raw_ternary_halides.csv` and `data/pool_final.csv` are committed,
so steps 04 onwards run without an API key and without the network.

## What each piece does

| path | what it is |
|---|---|
| `config.yaml` | every number a run depends on: budget, seeds, window, methods |
| `src/features.py` | composition descriptors: 45 weighted element statistics plus element fractions |
| `src/oracle.py` | the only way a label can be revealed; caches and logs every call |
| `src/surrogate.py` | random forest posterior over the gap, and over directness |
| `src/campaign.py` | one campaign: random starts, then acquisition, until the budget runs out |
| `tests/` | the label-hiding and same-seed-same-run checks |
| `DECISIONS.md` | every design choice, the alternative, and the measurement behind it |

## The live oracle

The frozen campaign reveals labels the Materials Project already holds. The
live campaign produces labels that do not exist anywhere: cubic ABX3 halide
compositions that MP has no entry for, calculated here with VASP.

```bash
python scripts/07_live_pool.py       # once: ABX3 candidates absent from MP
python scripts/08_live_propose.py --batch 5
```

The proposal script writes a `POSCAR` per candidate into
`live_jobs/round_NN/<formula>/` and adds a blank row per candidate to
`data/live_labels.csv`. Run those calculations, fill in the `gap` and
`direct` columns by hand, and run the script again for the next batch. It
refuses to propose a new batch while an earlier one is unanswered.

The first two rounds are random starts; from the third the same surrogate
the frozen campaign uses chooses the batch, and prints the gap it predicts
for each candidate so the prediction is on record before the calculation.

Calculation protocol for every live candidate, identical across candidates
and recorded in `DECISIONS.md`: a cell relaxation from the supplied POSCAR,
then a static calculation for the band gap. The supplied lattice constant
comes from ionic radii and runs a few percent large, so it is a starting
point for the relaxation and not a final geometry.

## Headline number

Over 20 seeds at a budget of 150 queries, the probability-of-target
acquisition finds **22.4 +- 2.4** targets against **14.0 +- 3.9** for random
search on the same pool with the same seeds.

Reproduce it with `python scripts/05_campaign.py`; the per-query record is
written to `results/curves.csv` and every oracle call to
`results/query_log.jsonl`.

## What this does not show

The loop finds candidates that emit somewhere in the visible range. It cannot
say which colour. The surrogate predicts the band gap to 0.92 eV, and
polymorphs of one composition differ by 0.648 eV on average, while a single
emission colour spans about 0.22 eV. Both numbers are larger than the thing
that would have to be resolved. See `DECISIONS.md`, entries 2 and 4.
