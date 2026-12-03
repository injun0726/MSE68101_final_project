# Project: can a Bayesian loop find direct-gap halides in a fixed energy window with fewer DFT calculations than random search?

A target is a direct band gap between 1.77 and 3.10 eV.  That is an
electronic-structure filter, not a claim about emission: never write
"emitter" where the thing measured is a gap.

Read this file before doing anything. The rules below are not suggestions.

## The three numbers that must never drift

- **Budget: 150 queries per campaign**, the 10 random starts included.
- **Random baseline**: every model-driven method is compared against random
  choice on *the same pool, the same budget and the same seeds*. A result
  without that comparison is not a result.
- **No peeking**: the loop may only learn a label by calling `Oracle.query`.
  `tests/test_no_peeking.py` enforces this. Never weaken those tests.

## Environment

- Python lives in the conda environment `advmi` only. Never install outside it.
- Never add a dependency without saying so; `environment.yml` must stay true.

## Data

- Raw pulls from the Materials Project go to `data/`, built by `scripts/02`
  and `scripts/03`. They are snapshots: do not re-pull silently.
- The pool is **deduplicated by composition**, keeping the entry with the
  lowest energy above hull. Duplicated compositions across a pool are the
  leakage path this project is most exposed to.
- The feature matrix must contain **no label column** (`gap`, `direct`,
  `ehull`). `scripts/05` asserts this before any campaign starts.
- **Never generate synthetic data as a fallback.** If an API call fails, stop
  and say so.

## Reproducibility

- Every seed lives in `config.yaml`. No seed is ever written in a script.
- Scalers and models are fit on the **queried subset only**, never on the
  whole pool.
- Every oracle call is appended to `results/query_log.jsonl`. The headline
  number must be reproducible by replaying that log.
- After any change: rerun `python -m pytest -q` before committing.

## Working style

- Plan first, then one step per request. Print row counts and one sanity
  check at every step.
- `git commit` after every verified step.
- Ask before deleting files.
- If a result looks better than expected, assume leakage and look for it
  before believing it.

## What counts as done

A step is done when a number has been printed and checked against something
known: a row count, a rate, a baseline. "It ran" is not done.
