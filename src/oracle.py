"""The oracle: the only way the campaign is allowed to see a label.

Two modes share one interface, so the campaign code never changes:

  frozen  - the label already exists in the pool table (Materials Project).
            The lookup is free; what we report is the number of queries.
  live    - the label does not exist yet and is produced by our own DFT
            single-point calculation.  Each miss costs a real calculation.

Every call is written to a query log.  The log is what makes the headline
number reproducible: replaying it reproduces the campaign without rerunning
any calculation.
"""

import json
import time
from pathlib import Path


class Oracle:
    """Reveal one hidden label at a time, cache it, and log the call."""

    def __init__(self, label_fn, source="frozen", log_path=None):
        """
        label_fn : callable, material id -> dict of labels
        source   : "frozen" or "live", recorded in the log for every miss
        log_path : optional file the log is appended to as JSON lines
        """
        self._label_fn = label_fn
        self.source = source
        self.log_path = Path(log_path) if log_path else None
        self._cache = {}
        self.log = []

    def query(self, mid):
        """Reveal the labels of one candidate."""
        cached = mid in self._cache
        if not cached:
            started = time.time()
            self._cache[mid] = self._label_fn(mid)
            elapsed = time.time() - started
        else:
            elapsed = 0.0

        entry = {
            "mid": str(mid),
            "cached": cached,
            "source": self.source,
            "seconds": round(elapsed, 6),
            "result": self._cache[mid],
        }
        self.log.append(entry)
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, default=str) + "\n")
        return self._cache[mid]

    @property
    def n_unique(self):
        """Candidates whose label has actually been produced.

        This is the number that counts against the budget: asking twice for
        the same candidate costs one calculation, not two.
        """
        return len(self._cache)

    @property
    def revealed(self):
        """Ids whose labels this oracle has handed out."""
        return set(self._cache)


def frozen_oracle(pool, label_columns=("gap", "direct"), **kwargs):
    """Oracle backed by labels already present in the pool table.

    The labels are held privately here; the campaign is handed a feature
    matrix with no label columns in it (see tests/test_no_peeking.py).
    """
    hidden = pool.set_index("mid")[list(label_columns)].to_dict(orient="index")

    def lookup(mid):
        return dict(hidden[mid])

    return Oracle(lookup, source="frozen", **kwargs)
