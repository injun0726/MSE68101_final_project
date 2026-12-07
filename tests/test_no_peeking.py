"""The loop must not see a label it has not paid a query for.

Run with:  python -m pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.campaign import run_campaign  # noqa: E402
from src.oracle import frozen_oracle  # noqa: E402

CFG = yaml.safe_load(open("config.yaml", encoding="utf-8"))
LABEL_COLUMNS = {"gap", "direct", "ehull"}


@pytest.fixture(scope="module")
def data():
    pool = pd.read_csv(CFG["pool"]["campaign_file"])
    features = pd.read_csv(CFG["pool"]["features_file"], index_col=0)
    return pool, features


def test_features_contain_no_labels(data):
    _, features = data
    assert not (LABEL_COLUMNS & set(features.columns))


def test_pool_and_features_aligned(data):
    """Row i of the features must describe the candidate in row i of the pool.

    Equal row counts do not show that.  The feature matrix carries the
    material id as its index, so the two files are compared id by id and in
    order: a reordered or regenerated features file fails here instead of
    silently pairing a candidate with another candidate's descriptors.
    """
    pool, features = data
    assert len(pool) == len(features)
    assert list(features.index) == list(pool["mid"]), "features are not aligned to the pool"


def test_pool_has_no_duplicate_compositions(data):
    pool, _ = data
    assert pool.formula.duplicated().sum() == 0


def test_every_label_used_was_queried(data):
    """Each candidate the curve reports must appear in the oracle's log."""
    pool, features = data
    X = features.to_numpy(dtype=float)
    window = (CFG["target"]["gap_lo"], CFG["target"]["gap_hi"])

    oracle = frozen_oracle(pool)
    curve = run_campaign(pool, X, oracle, window, "pt", seed=0,
                         budget=25, n_start=10, refit_every=5)

    assert set(curve.mid) <= oracle.revealed
    assert oracle.n_unique == len(curve)          # one query, one candidate
    assert len(oracle.log) == len(curve)          # every call is logged


def test_budget_is_never_exceeded(data):
    pool, features = data
    X = features.to_numpy(dtype=float)
    window = (CFG["target"]["gap_lo"], CFG["target"]["gap_hi"])
    oracle = frozen_oracle(pool)
    curve = run_campaign(pool, X, oracle, window, "random", seed=1,
                         budget=20, n_start=10)
    assert len(curve) == 20
    assert oracle.n_unique <= 20


def test_same_seed_same_run(data):
    """Reruns must be identical, which is what B2 checks."""
    pool, features = data
    X = features.to_numpy(dtype=float)
    window = (CFG["target"]["gap_lo"], CFG["target"]["gap_hi"])
    runs = [
        run_campaign(pool, X, frozen_oracle(pool), window, "pt", seed=3,
                     budget=20, n_start=10, refit_every=5).mid.tolist()
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
