"""Two surrogates, because one query reveals two labels.

  gap     -> random forest regression.  The uncertainty is the spread of the
             predictions of the individual trees, which is what we use as the
             posterior standard deviation.
  direct  -> random forest classifier.  The uncertainty is the vote fraction
             over trees, read as a probability.

A Gaussian process was tried first and discarded: with 45-90 standardised
features and at most 150 queried points every pair of candidates is far apart
in feature space, so the posterior never leaves the prior (its standard
deviation stayed at the pool standard deviation of the band gap, 1.3 eV) and
the acquisition degenerated to random choice.  See DECISIONS.md.

Both models are refit from scratch on the queried subset only.  Nothing is
fit on the whole pool, because that would use candidates whose labels are
still hidden.
"""

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

N_TREES = 200


class TwoLabelSurrogate:
    """Posterior over the band gap and over the directness of the gap."""

    def __init__(self, random_state=0, n_trees=N_TREES):
        self.random_state = random_state
        self.n_trees = n_trees
        self.reg = None
        self.clf = None
        self._constant_p_direct = None

    def fit(self, X_seen, gap_seen, direct_seen):
        """Refit both models on the queried data only."""
        self.reg = RandomForestRegressor(
            n_estimators=self.n_trees,
            random_state=self.random_state,
            n_jobs=-1,
        ).fit(X_seen, np.asarray(gap_seen, dtype=float))

        y = np.asarray(direct_seen).astype(int)
        if len(np.unique(y)) < 2:
            # Only one outcome seen so far.  Use its smoothed rate instead of
            # claiming certainty about a class we have never observed.
            self.clf = None
            self._constant_p_direct = (y.sum() + 1.0) / (len(y) + 2.0)
        else:
            self.clf = RandomForestClassifier(
                n_estimators=self.n_trees,
                random_state=self.random_state,
                n_jobs=-1,
            ).fit(X_seen, y)
            self._constant_p_direct = None
        return self

    def posterior(self, X):
        """Mean band gap and the spread of the trees around it."""
        per_tree = np.stack([t.predict(X) for t in self.reg.estimators_])
        return per_tree.mean(axis=0), per_tree.std(axis=0) + 1e-9

    def p_direct(self, X):
        """Probability that the gap is direct."""
        if self.clf is None:
            return np.full(len(X), self._constant_p_direct, dtype=float)
        return self.clf.predict_proba(X)[:, 1]


def p_in_window(mu, sd, lo, hi, beta=1.0):
    """Probability that a normal posterior falls inside [lo, hi].

    beta scales the predicted uncertainty before the probability is taken.
    beta = 1 returns the probability itself and is the definition of the
    acquisition, not a tuned value; beta > 1 deliberately widens a posterior
    the model already reported, which flattens the probability across
    candidates and so indirectly favours the ones it is unsure about.  sd
    here is the disagreement between trees, not a calibrated posterior, so
    the whole quantity is an approximation.  beta = 2 is run as a control
    (see DECISIONS entry 7).
    """
    s = beta * sd
    return norm.cdf((hi - mu) / s) - norm.cdf((lo - mu) / s)
