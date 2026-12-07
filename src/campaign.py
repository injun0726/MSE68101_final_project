"""One retrospective campaign.

A query is one candidate.  Revealing its labels stands for one synthesis and
one measurement, so the number reported is always the query count, never the
wall-clock time of the table lookup.

The campaign starts with a fixed number of random picks, then lets the
acquisition choose, one candidate at a time, until the budget is spent.
"""

import numpy as np
import pandas as pd

from .surrogate import TwoLabelSurrogate, p_in_window

METHODS = ("random", "greedy", "pt_flat", "pt", "pt_explore")


def is_target(gap, direct, lo, hi):
    """A target is a direct gap inside the emission window."""
    return bool(direct) and (lo <= float(gap) <= hi)


def _score(method, X_unseen, surrogate, lo, hi, beta):
    """Acquisition score for every unseen candidate."""
    mu, sd = surrogate.posterior(X_unseen)
    p_dir = surrogate.p_direct(X_unseen)

    if method == "greedy":
        # "pt" with the uncertainty taken out, and nothing else changed:
        # letting sd -> 0 in p_in_window turns the window probability into
        # the indicator that the mean prediction lands inside the window.
        #
        # The earlier form, -|mu - centre| * p_dir, was wrong.  The first
        # factor is negative, so multiplying by p_dir RAISED the score of a
        # candidate the model thought was indirect: at a distance of 0.5 eV,
        # p_dir = 0.1 scored -0.05 and beat p_dir = 0.9 at -0.45.  Over 20
        # seeds that arm picked direct gaps 25.9% of the time, below the
        # 27.0% of random choice and below the pool's own 26.4%.
        #
        # When no candidate is predicted inside the window every score is 0,
        # and the tie-break below falls back to a seeded random pick, which
        # is the honest behaviour for an acquisition with no uncertainty to
        # fall back on.
        return ((mu >= lo) & (mu <= hi)).astype(float) * p_dir
    if method == "pt_flat":
        # The clean ablation of the uncertainty.
        #
        # "greedy" removes the uncertainty by letting sd -> 0, but that limit
        # also collapses the graded distance: a candidate predicted at the
        # centre of the window and one predicted just inside its edge score
        # the same.  Two things change at once, so a tie between greedy and
        # pt does not say which of them mattered.
        #
        # Here every candidate is given the SAME spread -- the median of the
        # predicted ones at this step -- so the graded distance survives and
        # only the candidate-to-candidate variation in uncertainty is gone.
        # pt against this arm isolates what that variation is worth.
        flat = np.full_like(sd, float(np.median(sd)))
        return p_in_window(mu, flat, lo, hi, beta=1.0) * p_dir
    if method == "pt":
        # Probability that this candidate is a target.
        return p_in_window(mu, sd, lo, hi, beta=1.0) * p_dir
    if method == "pt_explore":
        # Same, with widened posteriors: prefers uncertain candidates.
        return p_in_window(mu, sd, lo, hi, beta=beta) * p_dir
    raise ValueError(f"unknown method: {method}")


def run_campaign(pool, X, oracle, window, method, seed,
                 budget=150, n_start=10, beta=2.0, refit_every=5,
                 diagnostic_gaps=None):
    """Run one campaign and return one row per query.

    pool    : DataFrame with a 'mid' column.  Label columns are never read here.
    X       : feature matrix aligned row-for-row with pool, labels excluded.
    oracle  : the only object allowed to reveal a label.
    window  : (lo, hi) band gap window in eV.
    method  : one of METHODS.
    seed    : controls the random starts and every tie-break.

    diagnostic_gaps : optional array of the true band gaps of the whole pool.
        Used ONLY to record how wrong the surrogate is about the candidates
        it has not queried, for the failure figure in the talk.  It is read
        after the pick has already been made and never enters a choice.
        Pass None to run the campaign with no access to it at all.
    """
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")

    lo, hi = window
    rng = np.random.default_rng(seed)
    n_pool = len(pool)
    mids = pool["mid"].to_numpy()

    seen, gaps, directs = [], [], []
    n_found, first_hit = 0, None
    surrogate = None
    rows = []

    for step in range(1, budget + 1):
        unseen = np.setdiff1d(np.arange(n_pool), np.asarray(seen, dtype=int))
        if unseen.size == 0:
            break

        if step <= n_start or method == "random" or surrogate is None:
            pick = int(rng.choice(unseen))
        else:
            score = _score(method, X[unseen], surrogate, lo, hi, beta)
            best = np.flatnonzero(score == score.max())
            pick = int(unseen[rng.choice(best)])

        labels = oracle.query(mids[pick])
        gap, direct = float(labels["gap"]), bool(labels["direct"])

        seen.append(pick)
        gaps.append(gap)
        directs.append(direct)

        hit = is_target(gap, direct, lo, hi)
        if hit:
            n_found += 1
            if first_hit is None:
                first_hit = step

        # Diagnostic only: how wrong is the surrogate about everything it has
        # not queried?  Recorded after the pick, never used to make one.
        diag_mae = np.nan
        if (diagnostic_gaps is not None and surrogate is not None
                and step % 10 == 0):
            rest = np.setdiff1d(np.arange(n_pool), np.asarray(seen, dtype=int))
            if rest.size:
                mu_rest, _ = surrogate.posterior(X[rest])
                diag_mae = float(np.abs(mu_rest - diagnostic_gaps[rest]).mean())

        rows.append({
            "method": method, "seed": seed, "step": step,
            "mid": mids[pick], "gap": gap, "direct": direct,
            "is_target": hit, "n_found": n_found, "first_hit": first_hit,
            "diag_mae": diag_mae,
        })

        # Refit on the queried subset only.  Refitting on every single step
        # costs five times the compute for no measurable change in the curve.
        #
        # The random baseline fits a surrogate too when diagnostics are on.
        # That model is never consulted for a pick -- the branch above sends
        # "random" straight to rng.choice -- it exists only so that the two
        # MAE curves in the failure figure are measured the same way.
        needs_refit = step == n_start or (step > n_start and step % refit_every == 0)
        if needs_refit and (method != "random" or diagnostic_gaps is not None):
            surrogate = TwoLabelSurrogate(random_state=seed).fit(
                X[seen], gaps, directs
            )

    return pd.DataFrame(rows)
