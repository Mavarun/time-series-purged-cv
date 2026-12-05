"""Slice 16 protocol: does the Romano-Wolf stepdown keep FWER with near-zero rules that track real ones? (frozen 2026-12-05)

Slice 15 shipped RW counts into ``run_selection_diagnostics``. Its first weakness: at phi 0.1 the
only non-edge rules are the short mirrors, whose Sharpes are clearly negative, so FWER in the edge
cells was an easy test and only the null cells carried H1. The hard case for a stepdown is a null
rule that sits just below zero *and* moves with the real rules: once the real ones are rejected and
removed, it is compared with a max over a smaller set.

Decoys: for each true-edge rule j (the 20 long rules at phi 0.1), one extra trial equal to rule j's
net return minus a constant ``c_j = mu_j + 3 se_j``, where ``mu_j`` and ``se_j`` are its per-bar mean
and the s.e. of that mean on slice 15's 200,000-bar truth draw. A decoy has correlation 1 with its
real rule and a true mean of -3 truth s.e. (per-bar Sharpe about -0.007, roughly a quarter of one
sample s.e. at 1,260 bars): null, but only just. The family becomes 40 + 20 = 60 trials. A false
rejection is any rejected mirror or decoy.

Grid: phi 0.1 only (the edge cells; decoys need real rules), n in {1260, 2520} x returns {normal,
garch}; slice 15's B 500, mean block 10, alpha 0.05, 2 bps; 300 fresh seeds 12300-12599 (slice 15
used 12000-12299). The same seeds are also run without decoys, so the power cost is paired.

Pre-stated calls:

1. **H1 (FWER with decoys):** RW's false-rejection rate is <= 0.063 in all 4 cells.
2. **H2 (power cost, reported):** RW's mean true discoveries with decoys are >= 0.8x those without
   decoys on the same seeds, in all 4 cells.
3. **Decision:** RW stays ON in ``run_selection_diagnostics`` iff H1 passes. If H1 fails it goes back
   to opt-in (OFF) and the README says why. H2 is reported either way.

Expectation written before the run, from 20 dev seeds (13900-13919): see :data:`EXPECTATION`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from purged_cv.bootstrap import romano_wolf_stepdown
from purged_cv.romano_wolf_calibration import (
    ALPHA, FWER_CAP, MEAN_BLOCK, N_BOOT, NS, RETURNS, TRUTH_N, TRUTH_SEED, _net, true_edges,
)

PHI = 0.1
SEEDS = tuple(range(12300, 12600))
DEV_SEEDS = tuple(range(13900, 13920))
MARGIN_SE = 3.0
POWER_RATIO = 0.8
EXPECTATION = (
    "From 20 dev seeds 13900-13919: H1 passes, but not by much at 2520 bars on normal returns, where 1 of 20 dev "
    "seeds rejected a decoy (FWER 0.05 there, 0 in the other three cells). A decoy is a shifted copy of a rule that "
    "is itself rejected first, so the longer the sample, the more decoys sit near the margin once their real "
    "rules leave the family. H2 passes: dev power ratios 0.92-1.00, because the 20 decoys copy trials already in "
    "the family and the bootstrap max barely widens."
)


@lru_cache(maxsize=None)
def decoy_shifts(returns: str) -> tuple[tuple[int, float], ...]:
    """(rule index, per-bar shift c_j) for every true-edge rule at phi 0.1, from the truth draw."""
    _, _, net = _net(returns, PHI, TRUTH_N, TRUTH_SEED)
    truth = np.array(true_edges(returns, PHI))
    mu = net.mean(axis=0)
    se = net.std(axis=0, ddof=1) / np.sqrt(net.shape[0])
    return tuple((int(j), float(mu[j] + MARGIN_SE * se[j])) for j in np.flatnonzero(truth))


def with_decoys(M: np.ndarray, returns: str) -> tuple[np.ndarray, np.ndarray]:
    """Append one decoy column per true-edge rule; return (trials, truth mask over all columns)."""
    shifts = decoy_shifts(returns)
    D = np.column_stack([M[:, j] - c for j, c in shifts])
    truth = np.concatenate([np.array(true_edges(returns, PHI)), np.zeros(len(shifts), dtype=bool)])
    return np.hstack([M, D]), truth


def one_seed(n: int, returns: str, seed: int) -> dict:
    _, _, M = _net(returns, PHI, n, seed)
    base_truth = np.array(true_edges(returns, PHI))
    rw0 = romano_wolf_stepdown(M, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA)
    X, truth = with_decoys(M, returns)
    rw1 = romano_wolf_stepdown(X, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA)
    rej0, rej1 = rw0["rejected"], rw1["rejected"]
    k = M.shape[1]
    return {"seed": seed,
            "base_true": int((rej0 & base_truth).sum()), "base_false": int((rej0 & ~base_truth).sum()),
            "dec_true": int((rej1 & truth).sum()), "dec_false": int((rej1 & ~truth).sum()),
            "dec_false_decoys": int(rej1[k:].sum()), "dec_false_mirrors": int((rej1[:k] & ~base_truth).sum()),
            "min_decoy_p": float(rw1["p_adj"][k:].min())}


def run_job(job):
    n, returns, seed = job
    return (n, returns), one_seed(n, returns, seed)


def summarize(rows: list[dict]) -> dict:
    k = len(rows)
    fwer = float(np.mean([r["dec_false"] > 0 for r in rows]))
    base_true = float(np.mean([r["base_true"] for r in rows]))
    dec_true = float(np.mean([r["dec_true"] for r in rows]))
    return {"n_seeds": k, "fwer": fwer, "fwer_se": float(np.sqrt(fwer * (1 - fwer) / k)),
            "decoy_false_rate": float(np.mean([r["dec_false_decoys"] > 0 for r in rows])),
            "mirror_false_rate": float(np.mean([r["dec_false_mirrors"] > 0 for r in rows])),
            "base_fwer": float(np.mean([r["base_false"] > 0 for r in rows])),
            "base_mean_true": base_true, "dec_mean_true": dec_true,
            "power_ratio": dec_true / base_true if base_true > 0 else float("nan"),
            "median_min_decoy_p": float(np.median([r["min_decoy_p"] for r in rows]))}


def call(cells: dict) -> dict:
    """``cells`` maps (n, returns) -> summarize() output."""
    h1 = bool(len(cells) == 4 and all(v["fwer"] <= FWER_CAP for v in cells.values()))
    h2 = bool(len(cells) == 4 and all(v["power_ratio"] >= POWER_RATIO for v in cells.values()))
    return {"H1": h1, "H2": h2, "rw_in_diagnostics": "ON" if h1 else "OFF"}


__all__ = ["SEEDS", "DEV_SEEDS", "NS", "RETURNS", "decoy_shifts", "with_decoys", "one_seed", "run_job", "summarize",
           "call"]
