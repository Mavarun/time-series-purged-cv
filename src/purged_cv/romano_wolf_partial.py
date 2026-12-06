"""Slice 17 protocol: does Romano-Wolf keep FWER with near-null rules only *partly* correlated with real ones? (frozen 2026-12-06)

Slice 16 tested the extreme near-null rule: an exact shifted copy of a real rule (correlation 1), and RW
kept FWER (0.003-0.013). Its first weakness: partly correlated near-null rules, e.g. a real rule mixed
with independent noise, sit between that case and the clearly negative mirrors and were not tested. A
partly correlated decoy is the harder case in one way: its own noise is not shared with the real rule,
so it can be lifted above the max of the remaining trials by luck the others do not have.

Decoys: for each true-edge rule j (the 20 long rules at phi 0.1) and a correlation ``rho``, one extra
trial

    d_j = rho * (r_j - mu_j) + sqrt(1 - rho^2) * (r'_j - mu_j) - MARGIN_SE * se_j

where ``r_j`` is rule j's net return on the evaluation draw, ``r'_j`` is the same rule's net return on an
independent draw of the same process (seed + ``INDEPENDENT_OFFSET``; same length, so it keeps the rule's
fat tails, volatility clustering and autocorrelation), and ``mu_j`` / ``se_j`` are its per-bar mean and
the s.e. of that mean on slice 15's 200,000-bar truth draw. So ``d_j`` has a true mean of -3 truth s.e.,
about the real rule's variance, and correlation about ``rho`` with the real rule. Family 40 + 20 = 60
trials. A false rejection is any rejected mirror or decoy.

Grid: phi 0.1; rho in {0.5, 0.9}; n in {1260, 2520} x returns {normal, garch} (8 cells); slice 15's B 500,
mean block 10, alpha 0.05, 2 bps; 300 fresh seeds 12600-12899 (slices 15 / 16 used 12000-12599). The same
seeds are also run without decoys, so the power cost is paired.

Pre-stated calls:

1. **H1 (FWER with partial decoys):** RW's false-rejection rate is <= 0.063 in all 8 cells.
2. **H2 (power cost, reported):** mean true discoveries with decoys >= 0.8x without, in all 8 cells.
3. **Decision:** RW stays ON in ``run_selection_diagnostics`` iff H1 passes; otherwise it goes back to
   opt-in (OFF) and the README says why. H2 is reported either way.

Expectation written before the run, from 20 dev seeds (13920-13939): see :data:`EXPECTATION`.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from purged_cv.bootstrap import romano_wolf_stepdown
from purged_cv.romano_wolf_calibration import (
    ALPHA, FWER_CAP, MEAN_BLOCK, N_BOOT, NS, RETURNS, TRUTH_N, TRUTH_SEED, _net, true_edges,
)

PHI = 0.1
RHOS = (0.5, 0.9)
SEEDS = tuple(range(12600, 12900))
DEV_SEEDS = tuple(range(13920, 13940))
MARGIN_SE = 3.0
POWER_RATIO = 0.8
INDEPENDENT_OFFSET = 500_000
EXPECTATION = (
    "From 20 dev seeds 13920-13939: H1 passes but is at risk at 2520 bars on GARCH-t returns, where 2 of 20 dev "
    "seeds rejected a decoy at rho 0.5 (FWER 0.10) and 1 of 20 at rho 0.9; the other six cells had 0. Partial decoys "
    "carry their own noise, so they slip through one at a time where slice 16's exact copies crowded each other out, "
    "and lower rho should be the looser case. H2 is at risk at 2520 bars on normal returns (dev power ratio 0.70 at "
    "rho 0.5, 0.80 at rho 0.9): unlike exact copies, partial decoys widen the bootstrap max."
)


@lru_cache(maxsize=None)
def truth_moments(returns: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(true-edge rule indices, per-bar truth mean, truth s.e. of the mean) at phi 0.1."""
    _, _, net = _net(returns, PHI, TRUTH_N, TRUTH_SEED)
    idx = np.flatnonzero(np.array(true_edges(returns, PHI)))
    mu = net.mean(axis=0)[idx]
    se = (net.std(axis=0, ddof=1) / np.sqrt(net.shape[0]))[idx]
    return idx, mu, se


def partial_decoys(M: np.ndarray, M_ind: np.ndarray, returns: str, rho: float, margin_se: float = MARGIN_SE) -> np.ndarray:
    """One decoy column per true-edge rule: rho-mix of the rule and its independent-draw twin, shifted below 0."""
    if not 0.0 <= rho <= 1.0:
        raise ValueError("rho must be in [0, 1]")
    if M.shape != M_ind.shape:
        raise ValueError("M and M_ind must have the same shape")
    idx, mu, se = truth_moments(returns)
    a = M[:, idx] - mu
    b = M_ind[:, idx] - mu
    return rho * a + np.sqrt(1.0 - rho * rho) * b - margin_se * se


def with_partial_decoys(M: np.ndarray, M_ind: np.ndarray, returns: str, rho: float,
                        margin_se: float = MARGIN_SE) -> tuple[np.ndarray, np.ndarray]:
    D = partial_decoys(M, M_ind, returns, rho, margin_se)
    truth = np.concatenate([np.array(true_edges(returns, PHI)), np.zeros(D.shape[1], dtype=bool)])
    return np.hstack([M, D]), truth


def one_seed(n: int, returns: str, seed: int, rhos=RHOS, margin_se: float = MARGIN_SE) -> dict:
    _, _, M = _net(returns, PHI, n, seed)
    _, _, M_ind = _net(returns, PHI, n, seed + INDEPENDENT_OFFSET)
    base_truth = np.array(true_edges(returns, PHI))
    k = M.shape[1]
    rw0 = romano_wolf_stepdown(M, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA)
    out = {"seed": seed, "base_true": int((rw0["rejected"] & base_truth).sum()),
           "base_false": int((rw0["rejected"] & ~base_truth).sum())}
    for rho in rhos:
        X, truth = with_partial_decoys(M, M_ind, returns, rho, margin_se)
        rw = romano_wolf_stepdown(X, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA)
        rej = rw["rejected"]
        out[f"rho{rho}"] = {"true": int((rej & truth).sum()), "false": int((rej & ~truth).sum()),
                            "false_decoys": int(rej[k:].sum()), "false_mirrors": int((rej[:k] & ~base_truth).sum()),
                            "min_decoy_p": float(rw["p_adj"][k:].min())}
    return out


def run_job(job):
    n, returns, seed = job
    return (n, returns), one_seed(n, returns, seed)


def summarize(rows: list[dict], rho: float) -> dict:
    k = len(rows)
    key = f"rho{rho}"
    fwer = float(np.mean([r[key]["false"] > 0 for r in rows]))
    base_true = float(np.mean([r["base_true"] for r in rows]))
    dec_true = float(np.mean([r[key]["true"] for r in rows]))
    return {"n_seeds": k, "rho": rho, "fwer": fwer, "fwer_se": float(np.sqrt(fwer * (1 - fwer) / k)),
            "decoy_false_rate": float(np.mean([r[key]["false_decoys"] > 0 for r in rows])),
            "mirror_false_rate": float(np.mean([r[key]["false_mirrors"] > 0 for r in rows])),
            "base_fwer": float(np.mean([r["base_false"] > 0 for r in rows])),
            "base_mean_true": base_true, "dec_mean_true": dec_true,
            "power_ratio": dec_true / base_true if base_true > 0 else float("nan"),
            "median_min_decoy_p": float(np.median([r[key]["min_decoy_p"] for r in rows]))}


def call(cells: dict) -> dict:
    """``cells`` maps (n, returns, rho) -> summarize() output."""
    n_cells = len(NS) * len(RETURNS) * len(RHOS)
    h1 = bool(len(cells) == n_cells and all(v["fwer"] <= FWER_CAP for v in cells.values()))
    h2 = bool(len(cells) == n_cells and all(v["power_ratio"] >= POWER_RATIO for v in cells.values()))
    return {"H1": h1, "H2": h2, "rw_in_diagnostics": "ON" if h1 else "OFF"}


__all__ = ["SEEDS", "DEV_SEEDS", "RHOS", "NS", "RETURNS", "truth_moments", "partial_decoys", "with_partial_decoys",
           "one_seed", "run_job", "summarize", "call"]


# ---------------------------------------------------------------------------
# Reported sensitivity (no call; written after the H1 / H2 run): decoys at a true mean of exactly zero.
# Slice 16's second weakness: its decoys sat 3 truth s.e. below zero, null with near-certainty; a rule at
# exactly zero is the boundary of the null and should be rejected a little more often. Same seeds, same
# family size; rho 1.0 here is slice 16's exact copy moved up to zero.

ZERO_MARGIN_RHOS = (0.5, 0.9, 1.0)


def run_zero_margin_job(job):
    n, returns, seed = job
    return (n, returns), one_seed(n, returns, seed, rhos=ZERO_MARGIN_RHOS, margin_se=0.0)
