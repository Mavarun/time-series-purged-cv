"""Slice 17 post-hoc readings (decide nothing; written after the calls).

1. Realised correlation: median and 10-90% range over seeds of corr(decoy_j, rule_j), per cell. Under
   GARCH-t the evaluation draw and its independent twin have different realised variances, so the
   realised correlation spreads around rho.
2. Why rho 0.5 costs power: the smallest adjusted p-value over the true rules (the first stepdown
   step) without decoys and with them. Partial decoys bring their own noise into the bootstrap max, so
   every true rule is compared with a wider max; exact copies (slice 16) did not widen it.

Runs on the first ``N_POSTHOC`` evaluation seeds per (n, returns).
"""

from __future__ import annotations

import numpy as np

from purged_cv.bootstrap import romano_wolf_stepdown
from purged_cv.romano_wolf_calibration import ALPHA, MEAN_BLOCK, N_BOOT, _net, true_edges
from purged_cv.romano_wolf_partial import (
    INDEPENDENT_OFFSET, PHI, RHOS, SEEDS, truth_moments, with_partial_decoys,
)

N_POSTHOC = 100


def one_seed(n: int, returns: str, seed: int) -> dict:
    _, _, M = _net(returns, PHI, n, seed)
    _, _, M2 = _net(returns, PHI, n, seed + INDEPENDENT_OFFSET)
    truth = np.array(true_edges(returns, PHI))
    idx, _, _ = truth_moments(returns)
    k = M.shape[1]
    rw0 = romano_wolf_stepdown(M, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA)
    out = {"seed": seed, "p_true_min_base": float(rw0["p_adj"][truth].min())}
    for rho in RHOS:
        X, _ = with_partial_decoys(M, M2, returns, rho)
        rw = romano_wolf_stepdown(X, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA)
        corr = [float(np.corrcoef(X[:, k + i], M[:, j])[0, 1]) for i, j in enumerate(idx)]
        out[f"rho{rho}"] = {"corr_median": float(np.median(corr)), "p_true_min": float(rw["p_adj"][:k][truth].min())}
    return out


def run_job(job):
    n, returns, seed = job
    return (n, returns), one_seed(n, returns, seed)


def jobs(ns, returns_list):
    return [(n, r, s) for n in ns for r in returns_list for s in SEEDS[:N_POSTHOC]]


def summarize(rows: list[dict]) -> dict:
    out = {"n_seeds": len(rows), "median_p_true_min_base": float(np.median([r["p_true_min_base"] for r in rows]))}
    for rho in RHOS:
        c = np.array([r[f"rho{rho}"]["corr_median"] for r in rows])
        p = np.array([r[f"rho{rho}"]["p_true_min"] for r in rows])
        base = np.array([r["p_true_min_base"] for r in rows])
        out[f"rho{rho}"] = {"corr_median": float(np.median(c)), "corr_p10": float(np.quantile(c, 0.1)),
                            "corr_p90": float(np.quantile(c, 0.9)), "median_p_true_min": float(np.median(p)),
                            "share_p_up": float(np.mean(p > base + 1e-12))}
    return out
