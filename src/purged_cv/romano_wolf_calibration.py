"""Slice 15 protocol: can a Romano-Wolf stepdown name *several* real rules without losing FWER control? (frozen 2026-11-30)

The Weaknesses list since slice 3 says the max-statistic / reality-check test only asks whether
the *best* trial beats luck, and there is no stepwise (Romano-Wolf) procedure for several
winners. ``bootstrap.romano_wolf_stepdown`` reuses the slice-5 stationary-bootstrap null, so its
first step is the reality check and anything beyond is extra discoveries.

Truth: phi = 0 -> no rule has an edge (gross mean 0, costs > 0). phi = 0.1 -> a rule is a true
edge iff its net-of-cost Sharpe on one 200,000-bar draw of the same process (seed 99,000, not a
grid seed) is > 0. A *false rejection* is any rejected rule that is not a true edge.

Grid: 40-rule default grid, 2 bps per unit position change, n in {1260, 2520} x returns
{normal, garch} x phi in {0, 0.1}; B = 500 bootstrap draws, mean block 10 (slice 5's a-priori
choice), alpha 0.05; 300 fresh seeds 12000-12299 (slices 4-14 used 0-199, 5000-5299,
7000-11299). OOS: for every seed the selected rules are re-run, unchanged, on a fresh
continuation of the same process (seed + 100,000, same n): the RW set as one equal-weight book
(positions averaged, so netting trades are not charged twice) vs the reality check's single best
rule. Only seeds where the reality check rejects are compared (then RW rejects too).

Pre-stated calls:

1. **H1 (FWER):** RW's false-rejection rate is <= 0.063 (5% + 1 binomial s.e. at 300 seeds) in
   all 8 cells.
2. **H2 (more discoveries):** in the 4 phi = 0.1 cells, RW's mean number of true-edge rules
   rejected is >= 1.5x the reality check's (its power; it can name at most one) in >= 3 cells.
3. **H3 (OOS):** in the 4 phi = 0.1 cells, the RW book's mean annualised OOS net Sharpe is >= the
   reality-check best rule's in >= 3 cells.
4. **Ship** RW counts into ``run_selection_diagnostics`` iff H1, H2 and H3 all pass. Otherwise it
   stays an opt-in function (OFF). No existing default changes either way.

Expectation written before the run: H1 passes (stepdown on a block bootstrap); H2 passes at
2520 bars and is marginal at 1260, since the 1-3 bar momentum rules share one edge and should
clear together; H3 passes, because averaging several true rules should cut OOS noise.
Only a 2-seed smoke run (to check the script runs) precedes the full run.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from purged_cv.bootstrap import romano_wolf_stepdown
from purged_cv.calibration import INNOVATIONS
from purged_cv.selection import default_rule_grid, net_returns_from_positions, rule_positions

NS = (1260, 2520)
RETURNS = ("normal", "garch")
PHIS = (0.0, 0.1)
SEEDS = tuple(range(12000, 12300))
TRUTH_N = 200_000
TRUTH_SEED = 99_000
OOS_OFFSET = 100_000
COST_BPS = 2.0
VOL = 0.01
N_BOOT = 500
MEAN_BLOCK = 10.0
ALPHA = 0.05
FWER_CAP = 0.063
DISCOVERY_RATIO = 1.5
CELLS_NEEDED = 3


def _net(returns: str, phi: float, n: int, seed: int):
    grid = default_rule_grid()
    r = INNOVATIONS[returns](n, phi, VOL, seed)
    P = rule_positions(r, grid)
    warm = max(L for L, _, _ in grid) + 1
    _, _, net = net_returns_from_positions(r, P, COST_BPS)
    return r[warm:], P[warm:], net[warm:]


@lru_cache(maxsize=None)
def true_edges(returns: str, phi: float) -> tuple[bool, ...]:
    """Per-rule truth: net Sharpe > 0 on a 200k-bar draw (phi 0 -> none by construction)."""
    if phi == 0.0:
        return tuple([False] * len(default_rule_grid()))
    _, _, net = _net(returns, phi, TRUTH_N, TRUTH_SEED)
    sd = net.std(axis=0, ddof=1)
    return tuple(bool(x) for x in (net.mean(axis=0) / np.where(sd > 0, sd, np.inf) > 0))


def _book_sharpe(r: np.ndarray, P: np.ndarray, cols: np.ndarray) -> float:
    pos = P[:, cols].mean(axis=1)
    _, _, net = net_returns_from_positions(r, pos, COST_BPS)
    sd = net.std(ddof=1)
    return float(np.sqrt(252) * net.mean() / sd) if sd > 0 else 0.0


def one_seed(n: int, returns: str, phi: float, seed: int) -> dict:
    _, _, M = _net(returns, phi, n, seed)
    rw = romano_wolf_stepdown(M, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA)
    truth = np.array(true_edges(returns, phi))
    rej = rw["rejected"]
    best = int(np.argmax(rw["t"]))
    rc_rej = bool(rej[best])  # first stepdown p == reality-check p
    out = {"seed": seed, "rw_n": int(rej.sum()), "rw_true": int((rej & truth).sum()),
           "rw_false": int((rej & ~truth).sum()), "rc_rej": rc_rej, "rc_true": bool(rc_rej and truth[best]),
           "rc_false": bool(rc_rej and not truth[best])}
    if rc_rej:
        r_f, P_f, _ = _net(returns, phi, n, seed + OOS_OFFSET)
        out["oos_rw"] = _book_sharpe(r_f, P_f, np.flatnonzero(rej))
        out["oos_rc"] = _book_sharpe(r_f, P_f, np.array([best]))
    return out


def run_job(job):
    n, returns, phi, seed = job
    return (n, returns, phi), one_seed(n, returns, phi, seed)


def summarize(rows: list[dict]) -> dict:
    k = len(rows)
    fwer = float(np.mean([r["rw_false"] > 0 for r in rows]))
    rc_fp = float(np.mean([r["rc_false"] for r in rows]))
    oos = [r for r in rows if r["rc_rej"]]
    return {
        "n_seeds": k,
        "rw_fwer": fwer, "rw_fwer_se": float(np.sqrt(fwer * (1 - fwer) / k)),
        "rc_false_rate": rc_fp,
        "rw_mean_rejected": float(np.mean([r["rw_n"] for r in rows])),
        "rw_mean_true": float(np.mean([r["rw_true"] for r in rows])),
        "rc_power": float(np.mean([r["rc_true"] for r in rows])),
        "n_oos": len(oos),
        "oos_rw": float(np.mean([r["oos_rw"] for r in oos])) if oos else float("nan"),
        "oos_rc": float(np.mean([r["oos_rc"] for r in oos])) if oos else float("nan"),
        "oos_diff_se": float(np.std([r["oos_rw"] - r["oos_rc"] for r in oos], ddof=1) / np.sqrt(len(oos)))
        if len(oos) > 1 else float("nan"),
    }


def call(cells: dict) -> dict:
    """``cells`` maps (n, returns, phi) -> summarize() output."""
    h1 = bool(len(cells) == 8 and all(v["rw_fwer"] <= FWER_CAP for v in cells.values()))
    edge = {c: v for c, v in cells.items() if c[2] == 0.1}
    disc = [c for c, v in edge.items() if v["rw_mean_true"] >= DISCOVERY_RATIO * v["rc_power"] and v["rc_power"] > 0]
    oos = [c for c, v in edge.items() if v["n_oos"] > 0 and v["oos_rw"] >= v["oos_rc"]]
    h2 = bool(len(edge) == 4 and len(disc) >= CELLS_NEEDED)
    h3 = bool(len(edge) == 4 and len(oos) >= CELLS_NEEDED)
    return {"H1": h1, "H2": h2, "H3": h3, "discovery_cells_ok": len(disc), "oos_cells_ok": len(oos),
            "ship": bool(h1 and h2 and h3)}
