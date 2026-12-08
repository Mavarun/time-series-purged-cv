"""Slice 18 protocol: does SPA-style trimming win back the power that near-null rules cost Romano-Wolf? (frozen 2026-12-08)

Slice 17's first weakness: 20 partly correlated near-null decoys kept RW's FWER (0.003-0.013) but cost
21.5-23.2% of the true discoveries at 1260 bars and rho 0.5 (H2 failed in 2 of 8 cells). The stepdown uses
the least-favourable null (every trial re-centred to zero), so every trial widens the bootstrap max,
including the 20 short mirrors whose Sharpes are clearly negative. ``romano_wolf_stepdown(recentre="spa")``
(Hansen 2005; stepwise form Hsu, Hsu & Kuan 2010) lets a trial whose studentised statistic is below
``-sqrt(2 log log T)`` keep its own negative mean in the null.

What trimming can and cannot do here (stated before the run): the decoys sit 3 *truth* s.e. below zero,
about -0.24 *sample* s.e. at 1260 bars, far above the about -2 s.e. trimming line, so they are not trimmed.
Any power won back has to come from dropping the clearly negative mirrors, which widen the max in both the
decoy and no-decoy runs. So the test is whether that general gain is big enough to cover the decoys' cost.

Design: slice 17's decoys exactly (``romano_wolf_partial.with_partial_decoys``, rho 0.5 / 0.9, margin 3 truth
s.e., independent twin at seed + 500,000), slice 15's grid and settings (40 rules, 2 bps, B 500, mean block 10,
alpha 0.05), 300 fresh seeds 12900-13199 (slices 15-17 used 12000-12899). Cells: phi 0.1 x n {1260, 2520} x
returns {normal, garch} x rho (8 decoy cells) plus phi 0 x n x returns (4 null cells, 40 rules, where only
FWER is defined). Per seed, the least-favourable ("rc") and the SPA stepdown run on the same bootstrap seed.

Pre-stated calls:

1. **H1 (FWER):** SPA's false-rejection rate is <= 0.063 in all 12 cells (8 decoy + 4 null).
2. **H2 (power back):** SPA's mean true discoveries *with* decoys >= 0.8x the rc stepdown's mean true
   discoveries *without* decoys (slice 17's bar, same seeds) in all 8 decoy cells.
3. **H3 (OOS, net of 2 bps):** in the 4 phi 0.1 cells without decoys, on seeds where the rc stepdown rejects,
   the SPA set's equal-weight book has mean annualised OOS net Sharpe >= the rc set's book minus 0.02, in >= 3
   of 4 cells (fresh continuation at seed + 100,000, as slice 15).
4. **Ship:** ``run_selection_diagnostics`` reports SPA discoveries (``spa_n_rejected``) iff H1, H2 and H3 pass;
   otherwise ``recentre="spa"`` stays opt-in (OFF). The rc counts stay either way.

Expectation written before the run, from 20 dev seeds (13940-13959): see :data:`EXPECTATION`.
"""

from __future__ import annotations

import numpy as np

from purged_cv.bootstrap import romano_wolf_stepdown
from purged_cv.romano_wolf_calibration import (
    ALPHA, FWER_CAP, MEAN_BLOCK, N_BOOT, NS, OOS_OFFSET, RETURNS, _book_sharpe, _net, true_edges,
)
from purged_cv.romano_wolf_partial import INDEPENDENT_OFFSET, MARGIN_SE, RHOS, with_partial_decoys

PHIS = (0.0, 0.1)
SEEDS = tuple(range(12900, 13200))
DEV_SEEDS = tuple(range(13940, 13960))
POWER_RATIO = 0.8
OOS_TOL = 0.02
OOS_CELLS_NEEDED = 3
EXPECTATION = (
    "From 20 dev seeds 13940-13959 (python scripts/run_romano_wolf_spa.py --dev): H2 likely fails. SPA trims about "
    "6-9 of the 20 mirrors and about 1 decoy per seed, and lifts the decoy power ratio at 2520 bars (normal rho 0.5: "
    "0.67 -> 0.79), but at 1260 normal rho 0.5 it gains nothing (0.67 -> 0.67): there the true rules are near the "
    "line and the decoys, not the mirrors, set the max. H1 is at risk only through noise (2 of 20 dev seeds false at "
    "2520 normal phi 0 for rc and SPA alike; SPA added one false seed at 1260 normal phi 0 and one at 2520 normal rho "
    "0.5). H3 is at risk: the extra SPA rules are weaker true edges, and the dev SPA book trailed the rc book by "
    "0.06-0.11 OOS Sharpe on normal returns (6 and 15 seeds), passing 2 of 4 cells."
)


def _rw(X: np.ndarray, seed: int, recentre: str) -> dict:
    return romano_wolf_stepdown(X, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA, recentre=recentre)


def one_seed(n: int, returns: str, phi: float, seed: int) -> dict:
    _, _, M = _net(returns, phi, n, seed)
    truth = np.array(true_edges(returns, phi))
    k = M.shape[1]
    out = {"seed": seed}
    base = {}
    for rc in ("rc", "spa"):
        rw = _rw(M, seed, rc)
        rej = rw["rejected"]
        base[rc] = rej
        out[f"{rc}_true"] = int((rej & truth).sum())
        out[f"{rc}_false"] = int((rej & ~truth).sum())
        out[f"{rc}_trimmed"] = int(rw["trimmed"].sum())
    if phi == 0.0:
        return out
    if base["rc"].any():
        r_f, P_f, _ = _net(returns, phi, n, seed + OOS_OFFSET)
        out["oos_rc"] = _book_sharpe(r_f, P_f, np.flatnonzero(base["rc"]))
        out["oos_spa"] = _book_sharpe(r_f, P_f, np.flatnonzero(base["spa"]))
    _, _, M_ind = _net(returns, phi, n, seed + INDEPENDENT_OFFSET)
    for rho in RHOS:
        X, tr = with_partial_decoys(M, M_ind, returns, rho, MARGIN_SE)
        for rc in ("rc", "spa"):
            rw = _rw(X, seed, rc)
            rej = rw["rejected"]
            out[f"rho{rho}_{rc}"] = {"true": int((rej & tr).sum()), "false": int((rej & ~tr).sum()),
                                     "decoys_trimmed": int(rw["trimmed"][k:].sum()),
                                     "mirrors_trimmed": int((rw["trimmed"][:k] & ~truth).sum())}
    return out


def run_job(job):
    n, returns, phi, seed = job
    return (n, returns, phi), one_seed(n, returns, phi, seed)


def _rate(x) -> float:
    return float(np.mean(x))


def summarize_null(rows: list[dict]) -> dict:
    k = len(rows)
    f = {rc: _rate([r[f"{rc}_false"] > 0 for r in rows]) for rc in ("rc", "spa")}
    return {"n_seeds": k, "rc_fwer": f["rc"], "spa_fwer": f["spa"], "fwer": f["spa"],
            "fwer_se": float(np.sqrt(f["spa"] * (1 - f["spa"]) / k)),
            "mean_trimmed": _rate([r["spa_trimmed"] for r in rows])}


def summarize_decoy(rows: list[dict], rho: float) -> dict:
    k = len(rows)
    key = f"rho{rho}"
    base_rc = _rate([r["rc_true"] for r in rows])
    rc_dec = _rate([r[f"{key}_rc"]["true"] for r in rows])
    spa_dec = _rate([r[f"{key}_spa"]["true"] for r in rows])
    fwer = _rate([r[f"{key}_spa"]["false"] > 0 for r in rows])
    return {"n_seeds": k, "rho": rho, "fwer": fwer, "fwer_se": float(np.sqrt(fwer * (1 - fwer) / k)),
            "rc_fwer": _rate([r[f"{key}_rc"]["false"] > 0 for r in rows]),
            "base_rc_true": base_rc, "base_spa_true": _rate([r["spa_true"] for r in rows]),
            "rc_dec_true": rc_dec, "spa_dec_true": spa_dec,
            "rc_power_ratio": rc_dec / base_rc if base_rc > 0 else float("nan"),
            "power_ratio": spa_dec / base_rc if base_rc > 0 else float("nan"),
            "mirrors_trimmed": _rate([r[f"{key}_spa"]["mirrors_trimmed"] for r in rows]),
            "decoys_trimmed": _rate([r[f"{key}_spa"]["decoys_trimmed"] for r in rows])}


def summarize_oos(rows: list[dict]) -> dict:
    o = [r for r in rows if "oos_rc" in r]
    d = [r["oos_spa"] - r["oos_rc"] for r in o]
    return {"n_oos": len(o), "oos_rc": _rate([r["oos_rc"] for r in o]) if o else float("nan"),
            "oos_spa": _rate([r["oos_spa"] for r in o]) if o else float("nan"),
            "oos_diff_se": float(np.std(d, ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")}


def call(null_cells: dict, decoy_cells: dict, oos_cells: dict) -> dict:
    """``null_cells`` (n, returns) -> summarize_null; ``decoy_cells`` (n, returns, rho) -> summarize_decoy;
    ``oos_cells`` (n, returns) -> summarize_oos."""
    n_null, n_dec = len(NS) * len(RETURNS), len(NS) * len(RETURNS) * len(RHOS)
    complete = len(null_cells) == n_null and len(decoy_cells) == n_dec and len(oos_cells) == n_null
    h1 = bool(complete and all(v["fwer"] <= FWER_CAP for v in [*null_cells.values(), *decoy_cells.values()]))
    h2 = bool(complete and all(v["power_ratio"] >= POWER_RATIO for v in decoy_cells.values()))
    ok = [c for c, v in oos_cells.items() if v["n_oos"] > 0 and v["oos_spa"] >= v["oos_rc"] - OOS_TOL]
    h3 = bool(complete and len(ok) >= OOS_CELLS_NEEDED)
    return {"H1": h1, "H2": h2, "H3": h3, "oos_cells_ok": len(ok),
            "spa_in_diagnostics": "ON" if (h1 and h2 and h3) else "OFF"}


__all__ = ["SEEDS", "DEV_SEEDS", "PHIS", "RHOS", "NS", "RETURNS", "one_seed", "run_job", "summarize_null",
           "summarize_decoy", "summarize_oos", "call"]
