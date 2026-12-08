"""Slice 18 protocol: does Hansen-style trimming of poor rules recover the power partial decoys cost Romano-Wolf? (frozen 2026-12-08)

Slice 17 kept Romano-Wolf ON (FWER 0.003-0.013 with 20 partly-correlated near-null decoys) but its
power ratio fell below 0.8x in 2 of 8 cells (1260 bars, rho 0.5: normal 0.785, GARCH-t 0.768). Its
next step: Hansen's (2005) SPA idea applied before the stepdown, as in the stepwise SPA test of Hsu,
Hsu & Kuan (2010). The plain stepdown centres every trial's bootstrap draw on its own Sharpe (the
least-favourable null: every trial at exactly zero), so clearly bad rules still compete in the
bootstrap max and widen it. SPA_c re-centring adds a trial's own negative statistic back to its draws
when that statistic is far below zero:

    Z_bj = D_bj + t_j * 1{t_j < -sqrt(2 log log T)},   D_bj = sqrt(T) (SR*_bj - SR_j),  t_j = sqrt(T) SR_j

so a trimmed trial sits |t_j| below the others in every draw and effectively leaves the max. The
threshold ``sqrt(2 log log T)`` is Hansen's, with T the rows after the 90-bar warm-up (1.98 at 1170, 2.03 at 2430); fixed here, not
tuned. ``t_j`` is the iid Sharpe t used by the existing stepdown (no HAC correction), so a serially
dependent rule's t is not exactly studentised - a named limit. The offsets are <= 0, so every tail max
can only fall: the trimmed stepdown rejects a superset of the plain one on the same draws, and the
question is purely whether FWER survives the extra rejections.

What it can and cannot trim, said before any run: slice 17's decoys sit -3 *truth* s.e. below zero,
where the truth s.e. comes from a 200,000-bar draw, so on 1260 bars a decoy's expected t is only
about -0.24 - decoys are near-null, not poor, and are never trimmed on average. What can be trimmed is
the short mirror rules with clearly negative net Sharpe (truth t at 1260 bars down to -3.8; about 3-5
of the 20 sit below -1.98). So any power recovered comes from a lower bootstrap max via the mirrors,
not from removing decoys.

Grid: slice 17's exactly - phi 0.1; rho in {0.5, 0.9}; n in {1260, 2520} x returns {normal, garch}
(8 decoy cells, plus the 4 no-decoy cells); B 500, mean block 10, alpha 0.05, 2 bps, 60-trial family
with decoys. Plus the 4 all-null cells of slice 15 (phi 0, 40 rules, no decoys) because trimming is
most dangerous when nothing is real. Fresh seeds 12900-13199 (slices 15-17 used 12000-12899; dev seeds
13900-13939 were used by slices 16-17). The plain and trimmed stepdowns share the bootstrap draws
(same seed), so every comparison is paired.

Pre-stated calls:

1. **H1 (FWER):** the trimmed stepdown's false-rejection rate is <= 0.063 in all 16 cells (8 decoy
   cells, 4 phi 0.1 no-decoy cells, 4 phi 0 cells).
2. **H2 (power recovered):** trimmed-with-decoys mean true discoveries >= 0.8x *plain*-without-decoys
   (slice 17's denominator) in all 8 decoy cells.
3. **H3 (reported, no call):** trimmed vs plain mean true discoveries, with and without decoys, and
   the mean number of trials trimmed per cell.
4. **Decision:** ``spa_trim`` turns ON in ``run_selection_diagnostics`` iff H1 and H2 both pass;
   otherwise it stays an opt-in argument of ``romano_wolf_stepdown`` (OFF) and plain RW stays as is.

Expectation written before any seed is run (no dev run; reasoning above): H1 passes, since trimming
only removes rules many s.e. below zero, though the phi 0 cells are the place it could slip. H2 most
likely still fails at 1260 bars / rho 0.5: dropping 3-5 of 60 near-independent-of-the-max mirror
columns should lift the 1260-bar power by a few per cent, not the ~2-4 points of ratio needed, and the
decoys that cost the power are untouched. So the expected decision is OFF.
"""

from __future__ import annotations

import numpy as np

from purged_cv.romano_wolf_calibration import FWER_CAP, NS, RETURNS

PHI = 0.1
RHOS = (0.5, 0.9)
SEEDS = tuple(range(12900, 13200))
POWER_RATIO = 0.8
EXPECTATION = (
    "No dev run. H1 passes (only rules many s.e. below zero are trimmed; phi 0 is where it could slip). H2 most "
    "likely still fails at 1260 bars / rho 0.5: the decoys that cost the power have t near -0.24 and are never "
    "trimmed; only 3-5 short mirrors fall below -sqrt(2 log log T), which should lift power a few per cent, not "
    "enough. Expected decision: OFF."
)


def spa_threshold(T: int) -> float:
    """Hansen's (2005) trimming threshold sqrt(2 log log T) on the t scale."""
    if T < 16:
        raise ValueError("T must be >= 16 so that log log T > 0 is meaningful")
    return float(np.sqrt(2.0 * np.log(np.log(T))))


def call(fwer_cells: dict, power_cells: dict) -> dict:
    """``fwer_cells``: 16 cell -> trimmed FWER; ``power_cells``: 8 decoy cell -> trimmed-with / plain-without ratio."""
    n_fwer = len(NS) * len(RETURNS) * (len(RHOS) + 2)
    n_pow = len(NS) * len(RETURNS) * len(RHOS)
    h1 = bool(len(fwer_cells) == n_fwer and all(v <= FWER_CAP for v in fwer_cells.values()))
    h2 = bool(len(power_cells) == n_pow and all(v >= POWER_RATIO for v in power_cells.values()))
    return {"H1": h1, "H2": h2, "spa_trim_in_diagnostics": "ON" if (h1 and h2) else "OFF"}


# ---------------------------------------------------------------------------
# The run (written after the protocol above was committed; nothing in it changes a frozen choice).

def _rw(X: np.ndarray, seed: int, spa: bool) -> dict:
    from purged_cv.bootstrap import romano_wolf_stepdown
    from purged_cv.romano_wolf_calibration import ALPHA, MEAN_BLOCK, N_BOOT

    return romano_wolf_stepdown(X, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed, alpha=ALPHA, spa_trim=spa)


def _score(rw: dict, truth: np.ndarray, k: int) -> dict:
    rej = rw["rejected"]
    return {"true": int((rej & truth).sum()), "false": int((rej & ~truth).sum()),
            "false_decoys": int(rej[k:].sum()), "trimmed": int(rw["trimmed"].sum()),
            "trimmed_decoys": int(rw["trimmed"][k:].sum())}


def one_seed(n: int, returns: str, seed: int) -> dict:
    """phi 0.1: plain / trimmed, without decoys and with partial decoys at each rho; phi 0: plain / trimmed."""
    from purged_cv.romano_wolf_calibration import _net, true_edges
    from purged_cv.romano_wolf_partial import INDEPENDENT_OFFSET, with_partial_decoys

    _, _, M = _net(returns, PHI, n, seed)
    _, _, M_ind = _net(returns, PHI, n, seed + INDEPENDENT_OFFSET)
    truth = np.array(true_edges(returns, PHI))
    k = M.shape[1]
    out: dict = {"seed": seed}
    for spa in (False, True):
        tag = "spa" if spa else "plain"
        out[f"base_{tag}"] = _score(_rw(M, seed, spa), truth, k)
        for rho in RHOS:
            X, tr = with_partial_decoys(M, M_ind, returns, rho)
            out[f"rho{rho}_{tag}"] = _score(_rw(X, seed, spa), tr, k)
    _, _, M0 = _net(returns, 0.0, n, seed)
    none = np.zeros(M0.shape[1], dtype=bool)
    for spa in (False, True):
        out[f"phi0_{'spa' if spa else 'plain'}"] = _score(_rw(M0, seed, spa), none, M0.shape[1])
    return out


def run_job(job):
    n, returns, seed = job
    return (n, returns), one_seed(n, returns, seed)


KEYS = ("base", "rho0.5", "rho0.9", "phi0")


def summarize(rows: list[dict]) -> dict:
    """Per (n, returns): FWER / mean true / mean trimmed for every arm, and the H2 ratios."""
    k = len(rows)
    out: dict = {"n_seeds": k}
    for key in KEYS:
        for tag in ("plain", "spa"):
            xs = [r[f"{key}_{tag}"] for r in rows]
            f = float(np.mean([x["false"] > 0 for x in xs]))
            out[f"{key}_{tag}"] = {"fwer": f, "fwer_se": float(np.sqrt(f * (1 - f) / k)),
                                   "mean_true": float(np.mean([x["true"] for x in xs])),
                                   "mean_trimmed": float(np.mean([x["trimmed"] for x in xs])),
                                   "mean_trimmed_decoys": float(np.mean([x["trimmed_decoys"] for x in xs])),
                                   "false_seeds": [r["seed"] for r, x in zip(rows, xs) if x["false"] > 0]}
    base = out["base_plain"]["mean_true"]
    for rho in RHOS:
        for tag in ("plain", "spa"):
            v = out[f"rho{rho}_{tag}"]["mean_true"]
            out[f"ratio_rho{rho}_{tag}"] = v / base if base > 0 else float("nan")
    return out


def cells_for_call(summ: dict) -> tuple[dict, dict]:
    """``summ`` maps (n, returns) -> summarize(); returns the two dicts :func:`call` takes."""
    fwer = {(n, r, key): s[f"{key}_spa"]["fwer"] for (n, r), s in summ.items() for key in KEYS}
    power = {(n, r, rho): s[f"ratio_rho{rho}_spa"] for (n, r), s in summ.items() for rho in RHOS}
    return fwer, power
