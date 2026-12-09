"""Slice 19 post-hoc (decides nothing): why the studentised stepdown gains power.

The studentised stepdown divides each rule's statistic and draws by ``s_j = sd_b(D_bj)``, the bootstrap
scale of its own centred Sharpe draws. For iid returns every ``s_j`` would be close to 1; the stationary
bootstrap keeps serial dependence, so rules whose net returns are serially dependent get a different scale,
and the plain max over draws is dominated by the widest-scale rules. This reading reports, on the first
``N_SEEDS`` fresh seeds of each (n, returns) cell at phi 0.1 without decoys, the mean ``s_j`` by lookback
and the share of trials whose scale is above 1, and which rules the studentised stepdown adds.
"""

from __future__ import annotations

import numpy as np

from purged_cv import romano_wolf_fdr as F

N_SEEDS = 40


def scales_one(n: int, returns: str, seed: int) -> dict:
    from purged_cv.bootstrap import centred_draws, stepdown_from_draws, studentized
    from purged_cv.romano_wolf_calibration import ALPHA, MEAN_BLOCK, N_BOOT, _net

    _, _, M = _net(returns, 0.1, n, seed)
    t, D = centred_draws(M, n_boot=N_BOOT, mean_block=MEAN_BLOCK, seed=seed)
    _, _, s = studentized(t, D)
    trim = stepdown_from_draws(t, D, M.shape[0], alpha=ALPHA, spa_trim=True)["rejected"]
    stud = stepdown_from_draws(t, D, M.shape[0], alpha=ALPHA, spa_trim=True, studentize=True)["rejected"]
    return {"s": s, "added": stud & ~trim, "dropped": trim & ~stud}


def run(n_seeds: int = N_SEEDS) -> dict:
    from purged_cv.selection import default_rule_grid

    grid = default_rule_grid()
    lbs = sorted({L for L, _, _ in grid})
    out = {"n_seeds": n_seeds, "cells": []}
    for n in F.NS:
        for ret in F.RETURNS:
            rs = [scales_one(n, ret, s) for s in F.SEEDS[:n_seeds]]
            S = np.array([r["s"] for r in rs])
            added = np.array([r["added"] for r in rs]).sum(axis=0)
            dropped = np.array([r["dropped"] for r in rs]).sum(axis=0)
            by_lb = {str(L): round(float(S[:, [j for j, g in enumerate(grid) if g[0] == L]].mean()), 3) for L in lbs}
            out["cells"].append({
                "n": n, "returns": ret, "mean_scale": round(float(S.mean()), 3),
                "scale_p10": round(float(np.percentile(S, 10)), 3), "scale_p90": round(float(np.percentile(S, 90)), 3),
                "share_scale_above_1": round(float((S > 1).mean()), 3), "mean_scale_by_lookback": by_lb,
                "added_total": int(added.sum()), "dropped_total": int(dropped.sum()),
                "added_by_lookback": {str(L): int(added[[j for j, g in enumerate(grid) if g[0] == L]].sum()) for L in lbs}})
    return out
