"""Slice 18's frozen protocol: fresh seeds, the shared decoy construction, the calls and the expectation."""

import numpy as np

from purged_cv import romano_wolf_calibration as S15
from purged_cv import romano_wolf_decoys as S16
from purged_cv import romano_wolf_partial as S17
from purged_cv import romano_wolf_spa as P


def test_frozen_and_fresh():
    assert P.SEEDS == tuple(range(12900, 13200)) and P.DEV_SEEDS == tuple(range(13940, 13960))
    used = set(S15.SEEDS) | set(S16.SEEDS) | set(S16.DEV_SEEDS) | set(S17.SEEDS) | set(S17.DEV_SEEDS)
    assert not set(P.SEEDS) & used and not set(P.DEV_SEEDS) & used and not set(P.SEEDS) & set(P.DEV_SEEDS)
    assert (P.PHIS, P.RHOS, P.POWER_RATIO, P.OOS_TOL, P.OOS_CELLS_NEEDED) == ((0.0, 0.1), (0.5, 0.9), 0.8, 0.02, 3)
    assert "13940-13959" in P.EXPECTATION and "H2 likely fails" in P.EXPECTATION


def test_one_seed_shape_and_spa_never_rejects_less():
    r = P.one_seed(1260, "normal", 0.1, P.DEV_SEEDS[0])
    assert r["spa_true"] >= r["rc_true"] and r["rc_trimmed"] == 0
    for rho in P.RHOS:
        rc, spa = r[f"rho{rho}_rc"], r[f"rho{rho}_spa"]
        assert spa["true"] + spa["false"] >= rc["true"] + rc["false"]
        assert 0 <= spa["mirrors_trimmed"] <= 20 and 0 <= spa["decoys_trimmed"] <= 20
    null = P.one_seed(1260, "normal", 0.0, P.DEV_SEEDS[0])
    assert "rho0.5_rc" not in null and null["spa_true"] == 0


def _cells(fwer=0.01, ratio=0.9, oos=(0.8, 0.79)):
    nulls = {(n, r): {"fwer": fwer} for n in P.NS for r in P.RETURNS}
    dec = {(n, r, rho): {"fwer": fwer, "power_ratio": ratio} for n in P.NS for r in P.RETURNS for rho in P.RHOS}
    o = {(n, r): {"n_oos": 10, "oos_rc": oos[0], "oos_spa": oos[1]} for n in P.NS for r in P.RETURNS}
    return nulls, dec, o


def test_calls_on_hand_made_cells():
    assert P.call(*_cells()) == {"H1": True, "H2": True, "H3": True, "oos_cells_ok": 4, "spa_in_diagnostics": "ON"}
    assert P.call(*_cells(fwer=0.064))["spa_in_diagnostics"] == "OFF"
    v = P.call(*_cells(ratio=0.79))
    assert not v["H2"] and v["spa_in_diagnostics"] == "OFF"
    v = P.call(*_cells(oos=(0.8, 0.77)))
    assert not v["H3"] and v["oos_cells_ok"] == 0
    n, d, o = _cells()
    o.pop((1260, "normal"))
    assert not P.call(n, d, o)["H1"]


def test_summaries_on_hand_made_rows():
    rows = [{"seed": 1, "rc_true": 2, "spa_true": 3, "rc_false": 0, "spa_false": 0, "spa_trimmed": 5,
             "oos_rc": 1.0, "oos_spa": 0.9,
             "rho0.5_rc": {"true": 1, "false": 0, "decoys_trimmed": 0, "mirrors_trimmed": 0},
             "rho0.5_spa": {"true": 2, "false": 1, "decoys_trimmed": 1, "mirrors_trimmed": 6}},
            {"seed": 2, "rc_true": 0, "spa_true": 0, "rc_false": 0, "spa_false": 1, "spa_trimmed": 1}]
    d = P.summarize_decoy(rows[:1], 0.5)
    assert d["power_ratio"] == 1.0 and d["rc_power_ratio"] == 0.5 and d["fwer"] == 1.0 and d["mirrors_trimmed"] == 6
    nl = P.summarize_null(rows)
    assert nl["fwer"] == 0.5 and nl["rc_fwer"] == 0.0 and nl["mean_trimmed"] == 3.0
    o = P.summarize_oos(rows)
    assert o["n_oos"] == 1 and np.isclose(o["oos_spa"] - o["oos_rc"], -0.1)
