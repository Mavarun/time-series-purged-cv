"""Slice 18's committed artifact: the calls recompute, the reading holds, one false-rejection seed reproduces."""

import json
from pathlib import Path

from purged_cv import romano_wolf_spa as S
from purged_cv.romano_wolf_calibration import FWER_CAP

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_spa.json").read_text())
CELLS = {(c["n"], c["returns"]): c for c in A["cells"]}


def test_shape_and_calls():
    assert A["n_seeds"] == 300 and A["seed_start"] == 12900 and len(CELLS) == 4
    assert A["expectation"] == S.EXPECTATION
    assert S.call(*S.cells_for_call(CELLS)) == A["call"] == {"H1": True, "H2": True, "spa_trim_in_diagnostics": "ON"}


def test_h1_reading():
    f = [c[f"{k}_spa"]["fwer"] for c in CELLS.values() for k in S.KEYS]
    assert len(f) == 16 and max(f) <= FWER_CAP and round(max(f), 3) == 0.033  # GARCH-t 1260 phi 0
    for c in CELLS.values():
        for k in S.KEYS:  # trimming rejects a superset: FWER never falls, and rises by at most 2 seeds of 300
            assert 0 <= c[f"{k}_spa"]["fwer"] - c[f"{k}_plain"]["fwer"] <= 2 / 300 + 1e-12
            assert set(c[f"{k}_plain"]["false_seeds"]) <= set(c[f"{k}_spa"]["false_seeds"])


def test_h2_and_the_expectation_was_wrong():
    r = {(n, ret, rho): c[f"ratio_rho{rho}_spa"] for (n, ret), c in CELLS.items() for rho in S.RHOS}
    assert min(r.values()) >= S.POWER_RATIO and round(min(r.values()), 3) == 0.854  # normal 1260 rho 0.5
    # the plain stepdown on these seeds repeats slice 17's shortfall (2 cells below 0.8x)
    plain = sorted(k for (n, ret), c in CELLS.items() for rho in S.RHOS
                   for k in [(n, ret, rho)] if c[f"ratio_rho{rho}_plain"] < S.POWER_RATIO)
    assert plain == [(1260, "garch", 0.5), (1260, "normal", 0.5)]
    # expectation said 3-5 mirrors and no decoys trimmed; the run trims 6-10 trials, about one of them a decoy
    for c in CELLS.values():
        assert 6 <= c["base_spa"]["mean_trimmed"] <= 10 and c["base_spa"]["mean_trimmed_decoys"] == 0
        assert 0.9 <= c["rho0.5_spa"]["mean_trimmed_decoys"] <= 1.1


def test_decoys_still_cost_the_trimmed_stepdown():
    # against its own no-decoy power the trimmed stepdown still loses >= 20% in 3 cells (a named weakness)
    own = {(n, ret, rho): c[f"rho{rho}_spa"]["mean_true"] / c["base_spa"]["mean_true"]
           for (n, ret), c in CELLS.items() for rho in S.RHOS}
    assert sorted(k for k, v in own.items() if v < S.POWER_RATIO) == [
        (1260, "garch", 0.5), (1260, "normal", 0.5), (2520, "garch", 0.5)]


def test_one_seed_reproduces():
    seeds = CELLS[(1260, "garch")]["phi0_spa"]["false_seeds"]
    assert len(seeds) == round(CELLS[(1260, "garch")]["phi0_spa"]["fwer"] * 300)
    r = S.one_seed(1260, "garch", seeds[0])
    assert r["phi0_spa"]["false"] > 0 and r["phi0_spa"]["trimmed"] >= 0
