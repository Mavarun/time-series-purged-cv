"""Slice 17's committed artifact: the calls recompute, the reading holds, one seed reproduces."""

import json
from pathlib import Path

from purged_cv import romano_wolf_partial as P

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_partial.json").read_text())
CELLS = {(c["n"], c["returns"], c["rho"]): c for c in A["cells"]}


def test_shape_and_calls():
    assert A["n_seeds"] == 300 and A["seed_start"] == 12600 and len(CELLS) == 8
    assert A["expectation"] == P.EXPECTATION
    assert P.call(CELLS) == A["call"] == {"H1": True, "H2": False, "rw_in_diagnostics": "ON"}


def test_h1_reading():
    assert all(c["fwer"] <= 4 / 300 + 1e-12 for c in CELLS.values())  # at most 4 of 300 seeds
    # rho 0.5 never has more false-rejection seeds than rho 0.9, in every (n, returns)
    for n in P.NS:
        for r in P.RETURNS:
            assert CELLS[(n, r, 0.5)]["fwer"] <= CELLS[(n, r, 0.9)]["fwer"]
    assert all(c["median_min_decoy_p"] > 0.9 for c in CELLS.values())


def test_h2_fails_only_at_1260_rho_05():
    bad = sorted(k for k, c in CELLS.items() if c["power_ratio"] < P.POWER_RATIO)
    assert bad == [(1260, "garch", 0.5), (1260, "normal", 0.5)]
    assert round(CELLS[(1260, "garch", 0.5)]["power_ratio"], 3) == 0.768
    for n in P.NS:
        for r in P.RETURNS:
            assert CELLS[(n, r, 0.5)]["power_ratio"] < CELLS[(n, r, 0.9)]["power_ratio"]


def test_one_seed_matches_the_false_seed_list():
    seeds = A["false_seeds"]["1260-normal-rho0.9"]
    assert len(seeds) == round(CELLS[(1260, "normal", 0.9)]["fwer"] * 300)
    r = P.one_seed(1260, "normal", seeds[0])
    assert r["rho0.9"]["false"] > 0
