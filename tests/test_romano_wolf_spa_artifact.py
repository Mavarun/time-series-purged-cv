"""Slice 18's committed artifact: the calls recompute, the readings hold, one seed reproduces."""

import json
from pathlib import Path

from purged_cv import romano_wolf_spa as P

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_spa.json").read_text())
NULL = {(c["n"], c["returns"]): c for c in A["null_cells"]}
DEC = {(c["n"], c["returns"], c["rho"]): c for c in A["decoy_cells"]}
OOS = {(c["n"], c["returns"]): c for c in A["oos_cells"]}


def test_shape_and_calls():
    assert A["n_seeds"] == 300 and A["seed_start"] == 12900 and (len(NULL), len(DEC), len(OOS)) == (4, 8, 4)
    assert A["expectation"] == P.EXPECTATION
    assert P.call(NULL, DEC, OOS) == A["call"] == {"H1": True, "H2": True, "H3": True, "oos_cells_ok": 4,
                                                   "spa_in_diagnostics": "ON"}


def test_h1_fwer_and_its_small_cost():
    allc = [*NULL.values(), *DEC.values()]
    assert max(c["fwer"] for c in allc) <= 10 / 300 + 1e-12  # worst cell: 1260 GARCH-t null, 10 of 300 seeds
    # SPA can only add rejections on the same seed, so its FWER is never below rc's; it adds at most 2 seeds per cell
    assert all(c["rc_fwer"] <= c["fwer"] <= c["rc_fwer"] + 2 / 300 + 1e-12 for c in allc)


def test_h2_power_back_and_slice17_replicates():
    assert all(c["power_ratio"] >= P.POWER_RATIO for c in DEC.values())
    assert min(round(c["power_ratio"], 3) for c in DEC.values()) == 0.846  # 1260 normal rho 0.5
    # without SPA the slice 17 failure replicates on these fresh seeds: rc's ratio is below 0.8 at 1260 rho 0.5
    bad = sorted(k for k, c in DEC.items() if c["rc_power_ratio"] < P.POWER_RATIO)
    assert bad == [(1260, "garch", 0.5), (1260, "normal", 0.5)]
    for c in DEC.values():
        assert c["spa_dec_true"] > c["rc_dec_true"] and c["base_spa_true"] > c["base_rc_true"]
        assert c["decoys_trimmed"] < 1.0 < c["mirrors_trimmed"]  # the gain comes from the mirrors


def test_h3_oos_books_level():
    for c in OOS.values():
        assert c["n_oos"] >= 89 and abs(c["oos_spa"] - c["oos_rc"]) < 0.011


def test_one_seed_matches_the_false_seed_list():
    seed = A["false_seeds"]["2520-normal-phi0.0"][0]
    r = P.one_seed(2520, "normal", 0.0, seed)
    assert r["spa_false"] > 0
