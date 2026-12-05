"""Slice 16's committed artifact: the calls recompute, the reading holds, one seed reproduces."""

import json
from pathlib import Path

from purged_cv import romano_wolf_decoys as P

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_decoys.json").read_text())
CELLS = {(c["n"], c["returns"]): c for c in A["cells"]}


def test_shape_and_calls():
    assert A["n_seeds"] == 300 and A["seed_start"] == 12300 and len(CELLS) == 4
    assert A["expectation"] == P.EXPECTATION
    assert P.call(CELLS) == A["call"] == {"H1": True, "H2": True, "rw_in_diagnostics": "ON"}


def test_reading():
    # FWER with 20 near-null decoys stays far under the 0.063 cap (and under 5%) in every cell
    assert all(c["fwer"] <= 0.02 for c in CELLS.values())
    # the decoys add at most 1% of false-rejection seeds over the same seeds without them
    assert all(0 <= c["fwer"] - c["base_fwer"] <= 0.01 for c in CELLS.values())
    # and cost at most 5% of the true discoveries
    assert all(c["power_ratio"] >= 0.95 for c in CELLS.values())
    assert all(c["median_min_decoy_p"] > 0.9 for c in CELLS.values())


def test_one_seed_matches_the_false_seed_list():
    seeds = A["false_seeds"]["2520-garch"]
    assert len(seeds) == round(CELLS[(2520, "garch")]["fwer"] * 300)
    r = P.one_seed(2520, "garch", seeds[0])
    assert r["dec_false"] > 0
