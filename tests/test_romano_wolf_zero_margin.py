"""Slice 17 sensitivity: decoys at exactly zero; the artifact holds and one seed reproduces."""

import json
from pathlib import Path

from purged_cv import romano_wolf_partial as P

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_zero_margin.json").read_text())
CELLS = {(c["n"], c["returns"], c["rho"]): c for c in A["cells"]}
MAIN = {(c["n"], c["returns"], c["rho"]): c for c in json.loads(
    (Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_partial.json").read_text())["cells"]}


def test_shape():
    assert A["n_seeds"] == 300 and A["rhos"] == [0.5, 0.9, 1.0] and len(CELLS) == 12


def test_fwer_rises_but_stays_under_nominal():
    assert all(c["fwer"] <= 0.05 for c in CELLS.values())
    assert max(c["fwer"] for c in CELLS.values()) == 12 / 300
    for k, c in MAIN.items():
        assert CELLS[k]["fwer"] >= c["fwer"]  # moving the decoys up to zero never lowers FWER


def test_power_cost_is_about_the_margin_free():
    for k, c in MAIN.items():
        assert abs(CELLS[k]["power_ratio"] - c["power_ratio"]) < 0.03


def test_one_seed_reproduces_with_zero_margin():
    r = P.run_zero_margin_job((1260, "normal", P.SEEDS[0]))[1]
    assert set(r) >= {"rho0.5", "rho0.9", "rho1.0"}
    assert r == P.one_seed(1260, "normal", P.SEEDS[0], rhos=P.ZERO_MARGIN_RHOS, margin_se=0.0)
