"""Slice 17 post-hoc: one seed reproduces and the recorded readings hold."""

import json
from pathlib import Path

from purged_cv import romano_wolf_partial_posthoc as Q

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_partial_posthoc.json").read_text())
CELLS = {(c["n"], c["returns"]): c for c in A["cells"]}


def test_shape():
    assert A["n_posthoc"] == Q.N_POSTHOC == 100 and len(CELLS) == 4
    assert all(c["n_seeds"] == 100 for c in CELLS.values())


def test_realised_correlation_is_rho_on_normal_and_spreads_under_garch():
    for n in (1260, 2520):
        for rho in (0.5, 0.9):
            nm, gm = CELLS[(n, "normal")][f"rho{rho}"], CELLS[(n, "garch")][f"rho{rho}"]
            assert abs(nm["corr_median"] - rho) < 0.02 and nm["corr_p90"] - nm["corr_p10"] < 0.05
            assert gm["corr_p90"] - gm["corr_p10"] > 2 * (nm["corr_p90"] - nm["corr_p10"])


def test_decoys_raise_the_first_step_p_more_at_rho_05():
    for c in CELLS.values():
        a, b = c["rho0.5"], c["rho0.9"]
        assert a["median_p_true_min"] >= b["median_p_true_min"] >= c["median_p_true_min_base"]
        assert a["share_p_up"] >= b["share_p_up"] >= 0.5
    assert round(CELLS[(1260, "normal")]["median_p_true_min_base"], 3) == 0.115
    assert round(CELLS[(1260, "normal")]["rho0.5"]["median_p_true_min"], 3) == 0.180


def test_one_seed_reproduces():
    r = Q.one_seed(1260, "normal", Q.SEEDS[0])
    assert r == Q.one_seed(1260, "normal", Q.SEEDS[0])
    assert r["rho0.5"]["p_true_min"] >= 0 and -1 <= r["rho0.5"]["corr_median"] <= 1
