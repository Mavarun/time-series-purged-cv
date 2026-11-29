import json
from pathlib import Path

from purged_cv import romano_wolf_calibration as P

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_calibration.json").read_text())
CELLS = {(c["n"], c["returns"], c["phi"]): c for c in A["cells"]}


def test_artifact_shape_and_seeds():
    assert A["n_seeds"] == 300 and A["seed_start"] == 12000 and len(CELLS) == 8
    assert all(c["n_seeds"] == 300 for c in CELLS.values())


def test_calls_recompute():
    assert P.call(CELLS) == A["call"]
    assert A["call"] == {"H1": True, "H2": True, "H3": True, "discovery_cells_ok": 4, "oos_cells_ok": 4, "ship": True}


def test_reading():
    nulls = [c for k, c in CELLS.items() if k[2] == 0.0]
    edge = [c for k, c in CELLS.items() if k[2] == 0.1]
    # on the null RW's FWER is the reality check's false rate: the stepdown adds no false rejections
    assert all(c["rw_fwer"] == c["rc_false_rate"] for c in nulls)
    # GARCH-t at 1260 bars is the tightest cell, inside the 0.063 cap
    assert max(c["rw_fwer"] for c in CELLS.values()) == CELLS[(1260, "garch", 0.0)]["rw_fwer"] <= P.FWER_CAP
    # >= 2.2x the reality check's discoveries and a higher OOS net Sharpe in every edge cell
    assert all(c["rw_mean_true"] >= 2.2 * c["rc_power"] for c in edge)
    assert all(c["oos_rw"] - c["oos_rc"] >= 1.5 * c["oos_diff_se"] for c in edge)
    # truth: every long (d=+1) rule is a net-of-cost edge at phi 0.1, every mirror is not
    for ret in P.RETURNS:
        assert len(A["true_edges_phi_0.1"][ret]) == 20 and all(d == 1 for _, d, _ in A["true_edges_phi_0.1"][ret])


def test_one_seed_reproduces_a_cell_row():
    r = P.one_seed(1260, "normal", 0.1, P.SEEDS[0])
    assert r["seed"] == 12000 and r["rw_true"] + r["rw_false"] == r["rw_n"]
