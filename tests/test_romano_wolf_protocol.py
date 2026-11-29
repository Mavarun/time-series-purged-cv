from purged_cv import romano_wolf_calibration as P


def test_frozen_grid_and_fresh_seeds():
    assert P.SEEDS == tuple(range(12000, 12300)) and P.NS == (1260, 2520)
    assert P.RETURNS == ("normal", "garch") and P.PHIS == (0.0, 0.1)
    assert max(P.SEEDS) + P.OOS_OFFSET > P.TRUTH_SEED and P.TRUTH_SEED not in P.SEEDS
    assert (P.FWER_CAP, P.DISCOVERY_RATIO, P.CELLS_NEEDED, P.N_BOOT, P.COST_BPS) == (0.063, 1.5, 3, 500, 2.0)


def _cells(fwer, true, power, oos_rw, oos_rc):
    c = {}
    for n in P.NS:
        for r in P.RETURNS:
            c[(n, r, 0.0)] = {"rw_fwer": fwer, "rw_mean_true": 0.0, "rc_power": 0.0, "n_oos": 3, "oos_rw": 0, "oos_rc": 0}
            c[(n, r, 0.1)] = {"rw_fwer": fwer, "rw_mean_true": true, "rc_power": power, "n_oos": 50,
                              "oos_rw": oos_rw, "oos_rc": oos_rc}
    return c


def test_calls_on_hand_made_cells():
    v = P.call(_cells(0.05, 1.2, 0.6, 0.5, 0.4))
    assert v["H1"] and v["H2"] and v["H3"] and v["ship"]
    v = P.call(_cells(0.07, 1.2, 0.6, 0.5, 0.4))
    assert not v["H1"] and not v["ship"]
    v = P.call(_cells(0.05, 0.8, 0.6, 0.5, 0.4))
    assert not v["H2"] and v["discovery_cells_ok"] == 0
    v = P.call(_cells(0.05, 1.2, 0.6, 0.3, 0.4))
    assert not v["H3"] and not v["ship"]


def test_null_truth_is_empty_and_one_seed_deterministic():
    assert not any(P.true_edges("normal", 0.0))
    a, b = P.one_seed(1260, "normal", 0.0, 1), P.one_seed(1260, "normal", 0.0, 1)
    assert a == b and a["rw_true"] == 0 and a["rw_false"] == a["rw_n"]
