"""Slice 16's frozen protocol: fresh seeds, the decoy construction and the calls."""

import numpy as np

from purged_cv import romano_wolf_calibration as S15
from purged_cv import romano_wolf_decoys as P


def test_frozen_and_fresh():
    assert P.SEEDS == tuple(range(12300, 12600)) and P.DEV_SEEDS == tuple(range(13900, 13920))
    assert not set(P.SEEDS) & set(S15.SEEDS) and not set(P.SEEDS) & set(P.DEV_SEEDS)
    assert (P.PHI, P.MARGIN_SE, P.POWER_RATIO) == (0.1, 3.0, 0.8)
    assert P.TRUTH_SEED not in P.SEEDS and max(P.SEEDS) < P.TRUTH_SEED


def test_decoys_are_shifted_copies_of_the_true_rules_and_null():
    for ret in P.RETURNS:
        sh = P.decoy_shifts(ret)
        truth = np.array(S15.true_edges(ret, 0.1))
        assert [j for j, _ in sh] == list(np.flatnonzero(truth)) and len(sh) == 20
        _, _, net = S15._net(ret, 0.1, S15.TRUTH_N, S15.TRUTH_SEED)
        for j, c in sh:
            mu, se = net[:, j].mean(), net[:, j].std(ddof=1) / np.sqrt(net.shape[0])
            assert abs((mu - c) / se + 3.0) < 1e-9  # true decoy mean is -3 truth s.e.
            assert -0.01 < (mu - c) / net[:, j].std(ddof=1) < 0  # just below zero per bar


def test_with_decoys_shape_truth_and_correlation():
    _, _, M = S15._net("normal", 0.1, 1260, 1)
    X, truth = P.with_decoys(M, "normal")
    assert X.shape == (M.shape[0], 60) and truth.sum() == 20 and not truth[40:].any()
    j, c = P.decoy_shifts("normal")[0]
    np.testing.assert_allclose(X[:, 40], M[:, j] - c)


def test_calls_on_hand_made_cells():
    ok = {"fwer": 0.05, "power_ratio": 0.9}
    cells = {(n, r): dict(ok) for n in P.NS for r in P.RETURNS}
    assert P.call(cells) == {"H1": True, "H2": True, "rw_in_diagnostics": "ON"}
    cells[(2520, "normal")]["fwer"] = 0.07
    assert P.call(cells)["rw_in_diagnostics"] == "OFF"
    cells[(2520, "normal")] = {"fwer": 0.05, "power_ratio": 0.7}
    v = P.call(cells)
    assert v["H1"] and not v["H2"] and v["rw_in_diagnostics"] == "ON"


def test_one_seed_is_deterministic_and_consistent():
    a, b = P.one_seed(1260, "normal", 13900), P.one_seed(1260, "normal", 13900)
    assert a == b
    assert a["dec_false"] == a["dec_false_decoys"] + a["dec_false_mirrors"]
