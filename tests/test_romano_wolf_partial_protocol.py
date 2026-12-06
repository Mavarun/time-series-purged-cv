"""Slice 17's frozen protocol: fresh seeds, the partial-decoy construction and the calls."""

import numpy as np
import pytest

from purged_cv import romano_wolf_calibration as S15
from purged_cv import romano_wolf_decoys as S16
from purged_cv import romano_wolf_partial as P


def test_frozen_and_fresh():
    assert P.SEEDS == tuple(range(12600, 12900)) and P.DEV_SEEDS == tuple(range(13920, 13940))
    used = set(S15.SEEDS) | set(S16.SEEDS) | set(S16.DEV_SEEDS)
    assert not set(P.SEEDS) & used and not set(P.DEV_SEEDS) & used and not set(P.SEEDS) & set(P.DEV_SEEDS)
    assert (P.PHI, P.RHOS, P.MARGIN_SE, P.POWER_RATIO) == (0.1, (0.5, 0.9), 3.0, 0.8)
    assert max(P.SEEDS) + P.INDEPENDENT_OFFSET != P.TRUTH_SEED
    assert "2 of 20" in P.EXPECTATION


def test_truth_moments_match_slice16_shifts():
    for ret in P.RETURNS:
        idx, mu, se = P.truth_moments(ret)
        sh = S16.decoy_shifts(ret)
        assert list(idx) == [j for j, _ in sh]
        np.testing.assert_allclose(mu + 3.0 * se, [c for _, c in sh])


def test_rho_one_is_slice16_decoy_and_rho_zero_ignores_the_real_rule():
    _, _, M = S15._net("normal", 0.1, 1260, 1)
    _, _, M2 = S15._net("normal", 0.1, 1260, 1 + P.INDEPENDENT_OFFSET)
    X16, _ = S16.with_decoys(M, "normal")
    np.testing.assert_allclose(P.partial_decoys(M, M2, "normal", 1.0), X16[:, 40:])
    np.testing.assert_allclose(P.partial_decoys(M, M2, "normal", 0.0), P.partial_decoys(M * 0 + 7, M2, "normal", 0.0))


def test_correlation_and_truth_mask():
    # On normal returns the realised correlation is about rho. Under GARCH-t the two draws have different
    # realised variances, so on one seed the correlation can sit well above rho (0.64 at rho 0.5 here);
    # the post-hoc reports the realised spread.
    for ret, tol in (("normal", 0.05), ("garch", 0.2)):
        _, _, M = S15._net(ret, 0.1, 2520, 3)
        _, _, M2 = S15._net(ret, 0.1, 2520, 3 + P.INDEPENDENT_OFFSET)
        idx, _, _ = P.truth_moments(ret)
        for rho in P.RHOS:
            X, truth = P.with_partial_decoys(M, M2, ret, rho)
            assert X.shape == (M.shape[0], 60) and truth.sum() == 20 and not truth[40:].any()
            c = np.corrcoef(X[:, 40], M[:, idx[0]])[0, 1]
            assert abs(c - rho) < tol and c < 1.0


def test_bad_inputs():
    _, _, M = S15._net("normal", 0.1, 1260, 1)
    with pytest.raises(ValueError):
        P.partial_decoys(M, M, "normal", 1.5)
    with pytest.raises(ValueError):
        P.partial_decoys(M, M[:-1], "normal", 0.5)


def test_calls_on_hand_made_cells():
    ok = {"fwer": 0.05, "power_ratio": 0.9}
    cells = {(n, r, h): dict(ok) for n in P.NS for r in P.RETURNS for h in P.RHOS}
    assert P.call(cells) == {"H1": True, "H2": True, "rw_in_diagnostics": "ON"}
    cells[(2520, "garch", 0.5)]["fwer"] = 0.07
    assert P.call(cells)["rw_in_diagnostics"] == "OFF"
    cells[(2520, "garch", 0.5)] = {"fwer": 0.05, "power_ratio": 0.7}
    v = P.call(cells)
    assert v["H1"] and not v["H2"] and v["rw_in_diagnostics"] == "ON"


def test_one_seed_is_deterministic_and_consistent():
    a, b = P.one_seed(1260, "normal", 13920), P.one_seed(1260, "normal", 13920)
    assert a == b
    for rho in P.RHOS:
        r = a[f"rho{rho}"]
        assert r["false"] == r["false_decoys"] + r["false_mirrors"]
