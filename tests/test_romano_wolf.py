import numpy as np
import pytest

from purged_cv.bootstrap import reality_check_pvalue, romano_wolf_stepdown


def _panel(T=1000, N=8, k_edge=0, mu=0.0, seed=0, rho=0.0):
    rng = np.random.default_rng(seed)
    common = rng.normal(size=(T, 1))
    M = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.normal(size=(T, N))
    M[:, :k_edge] += mu
    return M * 0.01


def test_first_step_equals_reality_check():
    M = _panel(k_edge=2, mu=0.08, seed=3)
    rw = romano_wolf_stepdown(M, n_boot=300, seed=7)
    assert rw["p_adj"].min() == pytest.approx(reality_check_pvalue(M, n_boot=300, seed=7))


def test_adjusted_pvalues_monotone_in_t():
    M = _panel(k_edge=3, mu=0.06, seed=1)
    rw = romano_wolf_stepdown(M, n_boot=300, seed=0)
    order = np.argsort(-rw["t"])
    assert np.all(np.diff(rw["p_adj"][order]) >= 0)


def test_finds_several_strong_edges_and_not_the_nulls():
    M = _panel(T=2000, N=10, k_edge=4, mu=0.15, seed=2, rho=0.3)
    rw = romano_wolf_stepdown(M, n_boot=400, seed=0)
    assert rw["rejected"][:4].all()
    assert not rw["rejected"][4:].any()
    assert rw["n_rejected"] == 4


def test_pure_null_rarely_rejects():
    hits = sum(romano_wolf_stepdown(_panel(T=500, N=10, seed=s), n_boot=200, seed=s)["n_rejected"] > 0
               for s in range(40))
    assert hits <= 6  # FWER 5% -> expect ~2 of 40


def test_bad_input():
    with pytest.raises(ValueError):
        romano_wolf_stepdown(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        romano_wolf_stepdown(_panel(), alpha=1.5)


def test_selection_diagnostics_report_rw_discoveries():
    from purged_cv.selection import run_selection_diagnostics

    edge = run_selection_diagnostics(n=2520, phi=0.1, cost_bps=2.0, seed=12000)
    assert edge.rw_n_rejected == len(edge.rw_rejected_trials) >= 1
    assert all(d == 1 for _, d, _ in edge.rw_rejected_trials)  # only long momentum rules carry the edge
    assert edge.to_dict()["rw_rejected_trials"][0][1] == 1
    null = run_selection_diagnostics(n=1260, phi=0.0, cost_bps=2.0, seed=0)
    assert null.rw_n_rejected == len(null.rw_rejected_trials)


# --- slice 18: SPA-style re-centring (recentre="spa") ---------------------------------------------------------


def test_spa_threshold_values_and_bad_input():
    from purged_cv.bootstrap import spa_threshold

    assert spa_threshold(1260) == pytest.approx(1.983, abs=1e-3)
    assert spa_threshold(2520) == pytest.approx(2.028, abs=1e-3)
    with pytest.raises(ValueError):
        spa_threshold(10)
    with pytest.raises(ValueError):
        romano_wolf_stepdown(_panel(), recentre="hansen")


def test_spa_default_is_unchanged_and_nothing_trimmed_without_poor_trials():
    M = _panel(k_edge=2, mu=0.05, seed=4)
    rc = romano_wolf_stepdown(M, n_boot=300, seed=1)
    rc2 = romano_wolf_stepdown(M, n_boot=300, seed=1, recentre="rc")
    spa = romano_wolf_stepdown(M, n_boot=300, seed=1, recentre="spa")
    np.testing.assert_array_equal(rc["p_adj"], rc2["p_adj"])
    assert not rc["trimmed"].any()
    if not spa["trimmed"].any():
        np.testing.assert_array_equal(spa["p_adj"], rc["p_adj"])


def test_spa_never_rejects_less_and_trims_only_clearly_poor_trials():
    M = _panel(T=1260, N=12, k_edge=3, mu=0.06, seed=5, rho=0.2)
    M[:, 6:] -= 0.004  # six clearly poor trials (about -5 sample s.e.)
    rc = romano_wolf_stepdown(M, n_boot=400, seed=2)
    spa = romano_wolf_stepdown(M, n_boot=400, seed=2, recentre="spa")
    assert spa["trimmed"][6:].all() and not spa["trimmed"][:6].any()
    assert np.all(spa["p_adj"] <= rc["p_adj"] + 1e-12)
    assert spa["n_rejected"] >= rc["n_rejected"]
    assert not spa["rejected"][3:].any()


def test_spa_recovers_power_lost_to_poor_mirrors():
    # Mirrors of the real rules are clearly negative but widen the least-favourable max; trimming them helps.
    hits_rc = hits_spa = 0
    for s in range(20):
        base = _panel(T=1260, N=6, k_edge=6, mu=0.07, seed=100 + s, rho=0.3)
        M = np.hstack([base, -base - 0.0005])
        hits_rc += romano_wolf_stepdown(M, n_boot=300, seed=s)["n_rejected"]
        hits_spa += romano_wolf_stepdown(M, n_boot=300, seed=s, recentre="spa")["n_rejected"]
    assert hits_spa > hits_rc


def test_spa_pure_null_rarely_rejects():
    hits = sum(romano_wolf_stepdown(_panel(T=500, N=10, seed=s), n_boot=200, seed=s, recentre="spa")["n_rejected"] > 0
               for s in range(40))
    assert hits <= 6


def test_selection_diagnostics_report_spa_discoveries():
    # slice 18 shipped the SPA-trimmed stepdown ON beside the rc counts; it can only add rules on the same seed
    from purged_cv.selection import run_selection_diagnostics

    for phi, seed in ((0.1, 12000), (0.0, 0)):
        d = run_selection_diagnostics(n=2520 if phi else 1260, phi=phi, cost_bps=2.0, seed=seed)
        assert d.spa_n_rejected == len(d.spa_rejected_trials) >= d.rw_n_rejected
        assert set(d.rw_rejected_trials) <= set(d.spa_rejected_trials)
        assert isinstance(d.to_dict()["spa_rejected_trials"], list)
        if phi:
            assert all(dr == 1 for _, dr, _ in d.spa_rejected_trials)
