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
