"""Stationary bootstrap and White's reality check for the best of correlated trials.

The slice-4 max-statistic p-value (``sharpe.max_sharpe_pvalue``) draws the
null Sharpes from ``N(0, C / (T - 1))``: Gaussian sampling error, iid bars.
Real returns cluster in volatility and have fat tails, and rule returns built
from them inherit serial dependence, so the iid-normal Sharpe variance can be
wrong in either direction. White's (2000) reality check replaces the Gaussian
null with a resampling one:

* resample whole rows of the ``T x N`` trial-return matrix with the
  **stationary bootstrap** of Politis & Romano (1994): blocks start at uniform
  random bars and have geometric lengths with mean ``mean_block``, wrapping
  around the end, so serial dependence and the cross-trial correlation are
  both kept and the resampled series is stationary;
* statistic ``V = max_j sqrt(T) * SR_j``; bootstrap draws
  ``V*_b = max_j sqrt(T) * (SR*_bj - SR_j)`` (each trial re-centred on its own
  full-sample Sharpe, i.e. the least-favourable null that every trial has
  zero true Sharpe);
* ``p = (1 + #{V*_b >= V}) / (1 + B)``.

``mean_block`` is fixed a priori (default 10 bars) rather than tuned on the
calibration seeds. Hansen's SPA_c refinement (re-centring very poor trials so
they leave the null max) is available in :func:`romano_wolf_stepdown` as
``spa_trim`` (slice 18; default off). Per-trial bootstrap p-values and Benjamini-Hochberg /
Benjamini-Yekutieli FDR step-ups on them are :func:`bootstrap_marginal_pvalues` and :func:`fdr_stepup`
(slice 19).
"""

from __future__ import annotations

import numpy as np


def stationary_bootstrap_indices(
    n: int, n_boot: int, mean_block: float = 10.0, seed: int | np.random.Generator = 0
) -> np.ndarray:
    """``(n_boot, n)`` row indices of Politis-Romano stationary-bootstrap samples."""
    if n < 1 or n_boot < 1:
        raise ValueError("n and n_boot must be >= 1")
    if mean_block < 1.0:
        raise ValueError("mean_block must be >= 1")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    p = 1.0 / float(mean_block)
    new = rng.random((n_boot, n)) < p
    new[:, 0] = True
    starts = rng.integers(0, n, size=(n_boot, n))
    t = np.arange(n)
    # position of the most recent block start at or before t
    last = np.maximum.accumulate(np.where(new, t, 0), axis=1)
    rows = np.arange(n_boot)[:, None]
    return (starts[rows, last] + (t - last)) % n


def _sharpes(M: np.ndarray) -> np.ndarray:
    """Per-column Sharpe along axis -2 (works on ``(T, N)`` and ``(B, T, N)``)."""
    mu = M.mean(axis=-2)
    sd = M.std(axis=-2, ddof=1)
    return np.divide(mu, sd, out=np.zeros_like(mu), where=sd > 0)


def reality_check_draws(
    trial_returns: np.ndarray,
    n_boot: int = 1000,
    mean_block: float = 10.0,
    seed: int = 0,
    chunk: int = 50,
) -> tuple[float, np.ndarray]:
    """Observed ``max_j sqrt(T) SR_j`` and its re-centred bootstrap null draws."""
    M = np.asarray(trial_returns, dtype=float)
    if M.ndim != 2 or M.shape[0] < 3:
        raise ValueError("trial_returns must be a (T >= 3, N) matrix")
    T = M.shape[0]
    sr = _sharpes(M)
    rng = np.random.default_rng(seed)
    draws = np.empty(int(n_boot))
    for lo in range(0, int(n_boot), chunk):
        b = min(chunk, int(n_boot) - lo)
        idx = stationary_bootstrap_indices(T, b, mean_block, rng)
        draws[lo: lo + b] = np.sqrt(T) * (_sharpes(M[idx]) - sr).max(axis=1)
    return float(np.sqrt(T) * sr.max()), draws


def reality_check_pvalue(
    trial_returns: np.ndarray,
    n_boot: int = 1000,
    mean_block: float = 10.0,
    seed: int = 0,
) -> float:
    """White's reality-check p-value for the best trial's Sharpe (stationary bootstrap)."""
    stat, draws = reality_check_draws(trial_returns, n_boot=n_boot, mean_block=mean_block, seed=seed)
    return float((1 + np.sum(draws >= stat)) / (1 + len(draws)))


def romano_wolf_stepdown(
    trial_returns: np.ndarray,
    n_boot: int = 1000,
    mean_block: float = 10.0,
    seed: int = 0,
    alpha: float = 0.05,
    chunk: int = 50,
    spa_trim: bool = False,
    studentize: bool = False,
) -> dict:
    """Romano-Wolf (2005) stepdown on the same stationary-bootstrap null as the reality check.

    The reality check answers one question: does the *best* trial beat luck? When several
    rules carry a real edge, it cannot say which others do. The stepdown controls the
    family-wise error rate (probability of declaring at least one zero-or-worse Sharpe
    trial positive) across all trials while rejecting more than one:

    * statistics ``t_j = sqrt(T) SR_j`` (one-sided, ``H0_j: SR_j <= 0``);
    * centred bootstrap draws ``D_bj = sqrt(T) (SR*_bj - SR_j)``, identical to
      :func:`reality_check_draws` for the same ``seed`` / ``chunk``;
    * sort trials by ``t`` descending; the adjusted p-value of the ``k``-th is
      ``max_{i <= k} (1 + #{max_{j in A_i} D_bj >= t_(i)}) / (1 + B)`` with
      ``A_i`` the trials ranked ``i..N`` (monotone stepdown).

    The first adjusted p-value equals :func:`reality_check_pvalue` exactly.

    ``spa_trim`` (Hansen 2005 SPA_c; stepwise form of Hsu, Hsu & Kuan 2010): trials with
    ``t_j < -sqrt(2 log log T)`` get ``t_j`` added to their draws, ``D_bj + t_j``, so a clearly
    poor rule no longer widens the bootstrap max. The offsets are <= 0, so on the same draws the
    trimmed stepdown rejects a superset of the plain one. ``t_j`` is the iid Sharpe t (no HAC).

    ``studentize`` (slice 19; default off): divide each trial's statistic and draws by the bootstrap
    standard deviation of its own draws, ``s_j = sd_b(D_bj)``, so ``t_j / s_j`` is compared with
    ``max_j D_bj / s_j`` (Romano & Wolf 2005, studentised, with a block-bootstrap scale). Trimming,
    when on, then uses the studentised statistic. ``t`` in the result is the statistic actually used.

    Returns ``{"t": ..., "p_adj": ..., "rejected": bool mask, "n_rejected": int, "trimmed": bool mask}``.
    """
    M = np.asarray(trial_returns, dtype=float)
    if M.ndim != 2 or M.shape[0] < 3:
        raise ValueError("trial_returns must be a (T >= 3, N) matrix")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    T, N = M.shape
    t, D = centred_draws(M, n_boot=n_boot, mean_block=mean_block, seed=seed, chunk=chunk)
    return stepdown_from_draws(t, D, T, alpha=alpha, spa_trim=spa_trim, studentize=studentize)


def centred_draws(
    trial_returns: np.ndarray, n_boot: int = 1000, mean_block: float = 10.0, seed: int = 0, chunk: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """``t_j = sqrt(T) SR_j`` and the ``(B, N)`` centred draws ``D_bj = sqrt(T) (SR*_bj - SR_j)``."""
    M = np.asarray(trial_returns, dtype=float)
    if M.ndim != 2 or M.shape[0] < 3:
        raise ValueError("trial_returns must be a (T >= 3, N) matrix")
    T, N = M.shape
    sr = _sharpes(M)
    rng = np.random.default_rng(seed)
    D = np.empty((int(n_boot), N))
    for lo in range(0, int(n_boot), chunk):
        b = min(chunk, int(n_boot) - lo)
        idx = stationary_bootstrap_indices(T, b, mean_block, rng)
        D[lo: lo + b] = np.sqrt(T) * (_sharpes(M[idx]) - sr)
    return np.sqrt(T) * sr, D


def studentized(t: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(t / s, D / s, s)`` with ``s_j = sd_b(D_bj)``; a zero scale (constant column) is left at 1."""
    s = D.std(axis=0, ddof=1)
    s = np.where(s > 0, s, 1.0)
    return t / s, D / s[None, :], s


def stepdown_from_draws(
    t: np.ndarray, D: np.ndarray, T: int, alpha: float = 0.05, spa_trim: bool = False, studentize: bool = False
) -> dict:
    """The Romano-Wolf stepdown of :func:`romano_wolf_stepdown` on given statistics and centred draws."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    t = np.asarray(t, dtype=float)
    D = np.asarray(D, dtype=float)
    N = t.shape[0]
    if studentize:
        t, D, _ = studentized(t, D)
    trimmed = np.zeros(N, dtype=bool)
    if spa_trim:
        if T < 16:
            raise ValueError("spa_trim needs T >= 16")
        trimmed = t < -np.sqrt(2.0 * np.log(np.log(T)))
        D = D + np.where(trimmed, t, 0.0)[None, :]
    order = np.argsort(-t, kind="stable")
    # max over the trials ranked i..N, for every i: reverse cumulative max along ranks
    Ds = D[:, order]
    tail_max = np.maximum.accumulate(Ds[:, ::-1], axis=1)[:, ::-1]
    raw = (1 + (tail_max >= t[order][None, :]).sum(axis=0)) / (1 + D.shape[0])
    p_sorted = np.maximum.accumulate(raw)
    p_adj = np.empty(N)
    p_adj[order] = p_sorted
    rejected = p_adj <= alpha
    return {"t": t, "p_adj": p_adj, "rejected": rejected, "n_rejected": int(rejected.sum()), "trimmed": trimmed}


def bootstrap_marginal_pvalues(t: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Per-trial one-sided bootstrap p-values ``(1 + #{D_bj >= t_j}) / (1 + B)`` (slice 19)."""
    t = np.asarray(t, dtype=float)
    D = np.asarray(D, dtype=float)
    return (1 + (D >= t[None, :]).sum(axis=0)) / (1 + D.shape[0])


def fdr_stepup(pvalues: np.ndarray, q: float = 0.05, method: str = "bh") -> np.ndarray:
    """Benjamini-Hochberg (``"bh"``) or Benjamini-Yekutieli (``"by"``) step-up; returns the rejection mask.

    BH rejects the ``k`` smallest p-values for the largest ``k`` with ``p_(k) <= k q / m``; BY replaces
    ``q`` by ``q / sum_{i <= m} 1/i`` and is valid under any dependence.
    """
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1:
        raise ValueError("pvalues must be 1-d")
    if not 0.0 < q < 1.0:
        raise ValueError("q must be in (0, 1)")
    if method not in ("bh", "by"):
        raise ValueError("method must be 'bh' or 'by'")
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    qq = q / np.sum(1.0 / np.arange(1, m + 1)) if method == "by" else q
    order = np.argsort(p, kind="stable")
    ok = p[order] <= qq * np.arange(1, m + 1) / m
    rej = np.zeros(m, dtype=bool)
    if ok.any():
        k = int(np.flatnonzero(ok).max())
        rej[order[: k + 1]] = True
    return rej
