"""Slice 19 protocol: a studentised stepdown and FDR step-ups against trimmed Romano-Wolf (frozen 2026-12-09).

Slice 18 shipped SPA_c trimming ON (FWER 0.000-0.033 in 16 cells; trimmed-with-decoys power 0.854-0.989x
plain-without). Its weakness: against its own no-decoy power the trimmed stepdown still loses 12.8-27.0%
to 20 near-null decoys, and near-null rules are not poor, so no trimming can remove them. Its next step:
"a studentised statistic or an FDR procedure is the next comparison". Both are tested here, on the same
bootstrap draws as the shipped trimmed stepdown, so every comparison is paired.

Arms (all from one set of centred draws ``D_bj = sqrt(T) (SR*_bj - SR_j)`` per seed and cell):

* **RW-trim** (shipped, the baseline): slice 18's trimmed stepdown on ``t_j = sqrt(T) SR_j``.
* **RW-stud** (candidate A): the same stepdown and trimming on *studentised* statistics. Each trial's
  statistic and draws are divided by the bootstrap standard deviation of its own draws,
  ``s_j = sd_b(D_bj)``: ``t_j / s_j`` against ``max_j D_bj / s_j``. This is Romano & Wolf's (2005)
  studentised form with a bootstrap (block-dependence-aware) scale instead of a HAC formula; the
  trimming threshold ``-sqrt(2 log log T)`` is applied to ``t_j / s_j``, so trimming also becomes
  dependence-aware (slice 18's named limit: iid t).
* **BH** (candidate B): Benjamini-Hochberg (1995) step-up at q = 0.05 on per-trial bootstrap p-values
  ``p_j = (1 + #{D_bj >= t_j}) / (1 + B)``. BH controls the false discovery *rate* under independence or
  positive regression dependence; the 40-rule family holds short mirrors of long rules (negatively
  dependent), so PRDS is not guaranteed - a named risk.
* **BY** (report only): Benjamini-Yekutieli (2001), valid under any dependence, expected conservative.

Grid: slice 18's exactly - 4 (n, returns) cells x {phi 0.1 without decoys, decoys rho 0.5, decoys rho 0.9,
phi 0 all null} = 16 cells; B 500, mean block 10, alpha / q 0.05, 2 bps. Fresh seeds 13200-13499
(slices 15-18 used 12000-13199; dev seeds 13900-13939). No dev run.

Pre-stated calls:

1. **G1 (RW-stud FWER):** <= 0.063 in all 16 cells.
2. **G2 (RW-stud power):** RW-stud mean true discoveries >= 1.05x RW-trim in at least 6 of the 8 decoy
   cells, and >= 0.95x RW-trim in all 12 phi 0.1 cells (with and without decoys).
   **Decision A:** ``run_selection_diagnostics`` switches its stepdown to the studentised form iff G1 and
   G2 both pass; otherwise ``studentize`` stays an opt-in argument (OFF).
3. **F1 (BH FDR):** BH's FDR (mean false-discovery proportion, 0 when nothing is rejected) <= 0.063 in all
   16 cells.
4. **F2 (BH power):** BH mean true discoveries >= 1.10x RW-trim in at least 6 of the 8 decoy cells.
   **Decision B:** ``run_selection_diagnostics`` gains a reported ``bh_selected`` list *next to* RW (it
   never replaces the FWER-controlling list) iff F1 and F2 both pass; otherwise BH stays a function only.
5. **Reported, no call:** each arm's FWER, FDR and mean true discoveries per cell; BY throughout; the
   mean number of trials trimmed under each statistic.

Expectation written before any seed is run: the 40 rules trade one asset, so their bootstrap scales are
close and studentising changes the ranking little - G1 passes, G2 fails (gains of a few per cent at
most), A stays OFF. BH: FDR is at or under q here because the few rejections are mostly true (F1
passes), and with ~1-3 true discoveries BH behaves like a step-up Holm on bootstrap marginals, which is
weaker than a joint max-statistic stepdown for correlated rules - F2 fails, B stays OFF. BY is expected
below RW-trim everywhere.
"""

from __future__ import annotations

from purged_cv.romano_wolf_calibration import FWER_CAP, NS, RETURNS

RHOS = (0.5, 0.9)
SEEDS = tuple(range(13200, 13500))
KEYS = ("base", "rho0.5", "rho0.9", "phi0")
FDR_Q = 0.05
FDR_CAP = FWER_CAP  # 0.063, the same Monte Carlo allowance as every earlier FWER call
STUD_GAIN = 1.05
STUD_FLOOR = 0.95
BH_GAIN = 1.10
CELLS_NEEDED = 6
ARMS = ("trim", "stud", "bh", "by")
EXPECTATION = (
    "No dev run. G1 passes; G2 fails (one-asset rules have similar bootstrap scales, so studentising moves "
    "power a few per cent at most) - studentize OFF. F1 passes (few rejections, mostly true); F2 fails (BH on "
    "bootstrap marginals is weaker than a joint max-statistic stepdown for correlated rules) - bh_selected "
    "OFF. BY below RW-trim everywhere."
)


def call(cells: dict) -> dict:
    """``cells`` maps (n, returns, key) -> {arm: {"fwer", "fdr", "mean_true"}} for all 16 cells."""
    need = {(n, r, k) for n in NS for r in RETURNS for k in KEYS}
    complete = set(cells) == need
    decoy = [c for c in need if c[2] in ("rho0.5", "rho0.9")]
    phi01 = [c for c in need if c[2] != "phi0"]

    def ratio(c, arm):
        b = cells[c]["trim"]["mean_true"]
        return cells[c][arm]["mean_true"] / b if b > 0 else float("nan")

    g1 = complete and all(cells[c]["stud"]["fwer"] <= FWER_CAP for c in need)
    g2 = complete and (sum(ratio(c, "stud") >= STUD_GAIN for c in decoy) >= CELLS_NEEDED
                       and all(ratio(c, "stud") >= STUD_FLOOR for c in phi01))
    f1 = complete and all(cells[c]["bh"]["fdr"] <= FDR_CAP for c in need)
    f2 = complete and sum(ratio(c, "bh") >= BH_GAIN for c in decoy) >= CELLS_NEEDED
    return {"G1": bool(g1), "G2": bool(g2), "F1": bool(f1), "F2": bool(f2),
            "studentize_in_diagnostics": "ON" if (g1 and g2) else "OFF",
            "bh_in_diagnostics": "ON" if (f1 and f2) else "OFF"}
