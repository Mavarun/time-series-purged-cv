"""Every number in the README's slice 18 section comes from the committed artifact."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
A = json.loads((ROOT / "artifacts" / "romano_wolf_spa.json").read_text())
C = {(c["n"], c["returns"]): c for c in A["cells"]}
SEC = README[README.index("## Slice 18 (2026-12-08)"): README.index("## Slice 19 (2026-12-09)")]
FLAT = " ".join(SEC.split())
L = {"normal": "normal", "garch": "GARCH-t"}
ARMS = {"base": "phi 0.1, no decoys", "rho0.5": "decoys rho 0.5", "rho0.9": "decoys rho 0.9", "phi0": "phi 0 (all null)"}


def _rng(xs, fmt="{:.3f}"):
    return f"{fmt.format(min(xs))}-{fmt.format(max(xs))}"


def test_order_run_line_layout_and_references():
    assert README.index("## Slice 17 (2026-12-06)") < README.index("## Slice 18 (2026-12-08)") < README.index("## How to run")
    assert "python scripts/run_romano_wolf_spa.py" in README and "romano_wolf_spa.py # slice 18" in README
    assert "Hansen, P. R. (2005)" in README and "Hsu, P.-H., Hsu, Y.-C., Kuan, C.-M. (2010)" in README


def test_tables():
    for (n, ret), c in C.items():
        for k, lab in ARMS.items():
            p, t = c[f"{k}_plain"], c[f"{k}_spa"]
            row = (f"| {L[ret]} | {n} | {lab} | {p['fwer']:.3f} | {t['fwer']:.3f} | {p['mean_true']:.2f} | "
                   f"{t['mean_true']:.2f} | {t['mean_trimmed']:.2f} |")
            assert row in SEC, row
        for rho in (0.5, 0.9):
            row = f"| {L[ret]} | {n} | {rho} | {c[f'ratio_rho{rho}_plain']:.3f} | {c[f'ratio_rho{rho}_spa']:.3f} |"
            assert row in SEC, row


def test_prose():
    assert A["call"] == {"H1": True, "H2": True, "spa_trim_in_diagnostics": "ON"}
    f = [c[f"{k}_spa"]["fwer"] for c in C.values() for k in ARMS]
    assert f"Trimmed FWER is {_rng(f)} in all 16 cells" in FLAT
    assert f"GARCH-t 1260 phi 0, {round(C[(1260, 'garch')]['phi0_spa']['fwer'] * 300)} of 300 seeds" in FLAT
    spa = [c[f"ratio_rho{r}_spa"] for c in C.values() for r in (0.5, 0.9)]
    plain = [c[f"ratio_rho{r}_plain"] for c in C.values() for r in (0.5, 0.9)]
    assert f"trimmed-with-decoys ratio is {_rng(spa)} in all 8 cells" in FLAT
    assert f"plain stepdown repeats slice 17's shortfall: {_rng(plain)}" in FLAT
    assert (f"(normal {C[(1260, 'normal')]['ratio_rho0.5_plain']:.3f}, "
            f"GARCH-t {C[(1260, 'garch')]['ratio_rho0.5_plain']:.3f})") in FLAT
    trim = [c["base_spa"]["mean_trimmed"] for c in C.values()]
    assert f"{_rng(trim, '{:.1f}')} of 40 rules are trimmed per seed" in FLAT
    lift = [100 * (c["base_spa"]["mean_true"] / c["base_plain"]["mean_true"] - 1) for c in C.values()]
    assert f"lifts true discoveries by {_rng(lift, '{:.1f}')}%" in FLAT
    own = [100 * (1 - c[f"rho{r}_spa"]["mean_true"] / c["base_spa"]["mean_true"]) for c in C.values() for r in (0.5, 0.9)]
    assert f"still loses {_rng(own, '{:.1f}')}% to the decoys" in FLAT
    assert f"more than 20% in {sum(x > 20 for x in own)} of 8 cells" in FLAT
    p0s = [c["phi0_spa"]["fwer"] for c in C.values()]
    p0p = [c["phi0_plain"]["fwer"] for c in C.values()]
    assert f"({_rng(p0s)} trimmed vs {_rng(p0p)} plain)" in FLAT
