"""Every number in the README's slice 18 section comes from the committed artifact."""

import json
from pathlib import Path

from purged_cv.bootstrap import spa_threshold

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
A = json.loads((ROOT / "artifacts" / "romano_wolf_spa.json").read_text())
D = {(c["n"], c["returns"], c["rho"]): c for c in A["decoy_cells"]}
N = {(c["n"], c["returns"]): c for c in A["null_cells"]}
O = {(c["n"], c["returns"]): c for c in A["oos_cells"]}
SEC = README[README.index("## Slice 18 (2026-12-08)"): README.index("## How to run")]
FLAT = " ".join(SEC.split())
L = {"normal": "normal", "garch": "GARCH-t"}


def test_order_run_line_and_references():
    assert README.index("## Slice 17 (2026-12-06)") < README.index("## Slice 18 (2026-12-08)") < README.index("## How to run")
    assert "python scripts/run_romano_wolf_spa.py" in README and "Hansen, P. R. (2005)" in README
    assert f"({spa_threshold(1260):.2f} at 1260 bars, {spa_threshold(2520):.2f} at 2520)" in FLAT


def test_table_null_and_oos_lines():
    for (n, ret, rho), c in D.items():
        row = (f"| {L[ret]} | {n} | {rho} | {c['fwer']:.3f} | {c['rc_fwer']:.3f} | {c['base_rc_true']:.2f} / "
               f"{c['rc_dec_true']:.2f} / {c['spa_dec_true']:.2f} | {c['rc_power_ratio']:.3f} | {c['power_ratio']:.3f} | "
               f"{c['mirrors_trimmed']:.1f} / {c['decoys_trimmed']:.2f} |")
        assert row in SEC, row
    for (n, ret), c in N.items():
        assert f"{L[ret]} {n} {c['fwer']:.3f} (rc {c['rc_fwer']:.3f})" in FLAT
    for (n, ret), c in O.items():
        assert f"{L[ret]} {n}: {c['oos_rc']:.3f} vs {c['oos_spa']:.3f} ({c['n_oos']} seeds)" in FLAT


def test_prose():
    assert A["call"]["spa_in_diagnostics"] == "ON"
    allc = [*D.values(), *N.values()]
    f = [c["fwer"] for c in allc]
    assert f"SPA FWER is {min(f):.3f}-{max(f):.3f} across all 12 cells" in FLAT
    assert max(c["fwer"] - c["rc_fwer"] for c in allc) * 300 == __import__("pytest").approx(2)
    pr = [c["power_ratio"] for c in D.values()]
    assert f"SPA keeps {min(pr):.3f}-{max(pr):.3f} of rc's no-decoy discoveries" in FLAT
    assert f"wins most of that back ({min(pr):.3f}-{max(pr):.3f} of the no-decoy discoveries) at FWER {min(f):.3f}-{max(f):.3f}" in " ".join(README.split())
    assert (f"(rc ratio {D[(1260, 'normal', 0.5)]['rc_power_ratio']:.3f} normal and "
            f"{D[(1260, 'garch', 0.5)]['rc_power_ratio']:.3f} GARCH-t at 1260 rho 0.5)") in FLAT
    assert f"from {D[(1260, 'normal', 0.5)]['rc_power_ratio']:.3f} to {D[(1260, 'normal', 0.5)]['power_ratio']:.3f}" in FLAT
    m = [c["mirrors_trimmed"] for c in D.values()]
    assert f"({min(m):.1f}-{max(m):.1f} trimmed per seed)" in FLAT and all(c["decoys_trimmed"] < 1 for c in D.values())
    g = [c["base_spa_true"] / c["base_rc_true"] - 1 for c in D.values()]
    assert f"about {round(100 * min(g))}-{round(100 * max(g))}% more true rules" in FLAT
    own = [1 - c["spa_dec_true"] / c["base_spa_true"] for c in D.values()]
    assert f"cost SPA {round(100 * min(own))}-{round(100 * max(own))}% of its *own*" in FLAT
    higher = sum(c["fwer"] > c["rc_fwer"] + 1e-12 for c in allc)
    assert f"higher than rc's in {higher} of 12 cells (at most +{max(c['fwer'] - c['rc_fwer'] for c in allc):.3f})" in FLAT
    assert max(abs(c["oos_spa"] - c["oos_rc"]) for c in O.values()) <= 0.0105
