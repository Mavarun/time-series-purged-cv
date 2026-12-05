"""Every number in the README's slice 15 section comes from the committed artifact."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
A = json.loads((ROOT / "artifacts" / "romano_wolf_calibration.json").read_text())
C = {(c["n"], c["returns"], c["phi"]): c for c in A["cells"]}
SEC = README[README.index("## Slice 15 (2026-11-30)"): README.index("## Slice 16 (2026-12-05)")]
L = {"normal": "normal", "garch": "GARCH-t"}
EDGE = [c for k, c in C.items() if k[2] == 0.1]
NULL = [c for k, c in C.items() if k[2] == 0.0]


def test_order():
    assert README.index("## Slice 14 (2026-11-24)") < README.index("## Slice 15 (2026-11-30)") < README.index("## How to run")


def test_table():
    for (n, r, phi), c in C.items():
        row = (f"| {L[r]} | {n} | {phi} | {c['rw_fwer']:.3f} | {c['rw_mean_true']:.2f} | {c['rc_power']:.3f} | "
               f"{c['n_oos']} | {c['oos_rw']:.3f} | {c['oos_rc']:.3f} | {c['oos_diff_se']:.3f} |")
        assert row in SEC


def test_prose():
    lo, hi = min(c["rw_fwer"] for c in NULL), max(c["rw_fwer"] for c in NULL)
    assert f"{100 * lo:.1f}-{100 * hi:.1f}%" in SEC
    ratios = [c["rw_mean_true"] / c["rc_power"] for c in EDGE]
    assert f"{min(ratios):.1f}-{max(ratios):.1f}x" in SEC and f"{min(ratios):.1f}-{max(ratios):.1f}x" in README.split("## Slice 2")[1]
    diffs = [c["oos_rw"] - c["oos_rc"] for c in EDGE]
    assert f"+{min(diffs):.3f} to +{max(diffs):.3f}" in SEC
    zs = [(c["oos_rw"] - c["oos_rc"]) / c["oos_diff_se"] for c in EDGE]
    assert f"{min(zs):.1f}-{max(zs):.1f} s.e." in SEC
    g = C[(1260, "garch", 0.0)]["rw_fwer"]
    assert f"({g:.3f})" in SEC
    assert A["call"]["ship"] and "Shipped ON" in SEC
