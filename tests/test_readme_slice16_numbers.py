"""Every number in the README's slice 16 section comes from the committed artifact."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
A = json.loads((ROOT / "artifacts" / "romano_wolf_decoys.json").read_text())
C = {(c["n"], c["returns"]): c for c in A["cells"]}
SEC = README[README.index("## Slice 16 (2026-12-05)"): README.index("## Slice 17 (2026-12-06)")]
FLAT = " ".join(SEC.split())
L = {"normal": "normal", "garch": "GARCH-t"}


def test_order_and_run_line():
    assert README.index("## Slice 15 (2026-11-30)") < README.index("## Slice 16 (2026-12-05)") < README.index("## How to run")
    assert "python scripts/run_romano_wolf_decoys.py" in README


def test_table():
    for (n, ret), c in C.items():
        row = (f"| {L[ret]} | {n} | {c['fwer']:.3f} | {c['decoy_false_rate']:.3f} | {c['mirror_false_rate']:.3f} | "
               f"{c['base_fwer']:.3f} | {c['base_mean_true']:.2f} / {c['dec_mean_true']:.2f} | {c['power_ratio']:.3f} |")
        assert row in SEC, row


def test_prose():
    f = [c["fwer"] for c in C.values()]
    p = [c["power_ratio"] for c in C.values()]
    assert A["call"]["H1"] and A["call"]["H2"] and A["call"]["rw_in_diagnostics"] == "ON"
    assert f"FWER is {min(f):.3f}-{max(f):.3f}" in FLAT
    assert f"add at most {max(c['fwer'] - c['base_fwer'] for c in C.values()):.3f}" in FLAT
    assert f"cost {(1 - min(p)) * 100:.1f}% of the true discoveries at most (power ratio {min(p):.3f}-{max(p):.3f})" in FLAT
    assert f"2520-bar normal came out at {C[(2520, 'normal')]['fwer']:.3f}" in FLAT
    assert all(c["median_min_decoy_p"] > 0.9 for c in C.values()) and "above 0.9 in every cell" in FLAT
