"""Every number in the README's slice 17 section comes from the committed artifacts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
A = json.loads((ROOT / "artifacts" / "romano_wolf_partial.json").read_text())
Q = json.loads((ROOT / "artifacts" / "romano_wolf_partial_posthoc.json").read_text())
Z = json.loads((ROOT / "artifacts" / "romano_wolf_zero_margin.json").read_text())
C = {(c["n"], c["returns"], c["rho"]): c for c in A["cells"]}
QC = {(c["n"], c["returns"]): c for c in Q["cells"]}
ZC = {(c["n"], c["returns"], c["rho"]): c for c in Z["cells"]}
SEC = README[README.index("## Slice 17 (2026-12-06)"): README.index("## Slice 18 (2026-12-08)")]
FLAT = " ".join(SEC.split())
L = {"normal": "normal", "garch": "GARCH-t"}


def test_order_and_run_lines():
    assert README.index("## Slice 16 (2026-12-05)") < README.index("## Slice 17 (2026-12-06)") < README.index("## Slice 18 (2026-12-08)")
    for s in ("run_romano_wolf_partial.py", "run_romano_wolf_partial_posthoc.py", "run_romano_wolf_zero_margin.py"):
        assert f"python scripts/{s}" in README


def test_table():
    for (n, ret, rho), c in C.items():
        row = (f"| {L[ret]} | {n} | {rho} | {c['fwer']:.3f} | {c['decoy_false_rate']:.3f} | {c['mirror_false_rate']:.3f} | "
               f"{c['base_fwer']:.3f} | {c['base_mean_true']:.2f} / {c['dec_mean_true']:.2f} | {c['power_ratio']:.3f} |")
        assert row in SEC, row


def test_prose():
    f = [c["fwer"] for c in C.values()]
    assert A["call"] == {"H1": True, "H2": False, "rw_in_diagnostics": "ON"}
    assert f"FWER is {min(f):.3f}-{max(f):.3f} in all 8 cells" in FLAT
    bad = {k: c["power_ratio"] for k, c in C.items() if c["power_ratio"] < 0.8}
    assert f"(normal {bad[(1260, 'normal', 0.5)]:.3f}, GARCH-t {bad[(1260, 'garch', 0.5)]:.3f})" in FLAT
    rest = [c["power_ratio"] for k, c in C.items() if k not in bad]
    assert f"elsewhere the ratio is {min(rest):.3f}-{max(rest):.3f}" in FLAT
    assert f"cost {100 * (1 - max(bad.values())):.1f}-{100 * (1 - min(bad.values())):.1f}% of the true" in FLAT


def test_posthoc_and_sensitivity_prose():
    q = QC[(1260, "normal")]
    assert (f"its median goes {q['median_p_true_min_base']:.3f} -> {q['rho0.5']['median_p_true_min']:.3f} at rho 0.5 "
            f"and -> {q['rho0.9']['median_p_true_min']:.3f} at rho 0.9") in FLAT
    ups = [c[f"rho{r}"]["share_p_up"] for c in QC.values() for r in (0.5, 0.9)]
    assert f"rises on {round(100 * min(ups))}-{round(100 * max(ups))}% of seeds" in FLAT
    g = QC[(1260, "garch")]["rho0.5"]
    assert f"(rho 0.5: {g['corr_p10']:.2f}-{g['corr_p90']:.2f} at 1260 bars)" in FLAT
    zf = [c["fwer"] for c in ZC.values()]
    assert f"FWER rises to {min(zf):.3f}-{max(zf):.3f} and stays under 5%" in FLAT
    assert round(ZC[(2520, "normal", 0.9)]["fwer"] * 300) == 12 and "2520 normal at rho 0.9, 12 of 300 seeds" in FLAT
