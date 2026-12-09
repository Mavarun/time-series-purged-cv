"""Every number in the README's slice 19 section comes from the committed artifacts."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
A = json.loads((ROOT / "artifacts" / "romano_wolf_fdr.json").read_text())
PH = json.loads((ROOT / "artifacts" / "romano_wolf_fdr_posthoc.json").read_text())
C = {(c["n"], c["returns"]): c for c in A["cells"]}
SEC = README[README.index("## Slice 19 (2026-12-09)"): README.index("## How to run")]
FLAT = " ".join(SEC.split())
L = {"normal": "normal", "garch": "GARCH-t"}
ARMS = {"base": "phi 0.1, no decoys", "rho0.5": "decoys rho 0.5", "rho0.9": "decoys rho 0.9", "phi0": "phi 0 (all null)"}
DEC = ("rho0.5", "rho0.9")


def _r(c, k, arm):
    return c[k][arm]["mean_true"] / c[k]["trim"]["mean_true"]


def test_order_run_lines_layout_references():
    assert README.index("## Slice 18 (2026-12-08)") < README.index("## Slice 19 (2026-12-09)") < README.index("## How to run")
    assert "python scripts/run_romano_wolf_fdr.py" in README and "python scripts/run_romano_wolf_fdr_posthoc.py" in README
    assert "romano_wolf_fdr.py # slice 19" in README
    assert "Benjamini, Y., Hochberg, Y. (1995)" in README and "Benjamini, Y., Yekutieli, D. (2001)" in README


def test_tables():
    for (n, ret), c in C.items():
        for k, lab in ARMS.items():
            x = c[k]
            row = (f"| {L[ret]} | {n} | {lab} | {x['trim']['fwer']:.3f} | {x['stud']['fwer']:.3f} | {x['bh']['fdr']:.3f} | "
                   f"{x['bh']['fwer']:.3f} | {x['trim']['mean_true']:.2f} | {x['stud']['mean_true']:.2f} | "
                   f"{x['bh']['mean_true']:.2f} | {x['by']['mean_true']:.2f} |")
            assert row in SEC, row
        for k in ("base",) + DEC:
            assert f"| {L[ret]} | {n} | {ARMS[k]} | {_r(c, k, 'stud'):.3f} | {_r(c, k, 'bh'):.3f} |" in SEC


def test_prose():
    v = A["call"]
    assert v["studentize_in_diagnostics"] == "ON" and v["bh_in_diagnostics"] == "OFF"
    f = [c[k]["stud"]["fwer"] for c in C.values() for k in ARMS]
    assert f"Studentised FWER is {min(f):.3f}-{max(f):.3f} in all 16 cells" in FLAT
    assert f"at {round(max(f) * 300)} of 300 seeds" in FLAT
    sd = [_r(c, k, "stud") for c in C.values() for k in DEC]
    sb = [_r(c, "base", "stud") for c in C.values()]
    assert f"Power is {min(sd):.3f}-{max(sd):.3f}x trimmed RW in all 8 decoy cells and {min(sb):.3f}-{max(sb):.3f}x" in FLAT
    assert f"gains {round(100 * (min(sd) - 1))}-{round(100 * (max(sd) - 1))}% power" in README
    bd = [_r(c, k, "bh") for c in C.values() for k in DEC]
    bb = [_r(c, "base", "bh") for c in C.values()]
    assert f"its power is {min(bd):.3f}-{max(bd):.3f}x trimmed RW with decoys (>= 1.10x in only {sum(x >= 1.1 for x in bd)} of 8" in FLAT
    assert f"({min(bb):.3f}-{max(bb):.3f}x)" in FLAT
    assert f"FDR is at most {max(c[k]['bh']['fdr'] for c in C.values() for k in ARMS):.3f}" in FLAT
    assert f"FWER reaches {max(c[k]['bh']['fwer'] for c in C.values() for k in DEC):.3f}" in FLAT
    own = [c[k]["stud"]["mean_true"] / c["base"]["stud"]["mean_true"] for c in C.values() for k in DEC]
    assert f"{min(own):.3f}-{max(own):.3f}, below 0.8 in {sum(x < 0.8 for x in own)} of 8 cells" in FLAT


def test_posthoc_prose():
    p10 = min(c["scale_p10"] for c in PH["cells"])
    p90 = max(c["scale_p90"] for c in PH["cells"])
    assert f"`s_j` runs {p10:.2f}-{p90:.2f}" in FLAT
    added = sum(c["added_total"] for c in PH["cells"])
    short = sum(c["added_by_lookback"][k] for c in PH["cells"] for k in ("1", "2", "3", "5"))
    assert f"adds {added} rejections over 160 seed-cells, {short} of them at lookback <= 5, and drops " \
           f"{sum(c['dropped_total'] for c in PH['cells'])}" in FLAT
