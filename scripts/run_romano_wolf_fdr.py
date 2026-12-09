"""Slice 19: studentised stepdown and BH / BY against trimmed Romano-Wolf; writes ``artifacts/romano_wolf_fdr.{json,md}``.

    python scripts/run_romano_wolf_fdr.py            # 300 seeds x 4 cells, ~5 min on 8 cores

``--n-seeds`` shrinks the run for a smoke test (nothing is written).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from purged_cv import romano_wolf_fdr as F  # noqa: E402

LABELS = {"normal": "normal", "garch": "GARCH-t"}
DESIGNS = {"base": "phi 0.1, no decoys", "rho0.5": "decoys rho 0.5", "rho0.9": "decoys rho 0.9", "phi0": "phi 0 (all null)"}


def markdown(summ: dict, v: dict, n_seeds: int) -> str:
    L = [f"# Slice 19: studentised stepdown and FDR step-ups vs trimmed Romano-Wolf ({n_seeds} seeds per cell, B 500, 2 bps)",
         "", "| returns | bars | design | FWER trim | FWER stud | FWER BH | FWER BY | FDR trim | FDR BH | FDR BY | "
         "true trim | true stud | true BH | true BY | trimmed (t) | trimmed (stud) |",
         "| :--- | ---: | :--- |" + " ---: |" * 13]
    for ret in F.RETURNS:
        for n in F.NS:
            s = summ[(n, ret)]
            for key, lab in DESIGNS.items():
                c = s[key]
                L.append(f"| {LABELS[ret]} | {n} | {lab} | " + " | ".join(
                    [f"{c[a]['fwer']:.3f}" for a in F.ARMS] + [f"{c[a]['fdr']:.3f}" for a in ("trim", "bh", "by")]
                    + [f"{c[a]['mean_true']:.2f}" for a in F.ARMS]
                    + [f"{c['trim']['mean_trimmed']:.2f}", f"{c['stud']['mean_trimmed']:.2f}"]) + " |")
    L += ["", "Power ratios vs trimmed RW (G2 uses stud, F2 uses BH):", "",
          "| returns | bars | design | stud / trim | BH / trim | BY / trim |", "| :--- | ---: | :--- | ---: | ---: | ---: |"]
    for ret in F.RETURNS:
        for n in F.NS:
            for key in ("base", "rho0.5", "rho0.9"):
                c = summ[(n, ret)][key]
                b = c["trim"]["mean_true"]
                L.append(f"| {LABELS[ret]} | {n} | {DESIGNS[key]} | " + " | ".join(
                    f"{c[a]['mean_true'] / b:.3f}" for a in ("stud", "bh", "by")) + " |")
    L += ["", f"Calls: G1 {v['G1']}, G2 {v['G2']}, F1 {v['F1']}, F2 {v['F2']}; studentize in run_selection_diagnostics: "
          f"{v['studentize_in_diagnostics']}; bh_selected in run_selection_diagnostics: {v['bh_in_diagnostics']}", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=len(F.SEEDS))
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    seeds = F.SEEDS[: a.n_seeds]
    jobs = [(n, ret, s) for n in F.NS for ret in F.RETURNS for s in seeds]
    per: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, r in ex.map(F.run_job, jobs, chunksize=8):
            per.setdefault(key, []).append(r)
    summ = {k: F.summarize(sorted(v, key=lambda r: r["seed"])) for k, v in per.items()}
    v = F.call(F.cells_for_call(summ))
    md = markdown(summ, v, len(seeds))
    if a.n_seeds == len(F.SEEDS):
        a.out.mkdir(exist_ok=True)
        out = {"n_seeds": len(seeds), "seed_start": seeds[0], "call": v, "expectation": F.EXPECTATION,
               "cells": [{"n": k[0], "returns": k[1], **s} for k, s in summ.items()]}
        (a.out / "romano_wolf_fdr.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        (a.out / "romano_wolf_fdr.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
