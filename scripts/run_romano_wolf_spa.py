#!/usr/bin/env python3
"""Slice 18: Hansen SPA_c trimming before the Romano-Wolf stepdown, on slice 17's grid plus slice 15's phi 0 cells.

Writes artifacts/romano_wolf_spa.{json,md}. The protocol is frozen in ``purged_cv.romano_wolf_spa``.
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

from purged_cv import romano_wolf_spa as S  # noqa: E402

LABELS = {"normal": "normal", "garch": "GARCH-t"}
ARMS = {"base": "phi 0.1, no decoys", "rho0.5": "phi 0.1, decoys rho 0.5", "rho0.9": "phi 0.1, decoys rho 0.9",
        "phi0": "phi 0 (all null)"}


def markdown(summ: dict, v: dict, n_seeds: int) -> str:
    L = [f"# Slice 18: SPA_c trimming before the Romano-Wolf stepdown ({n_seeds} seeds per cell, B 500, 2 bps)", "",
         "| returns | bars | arm | FWER plain | FWER trimmed | s.e. | mean true plain | mean true trimmed | "
         "trials trimmed | decoys trimmed |",
         "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ret in S.RETURNS:
        for n in S.NS:
            s = summ[(n, ret)]
            for key, lab in ARMS.items():
                p, t = s[f"{key}_plain"], s[f"{key}_spa"]
                L.append(f"| {LABELS[ret]} | {n} | {lab} | {p['fwer']:.3f} | {t['fwer']:.3f} | {t['fwer_se']:.3f} | "
                         f"{p['mean_true']:.2f} | {t['mean_true']:.2f} | {t['mean_trimmed']:.2f} | "
                         f"{t['mean_trimmed_decoys']:.2f} |")
    L += ["", "Power ratio vs plain RW without decoys (H2 uses the trimmed column):", "",
          "| returns | bars | rho | plain with decoys | trimmed with decoys |", "| :--- | ---: | ---: | ---: | ---: |"]
    for ret in S.RETURNS:
        for n in S.NS:
            for rho in S.RHOS:
                s = summ[(n, ret)]
                L.append(f"| {LABELS[ret]} | {n} | {rho} | {s[f'ratio_rho{rho}_plain']:.3f} | "
                         f"{s[f'ratio_rho{rho}_spa']:.3f} |")
    L += ["", f"Calls: H1 {v['H1']}, H2 {v['H2']}; spa_trim in run_selection_diagnostics: {v['spa_trim_in_diagnostics']}",
          ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=len(S.SEEDS))
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    seeds = S.SEEDS[: a.n_seeds]
    jobs = [(n, ret, s) for n in S.NS for ret in S.RETURNS for s in seeds]
    per: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, r in ex.map(S.run_job, jobs, chunksize=8):
            per.setdefault(key, []).append(r)
    summ = {k: S.summarize(sorted(v, key=lambda r: r["seed"])) for k, v in per.items()}
    v = S.call(*S.cells_for_call(summ))
    md = markdown(summ, v, len(seeds))
    if a.n_seeds == len(S.SEEDS):
        a.out.mkdir(exist_ok=True)
        out = {"n_seeds": len(seeds), "seed_start": seeds[0], "call": v, "expectation": S.EXPECTATION,
               "cells": [{"n": k[0], "returns": k[1], **s} for k, s in summ.items()]}
        (a.out / "romano_wolf_spa.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        (a.out / "romano_wolf_spa.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
