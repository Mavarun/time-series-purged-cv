#!/usr/bin/env python3
"""Slice 17: Romano-Wolf FWER with near-null decoys only partly correlated with the real rules.

Writes artifacts/romano_wolf_partial.{json,md}. The protocol is frozen in
``purged_cv.romano_wolf_partial``. ``--n-seeds`` shrinks the run for a smoke test (nothing is written).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from purged_cv import romano_wolf_partial as P  # noqa: E402

LABELS = {"normal": "normal", "garch": "GARCH-t"}


def markdown(cells: dict, v: dict, n_seeds: int) -> str:
    lines = [f"# Slice 17: Romano-Wolf with 20 partly-correlated near-null decoys ({n_seeds} seeds per cell, phi 0.1, "
             "2 bps)", "",
             "| returns | bars | rho | FWER with decoys | s.e. | decoy false rate | mirror false rate | FWER without decoys | "
             "true rules without / with decoys | power ratio | median smallest decoy p |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ret in P.RETURNS:
        for n in P.NS:
            for rho in P.RHOS:
                c = cells[(n, ret, rho)]
                lines.append(f"| {LABELS[ret]} | {n} | {rho} | {c['fwer']:.3f} | {c['fwer_se']:.3f} | "
                             f"{c['decoy_false_rate']:.3f} | {c['mirror_false_rate']:.3f} | {c['base_fwer']:.3f} | "
                             f"{c['base_mean_true']:.2f} / {c['dec_mean_true']:.2f} | {c['power_ratio']:.3f} | "
                             f"{c['median_min_decoy_p']:.3f} |")
    lines += ["", f"Calls: H1 {v['H1']}, H2 {v['H2']}; RW in run_selection_diagnostics: {v['rw_in_diagnostics']}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=len(P.SEEDS))
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    seeds = P.SEEDS[: a.n_seeds]
    jobs = [(n, ret, s) for n in P.NS for ret in P.RETURNS for s in seeds]
    per: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, r in ex.map(P.run_job, jobs, chunksize=8):
            per.setdefault(key, []).append(r)
    per = {k: sorted(v, key=lambda r: r["seed"]) for k, v in per.items()}
    cells = {(k[0], k[1], rho): P.summarize(rows, rho) for k, rows in per.items() for rho in P.RHOS}
    v = P.call(cells)
    md = markdown(cells, v, len(seeds))
    if a.n_seeds == len(P.SEEDS):
        a.out.mkdir(exist_ok=True)
        out = {"n_seeds": len(seeds), "seed_start": seeds[0], "call": v, "expectation": P.EXPECTATION,
               "cells": [{"n": k[0], "returns": k[1], **c} for k, c in cells.items()],
               "false_seeds": {f"{k[0]}-{k[1]}-rho{rho}": [r["seed"] for r in rows if r[f"rho{rho}"]["false"] > 0]
                               for k, rows in per.items() for rho in P.RHOS},
               "min_decoy_p": {f"{k[0]}-{k[1]}-rho{rho}": [r[f"rho{rho}"]["min_decoy_p"] for r in rows]
                               for k, rows in per.items() for rho in P.RHOS}}
        (a.out / "romano_wolf_partial.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        (a.out / "romano_wolf_partial.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
