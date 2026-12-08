#!/usr/bin/env python3
"""Slice 18: SPA-style trimming vs the least-favourable Romano-Wolf null, with slice 17's partial decoys.

Writes artifacts/romano_wolf_spa.{json,md}. The protocol is frozen in ``purged_cv.romano_wolf_spa``.
``--n-seeds`` shrinks the run for a smoke test and ``--dev`` uses the dev seeds (nothing is written either way).
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from purged_cv import romano_wolf_spa as P  # noqa: E402

LABELS = {"normal": "normal", "garch": "GARCH-t"}


def markdown(null_cells, decoy_cells, oos_cells, v, n_seeds) -> str:
    L = [f"# Slice 18: SPA-style trimming for the Romano-Wolf stepdown ({n_seeds} seeds per cell, 2 bps)", "",
         "## Decoy cells (phi 0.1, 40 rules + 20 partial decoys)", "",
         "| returns | bars | rho | SPA FWER | s.e. | rc FWER | true rules: rc no decoys / rc decoys / SPA decoys | "
         "rc ratio | SPA ratio | mirrors trimmed | decoys trimmed |",
         "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ret in P.RETURNS:
        for n in P.NS:
            for rho in P.RHOS:
                c = decoy_cells[(n, ret, rho)]
                L.append(f"| {LABELS[ret]} | {n} | {rho} | {c['fwer']:.3f} | {c['fwer_se']:.3f} | {c['rc_fwer']:.3f} | "
                         f"{c['base_rc_true']:.2f} / {c['rc_dec_true']:.2f} / {c['spa_dec_true']:.2f} | "
                         f"{c['rc_power_ratio']:.3f} | {c['power_ratio']:.3f} | {c['mirrors_trimmed']:.1f} | "
                         f"{c['decoys_trimmed']:.2f} |")
    L += ["", "## Null cells (phi 0, 40 rules)", "", "| returns | bars | SPA FWER | s.e. | rc FWER | mean trimmed |",
          "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for ret in P.RETURNS:
        for n in P.NS:
            c = null_cells[(n, ret)]
            L.append(f"| {LABELS[ret]} | {n} | {c['fwer']:.3f} | {c['fwer_se']:.3f} | {c['rc_fwer']:.3f} | "
                     f"{c['mean_trimmed']:.2f} |")
    L += ["", "## OOS, no decoys (phi 0.1; seeds where rc rejects; annualised net Sharpe, 2 bps)", "",
          "| returns | bars | seeds | rc book | SPA book | diff s.e. |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for ret in P.RETURNS:
        for n in P.NS:
            c = oos_cells[(n, ret)]
            L.append(f"| {LABELS[ret]} | {n} | {c['n_oos']} | {c['oos_rc']:.3f} | {c['oos_spa']:.3f} | "
                     f"{c['oos_diff_se']:.3f} |")
    L += ["", f"Calls: H1 {v['H1']}, H2 {v['H2']}, H3 {v['H3']} ({v['oos_cells_ok']}/4 OOS cells); "
          f"SPA in run_selection_diagnostics: {v['spa_in_diagnostics']}", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=len(P.SEEDS))
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    seeds = (P.DEV_SEEDS if a.dev else P.SEEDS)[: a.n_seeds]
    jobs = [(n, ret, phi, s) for phi in P.PHIS for n in P.NS for ret in P.RETURNS for s in seeds]
    per: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, r in ex.map(P.run_job, jobs, chunksize=4):
            per.setdefault(key, []).append(r)
    per = {k: sorted(v, key=lambda r: r["seed"]) for k, v in per.items()}
    null_cells = {(k[0], k[1]): P.summarize_null(rows) for k, rows in per.items() if k[2] == 0.0}
    decoy_cells = {(k[0], k[1], rho): P.summarize_decoy(rows, rho) for k, rows in per.items() if k[2] == 0.1
                   for rho in P.RHOS}
    oos_cells = {(k[0], k[1]): P.summarize_oos(rows) for k, rows in per.items() if k[2] == 0.1}
    v = P.call(null_cells, decoy_cells, oos_cells)
    md = markdown(null_cells, decoy_cells, oos_cells, v, len(seeds))
    if not a.dev and a.n_seeds == len(P.SEEDS):
        a.out.mkdir(exist_ok=True)
        out = {"n_seeds": len(seeds), "seed_start": seeds[0], "call": v, "expectation": P.EXPECTATION,
               "null_cells": [{"n": k[0], "returns": k[1], **c} for k, c in null_cells.items()],
               "decoy_cells": [{"n": k[0], "returns": k[1], **c} for k, c in decoy_cells.items()],
               "oos_cells": [{"n": k[0], "returns": k[1], **c} for k, c in oos_cells.items()],
               "false_seeds": {f"{k[0]}-{k[1]}-phi{k[2]}": [r["seed"] for r in rows if r["spa_false"] > 0 or any(
                   r.get(f"rho{rho}_spa", {}).get("false", 0) > 0 for rho in P.RHOS)] for k, rows in per.items()}}
        (a.out / "romano_wolf_spa.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        (a.out / "romano_wolf_spa.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
