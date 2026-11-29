#!/usr/bin/env python3
"""Slice 15: Romano-Wolf stepdown vs the reality check, FWER / discoveries / OOS.

Writes artifacts/romano_wolf_calibration.{json,md}. The protocol is frozen in
``purged_cv.romano_wolf_calibration``. ``--n-seeds`` shrinks the run for a smoke test.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from purged_cv import romano_wolf_calibration as P  # noqa: E402

LABELS = {"normal": "normal", "garch": "GARCH-t"}


def markdown(cells: dict, v: dict, n_seeds: int, truth: dict) -> str:
    lines = [f"# Slice 15: Romano-Wolf stepdown vs reality check ({n_seeds} seeds per cell, 2 bps)", "",
             "| returns | bars | phi | RW FWER | RC false rate | RW mean rejected | RW mean true | RC power | OOS seeds | OOS Sharpe RW book | OOS Sharpe RC best | diff s.e. |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for phi in P.PHIS:
        for ret in P.RETURNS:
            for n in P.NS:
                c = cells[(n, ret, phi)]
                lines.append(f"| {LABELS[ret]} | {n} | {phi} | {c['rw_fwer']:.3f} | {c['rc_false_rate']:.3f} | "
                             f"{c['rw_mean_rejected']:.2f} | {c['rw_mean_true']:.2f} | {c['rc_power']:.3f} | {c['n_oos']} | "
                             f"{c['oos_rw']:.3f} | {c['oos_rc']:.3f} | {c['oos_diff_se']:.3f} |")
    lines += ["", "True-edge rules at phi 0.1 (net Sharpe > 0 on 200k bars): "
              + ", ".join(f"{LABELS[k]} {len(t)}" for k, t in truth.items()), "",
              f"Calls: H1 {v['H1']}, H2 {v['H2']} ({v['discovery_cells_ok']}/4), "
              f"H3 {v['H3']} ({v['oos_cells_ok']}/4), ship: {v['ship']}", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-seeds", type=int, default=len(P.SEEDS))
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    seeds = P.SEEDS[: a.n_seeds]
    jobs = [(n, ret, phi, s) for n in P.NS for ret in P.RETURNS for phi in P.PHIS for s in seeds]
    per: dict = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, r in ex.map(P.run_job, jobs, chunksize=8):
            per.setdefault(key, []).append(r)
    cells = {k: P.summarize(v) for k, v in per.items()}
    v = P.call(cells)
    from purged_cv.selection import default_rule_grid
    grid = default_rule_grid()
    truth = {ret: [list(grid[j]) for j, t in enumerate(P.true_edges(ret, 0.1)) if t] for ret in P.RETURNS}
    a.out.mkdir(exist_ok=True)
    out = {"n_seeds": len(seeds), "seed_start": seeds[0], "call": v, "true_edges_phi_0.1": truth,
           "cells": [{"n": k[0], "returns": k[1], "phi": k[2], **c} for k, c in cells.items()]}
    md = markdown(cells, v, len(seeds), truth)
    if a.n_seeds == len(P.SEEDS):
        (a.out / "romano_wolf_calibration.json").write_text(json.dumps(out, indent=1) + "\n")
        (a.out / "romano_wolf_calibration.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
