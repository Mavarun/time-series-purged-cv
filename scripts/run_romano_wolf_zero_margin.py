#!/usr/bin/env python3
"""Slice 17 sensitivity (reported, no call): Romano-Wolf FWER when the decoys sit at a true mean of exactly zero.

Writes artifacts/romano_wolf_zero_margin.{json,md}.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from purged_cv import romano_wolf_partial as P  # noqa: E402

LABELS = {"normal": "normal", "garch": "GARCH-t"}


def main() -> int:
    jobs = [(n, ret, s) for n in P.NS for ret in P.RETURNS for s in P.SEEDS]
    per: dict = {}
    with ProcessPoolExecutor(8) as ex:
        for key, r in ex.map(P.run_zero_margin_job, jobs, chunksize=8):
            per.setdefault(key, []).append(r)
    per = {k: sorted(v, key=lambda r: r["seed"]) for k, v in per.items()}
    cells = {(k[0], k[1], rho): P.summarize(rows, rho) for k, rows in per.items() for rho in P.ZERO_MARGIN_RHOS}
    lines = [f"# Slice 17 sensitivity: decoys at a true mean of exactly zero ({len(P.SEEDS)} seeds per cell; no call)",
             "", "| returns | bars | rho | FWER | s.e. | decoy false rate | power ratio |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ret in P.RETURNS:
        for n in P.NS:
            for rho in P.ZERO_MARGIN_RHOS:
                c = cells[(n, ret, rho)]
                lines.append(f"| {LABELS[ret]} | {n} | {rho} | {c['fwer']:.3f} | {c['fwer_se']:.3f} | "
                             f"{c['decoy_false_rate']:.3f} | {c['power_ratio']:.3f} |")
    (ROOT / "artifacts" / "romano_wolf_zero_margin.json").write_text(json.dumps(
        {"n_seeds": len(P.SEEDS), "rhos": list(P.ZERO_MARGIN_RHOS),
         "cells": [{"n": k[0], "returns": k[1], **c} for k, c in cells.items()]}, indent=1, sort_keys=True) + "\n")
    (ROOT / "artifacts" / "romano_wolf_zero_margin.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
