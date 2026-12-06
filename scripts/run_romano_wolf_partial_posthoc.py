#!/usr/bin/env python3
"""Slice 17 post-hoc readings; writes artifacts/romano_wolf_partial_posthoc.{json,md} (decides nothing)."""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from purged_cv import romano_wolf_partial_posthoc as Q  # noqa: E402
from purged_cv.romano_wolf_partial import NS, RETURNS, RHOS  # noqa: E402

LABELS = {"normal": "normal", "garch": "GARCH-t"}


def main() -> int:
    per: dict = {}
    with ProcessPoolExecutor(8) as ex:
        for key, r in ex.map(Q.run_job, Q.jobs(NS, RETURNS), chunksize=4):
            per.setdefault(key, []).append(r)
    cells = {k: Q.summarize(sorted(v, key=lambda r: r["seed"])) for k, v in per.items()}
    lines = [f"# Slice 17 post-hoc (first {Q.N_POSTHOC} seeds per cell; decides nothing)", "",
             "| returns | bars | rho | realised corr median [p10, p90] | median smallest true-rule p: no decoys -> decoys "
             "| seeds where it rises |", "| :--- | ---: | ---: | ---: | ---: | ---: |"]
    for ret in RETURNS:
        for n in NS:
            c = cells[(n, ret)]
            for rho in RHOS:
                d = c[f"rho{rho}"]
                lines.append(f"| {LABELS[ret]} | {n} | {rho} | {d['corr_median']:.2f} [{d['corr_p10']:.2f}, "
                             f"{d['corr_p90']:.2f}] | {c['median_p_true_min_base']:.3f} -> {d['median_p_true_min']:.3f} | "
                             f"{d['share_p_up']:.2f} |")
    (ROOT / "artifacts" / "romano_wolf_partial_posthoc.json").write_text(
        json.dumps({"n_posthoc": Q.N_POSTHOC, "cells": [{"n": k[0], "returns": k[1], **v} for k, v in cells.items()]},
                   indent=1, sort_keys=True) + "\n")
    (ROOT / "artifacts" / "romano_wolf_partial_posthoc.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
