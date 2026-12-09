"""Slice 19 post-hoc (decides nothing): committed scales reading, one cell recomputed on a few seeds."""

import json
from pathlib import Path

import numpy as np

from purged_cv import romano_wolf_fdr_posthoc as P

A = json.loads((Path(__file__).resolve().parents[1] / "artifacts" / "romano_wolf_fdr_posthoc.json").read_text())


def test_reading():
    assert A["n_seeds"] == P.N_SEEDS == 40 and len(A["cells"]) == 4
    for c in A["cells"]:
        lb = c["mean_scale_by_lookback"]
        # short lookbacks (where the AR(1) edge lives) sit near scale 1; long, persistent-position rules are wider
        assert max(lb[k] for k in ("1", "2")) < 1.015 and min(lb[k] for k in ("34", "55", "89")) > 1.04
        assert 0.9 < c["scale_p10"] < 1.0 < c["scale_p90"] < 1.2
    added = sum(c["added_total"] for c in A["cells"])
    short = sum(c["added_by_lookback"][k] for c in A["cells"] for k in ("1", "2", "3", "5"))
    assert (added, short, sum(c["dropped_total"] for c in A["cells"])) == (54, 49, 7)


def test_one_seed_recomputes():
    from purged_cv import romano_wolf_fdr as F

    r = P.scales_one(1260, "normal", F.SEEDS[0])
    assert r["s"].shape == (40,) and np.all(r["s"] > 0.7) and np.all(r["s"] < 1.4)
    assert not (r["added"] & r["dropped"]).any()
