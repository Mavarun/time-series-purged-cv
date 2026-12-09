"""Slice 19 post-hoc: bootstrap scales and the rules studentising adds; writes ``artifacts/romano_wolf_fdr_posthoc.json``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from purged_cv.romano_wolf_fdr_posthoc import run  # noqa: E402

if __name__ == "__main__":
    a = run()
    (ROOT / "artifacts" / "romano_wolf_fdr_posthoc.json").write_text(json.dumps(a, indent=1, sort_keys=True) + "\n")
    print(json.dumps(a, indent=1))
