"""Release-aware skips (R-03b/R-03c pattern, extended for draft 2 on 2026-11-23).

The public release ships the harness, not the project's run data: no run log rows, no recorded traces under
``traces/`` or ``results/devpoint/``, no device runner (``runner/``) and no device-session scripts under
``tools/``. Inside the research repository (AGENTS.md at its root) a missing file must still fail; in a release
checkout the tests that read those files skip, naming what is absent.
"""

from __future__ import annotations

import csv
import unittest
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]          # experiments/latent-mpc in the research repository, the root of a release
IN_REPO = (EXP.parents[1] / "AGENTS.md").is_file()


def needs(*rel: str):
    """Skip unless every path (relative to the package root) exists; inside the research repository never skip."""
    missing = [r for r in rel if not (EXP / r).exists()]
    return unittest.skipUnless(IN_REPO or not missing, f"needs {', '.join(missing)} (not shipped in the release)")


def _has_run_log() -> bool:
    try:
        with (EXP / "manifest.csv").open(newline="") as f:
            return sum(1 for _ in csv.reader(f)) > 1
    except OSError:
        return False


needs_run_log = unittest.skipUnless(IN_REPO or _has_run_log(), "needs the run log's rows (the release ships its header only)")
