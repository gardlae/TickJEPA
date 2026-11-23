"""INT8 calibration windows (L-10c), replacing the untested snippet in HARDWARE-RUNBOOK step 5.

    python3 -m latmpc.export.calib --h5 runs/data/<file>.h5 --U 10 20 --n 1024 --seed 0 \
        --out runs/calib/smoke

writes ``<out>_U<U>.{x_hist,a_hist,a_fut}.npy`` (float32) through ``make_calibration_npy``, from
``n`` train-split windows (H = 10) drawn without replacement with ``numpy.default_rng(seed)``.
The prefix ``<out>_U<U>`` is what ``latmpc.timing.cli --calib`` takes. Fewer windows than ``n``
are used (with a notice) if the train split is small.

L-20b entry point for the committed windows (``weights/calib/``, U = 10 15 20 by default)::

    python3 -m latmpc.export.calib --h5 runs/data/data_5k-s0.h5 --n 1024 --seed 0 \
        --out-dir weights/calib --prefix data_5k-s0

Without ``--out`` the prefix is ``<out-dir>/<prefix or h5 stem>``. The total size of the .npy files
of one call must be <= ``--max-mb``; otherwise nothing is written (existing files are untouched)
and the call exits 1. Behaviour changes at L-20b: the default U list is now 10 15 20 (was 10 20),
and the 5 MB limit (A-01 (7)) applies by default, also to ``--out`` scratch output (pass a larger
``--max-mb`` there).

``latmpc.timing.cli --calib`` passes one prefix to every U, so use one ``--U`` per timing.cli
call with the matching ``<prefix>_U<U>``. [L-20b note] timing.cli currently exports an
untrained ``JEPAModel`` into ``runs/export`` and does not read ``weights/onnx`` yet.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from latmpc.export.trt import make_calibration_npy

H = 10


def make_calibration(h5: str | Path, U: int, n: int, seed: int, out: str | Path) -> Path:
    """Write the three .npy files for one U; returns the prefix ``<out>_U<U>``."""
    from latmpc.data.dataset import windows
    ds = windows(h5, H=H, U=int(U), split="train")
    if len(ds) == 0:
        raise ValueError(f"no train-split windows for U={U} in {h5}")
    k = min(int(n), len(ds))
    if k < n:
        print(f"calib: only {len(ds)} train windows for U={U}; using {k} instead of {n}")
    idx = np.sort(np.random.default_rng(int(seed)).choice(len(ds), k, replace=False))
    items = [ds[int(i)] for i in idx]       # (x_hist, a_hist, a_fut, x_fut)
    arrs = [np.stack([it[j].numpy() for it in items]) for j in range(3)]
    prefix = Path(f"{out}_U{int(U)}")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    return make_calibration_npy(prefix, *arrs)


MAX_TOTAL_MB = 5.0
NAMES = ("x_hist", "a_hist", "a_fut")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--h5", required=True)
    ap.add_argument("--U", type=int, nargs="+", default=[10, 15, 20])
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="prefix, e.g. runs/calib/smoke (overrides "
                                                "--out-dir/--prefix)")
    ap.add_argument("--out-dir", default="weights/calib")
    ap.add_argument("--prefix", default=None, help="file prefix (default: h5 stem)")
    ap.add_argument("--max-mb", type=float, default=MAX_TOTAL_MB,
                    help="limit on the total size of the .npy files written by this call")
    a = ap.parse_args(argv)
    out = Path(a.out if a.out is not None else Path(a.out_dir) / (a.prefix or Path(a.h5).stem))
    out.parent.mkdir(parents=True, exist_ok=True)
    # write into a temp dir beside the target, check the size, then move into place: an
    # over-limit call never touches existing files of the same name
    tmp = Path(tempfile.mkdtemp(prefix=".calib_tmp_", dir=out.parent))
    try:
        staged = []
        for U in a.U:
            p = make_calibration(a.h5, U, a.n, a.seed, tmp / out.name)
            staged += [Path(f"{p}.{n}.npy") for n in NAMES]
        total = sum(f.stat().st_size for f in staged) / 1e6
        if total > a.max_mb:
            print(f"calib: FAIL: total {total:.3f} MB > {a.max_mb} MB limit; nothing written "
                  f"(reduce --n, or pass a larger --max-mb for scratch output)")
            return 1
        for f in staged:
            os.replace(f, out.parent / f.name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for U in a.U:
        print(f"calib: wrote {out}_U{int(U)}.{{x_hist,a_hist,a_fut}}.npy")
    print(f"calib: total {total:.3f} MB in {len(staged)} files (limit {a.max_mb} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
