#!/usr/bin/env python3
"""End-to-end CPU smoke test of the harness (`make smoke`). Target: well under 10 minutes on 2 CPUs.

  python3 tools/smoke.py [--keep]

Runs the public command-line tools, in order, on a tiny problem, and writes everything
(data, checkpoint, logs, a scratch manifest) into a temporary directory. The tracked
manifest.csv is never touched. Steps:

  1. data      generate a tiny training set (10 vehicles x 3 s)          latmpc.data.gen
  2. train     fit the JEPA model and its prober for a few steps         latmpc.train
  3. eval      open-loop multi-step error of that checkpoint             latmpc.eval
  4. episode   2 s closed loop, exact model, replayed bursty latency     latmpc.runtime.loop
  5. episode   the same episode with the nominal-physics model           latmpc.runtime.loop
  6. episode   the same episode with the JEPA checkpoint from step 2     latmpc.runtime.loop
  7. timing    one (S, U) timing cell of the planner on the CPU          latmpc.timing.cli

It then checks that the scratch manifest holds one row per step with the expected kinds and
that every episode's tracking error is a finite number. The numbers are NOT results: the
model is trained for seconds on a few vehicles. Exit code 0 = pass.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = """\
name: smoke_data
seed: 0
n_episodes: 10
episode_s: 3.0
p_mppi: 0.0
"""


def run(step: str, args: list[str], log: Path) -> str:
    t0 = time.perf_counter()
    cmd = [sys.executable, *args]
    print(f"[smoke] {step}: {' '.join(args)}", flush=True)
    with log.open("w") as fh:
        r = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=fh, text=True)
    fh_out = r.stdout or ""
    log.with_suffix(".out").write_text(fh_out)
    if r.returncode != 0:
        sys.stderr.write(log.read_text()[-4000:])
        raise SystemExit(f"[smoke] FAIL at step '{step}' (exit {r.returncode}); log: {log}")
    print(f"[smoke] {step}: ok in {time.perf_counter() - t0:.1f} s", flush=True)
    return fh_out


def last_json(text: str) -> dict:
    for line in reversed(text.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    raise SystemExit("[smoke] FAIL: no JSON metrics line in the episode output")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--keep", action="store_true", help="keep the temporary directory")
    a = ap.parse_args()
    t_start = time.perf_counter()
    d = Path(tempfile.mkdtemp(prefix="tickjepa-smoke-"))
    man = d / "manifest.csv"
    logs = d / "logs"
    logs.mkdir()
    (d / "data.yaml").write_text(DATA_YAML)
    h5, ckpt = d / "data.h5", d / "jepa.pt"
    ep = ["-m", "latmpc.runtime.loop", "--config", "configs/episode_smoke.yaml",
          "--manifest", str(man), "--log-dir", str(d / "episodes")]
    try:
        run("data", ["-m", "latmpc.data.gen", "--config", str(d / "data.yaml"), "--out", str(h5),
                     "--manifest", str(man)], logs / "1-data.log")
        run("train", ["-m", "latmpc.train", "--config", "configs/train_smoke.yaml", "--data", str(h5),
                      "--model", "jepa", "--steps", "20", "--ckpt", str(ckpt), "--manifest", str(man),
                      "--out", str(d / "train")], logs / "2-train.log")
        run("eval", ["-m", "latmpc.eval", "--ckpt", str(ckpt), "--data", str(h5), "--K", "10",
                     "--max-windows", "64", "--manifest", str(man), "--out", str(d / "eval")],
            logs / "3-eval.log")
        metrics = {}
        for step, sets in (("episode-exact", []),
                           ("episode-nominal", ["--set", "model.kind=nominal", "--set", "name=smoke_nominal"]),
                           ("episode-jepa", ["--set", "model.kind=jepa", "--set", f"model.ckpt={ckpt}",
                                             "--set", "name=smoke_jepa"])):
            metrics[step] = last_json(run(step, ep + sets, logs / f"4-{step}.log"))
        run("timing", ["-m", "latmpc.timing.cli", "--backend", "torch-cpu", "--model", "exact",
                       "--what", "plan", "--S", "64", "--U", "10", "--n-warmup", "5", "--n-reps", "20",
                       "--power", "none", "--out-dir", str(d / "timing"), "--manifest", str(man),
                       "--work-dir", str(d / "export")], logs / "5-timing.log")

        with man.open() as fh:
            kinds = [r["kind"] for r in csv.DictReader(fh)]
        want = ["data", "train", "eval", "episode", "episode", "episode", "timing"]
        if sorted(kinds) != sorted(want):
            raise SystemExit(f"[smoke] FAIL: manifest kinds {kinds}, expected {want}")
        for step, m in metrics.items():
            rmse = m.get("rmse_pos")
            if not isinstance(rmse, (int, float)) or not math.isfinite(rmse):
                raise SystemExit(f"[smoke] FAIL: {step} rmse_pos = {rmse!r}")
            print(f"[smoke] {step}: rmse_pos {rmse:.3f} m (smoke value, not a result)")
        print(f"[smoke] PASS: {len(kinds)} manifest rows in {man}; "
              f"total {time.perf_counter() - t_start:.1f} s")
        return 0
    finally:
        if a.keep:
            print(f"[smoke] kept {d}")
        else:
            shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
