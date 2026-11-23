"""Timing-card CLI (L-10a).

    python3 -m latmpc.timing.cli --backend torch-cpu --S 128 256 512 --U 10 20 --precision fp32
    python3 -m latmpc.timing.cli --backend onnxruntime --S 128 --U 10 --what plan
    python3 -m latmpc.timing.cli --backend tensorrt --precision int8 --calib runs/calib/win \
        --device orin-nano --S 64 256 1024 --U 10 20

The model is the untrained ``JEPAModel`` (latency does not depend on weight values) unless
``--model exact`` (the reference simulator model, torch backends only, float64) or
``--model jepa_p2`` (L-39: the untrained JEPA with the L-23 P2 prober, thrust_gain + drag +
motor_lag; manifest ``model`` = ``jepa_p2``, .onnx files ``jepa_p2_U<U>.onnx``). onnxruntime
and tensorrt export/build any missing .onnx / engine under ``--work-dir`` first.
``--engine fused`` (L-08c, onnxruntime only) times the fused rollout + MPPI cost graph
(``<model>_cost_U<U>.onnx``) instead of the model-only graph; the default rows are unchanged.
``--planner cpp`` (L-10h, ``--what plan`` only) times the C++ MPPI step (``latmpc.plan.cpp.CppMPPI``) instead of
the Python planner: ``--backend torch-cpu --model exact``, fp32, no ``--cuda-graphs`` / ``--fast-step`` / fused
engine (refused otherwise). Plan rows' notes carry ``planner=python|cpp``.
``--neighbour vit30`` (L-27, PREREG amendment A4 draft) records every cell beside a perception neighbour
(``latmpc.runtime.stress.GpuNeighbour``, ViT-S/16 at 30 Hz) placed as ``latmpc.sweep`` places a LIVE cell's
(``stress.neighbour_placement``: CUDA when the host has it, else 1 CPU thread; pinned to ``--neighbour-cpus``,
the unit's ``ctrl_cpus``, default this process's affinity). It starts before the first cell and stops after the
last; the traces must go under a ``+vit30`` mode folder (``--out-dir traces/<unit>/<mode>+vit30/timing/<model>``,
refused otherwise), the device-mode label gets ``+vit30``, the rows' notes get ``neighbour=vit30;
neighbour_device=...; neighbour_cpus=...``, and the neighbour's own CSV and summary go to ``<out-dir>/neighbour/``.
A neighbour that does not start makes the command fail before any cell. With a neighbour (A4 critic fix R1) the
cells run one at a time into a scratch folder and manifest, with the neighbour checked alive before and after each
cell; after the last cell the neighbour is stopped, and only if every cell passed, its summary exists (it writes
one when it stops cleanly; a neighbour that died leaves none) with n > 0 and start and end times covering every
cell, and its own log shows an inference starting inside every cell, are the traces moved into ``--out-dir``, the
rows appended to ``--manifest`` and the cells listed in ``<out-dir>/neighbour/<tag>_cells.json`` (each trace's name,
sha256, wall-clock start and end, and the neighbour inferences inside it), beside the summary ``<tag>_gpu.json``.
Otherwise nothing of the grid is written and the command fails (exit 1): all or nothing, so a re-run records the
whole grid again (critic re-check R1-a). ``tools/esc_replay_grids.py`` checks the cells file against the summary.
Defaults write to ``runs/timing`` and the tracked ``manifest.csv``; override with
``--out-dir`` / ``--manifest`` for trials.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from latmpc.manifest import DEFAULT_MANIFEST, WRITER_ONLY, append_row
from latmpc.timing.nvml import make_sampler
from latmpc.timing.recorder import BACKENDS, record_grid


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python3 -m latmpc.timing.cli", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", required=True, choices=BACKENDS)
    p.add_argument("--S", type=int, nargs="+", default=[128, 256, 512])
    p.add_argument("--U", type=int, nargs="+", default=[10, 15, 20])
    p.add_argument("--precision", default="fp32", choices=("fp32", "fp16", "int8"))
    p.add_argument("--what", default="rollout", choices=("rollout", "plan"))
    p.add_argument("--model", default="jepa", choices=MODEL_CHOICES)
    p.add_argument("--device", default="cpu", help="label, e.g. orin-nano, pi5, rtx4090")
    p.add_argument("--device-mode", default=None,
                   help="power-mode label; default: `nvpmodel -q` on a Jetson, else empty")
    p.add_argument("--n-warmup", type=int, default=50)
    p.add_argument("--n-reps", type=int, default=500)
    p.add_argument("--out-dir", default="runs/timing")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--work-dir", default="runs/export", help=".onnx / engine files")
    p.add_argument("--calib", default=None, help="INT8 calibration prefix (<prefix>.x_hist.npy ...)")
    p.add_argument("--ort-providers", nargs="+", default=["CPUExecutionProvider"])
    p.add_argument("--cuda-graphs", action="store_true", help="MPPI use_cuda_graphs (plan only)")
    p.add_argument("--fast-step", action="store_true",
                   help="MPPI fast_step (L-53, plan only): staged inputs, sync-free weighting, one graph; "
                        "the next rep's noise is prefetched between reps, outside the timed window")
    p.add_argument("--engine", default="model", choices=("model", "fused"),
                   help="L-08c: model (default: the model-only graph) or fused (rollout + MPPI cost in one "
                        "graph, latmpc.export.fused; onnxruntime only; .onnx files <model>_cost_U<U>.onnx)")
    p.add_argument("--planner", default="python", choices=("python", "cpp"),
                   help="L-10h, --what plan only: python (default, MPPI) or cpp (the C++ MPPI step, latmpc_cpp; "
                        "--backend torch-cpu --model exact only)")
    p.add_argument("--power", default="tegrastats", choices=("tegrastats", "nvml", "none"),
                   help="energy source: tegrastats (Jetson; no-op elsewhere), nvml (discrete NVIDIA "
                        "GPU board, latmpc.timing.nvml) or none")
    p.add_argument("--exact-dt-sim", type=float, default=None,
                   help="--model exact only: the simulator substep in s (default: ExactQuadModel's 0.005). "
                        "Pass the value the closed loop uses (model_dt_sim) so a plan trace matches it; "
                        "recorded in the row's notes")
    p.add_argument("--cadence", type=float, default=None, metavar="SECONDS",
                   help="L-21b: start calls on this period's grid (e.g. 0.05, the control period), sleeping "
                        "between them, so REPLAY clustering matches LIVE; written into the trace header. "
                        "Default: back-to-back")
    p.add_argument("--neighbour", default=None, choices=NEIGHBOUR_CHOICES,
                   help="L-27: record beside a perception neighbour (vit30: ViT-S/16 at 30 Hz); traces under a "
                        "'+vit30' mode folder (module docstring)")
    p.add_argument("--neighbour-cpus", default=None, metavar="LIST",
                   help="--neighbour only: comma list of the unit's controller CPUs (default: this process's affinity)")
    p.add_argument("--neighbour-size", default="s", choices=("s", "tiny"),
                   help="--neighbour only: ViT size; tiny is for tests (recorded in the notes)")
    return p


MODEL_CHOICES = ("jepa", "jepa_p2", "exact")
NEIGHBOUR_CHOICES = ("vit30",)         # = tuple(latmpc.runtime.stress.NEIGHBOURS) (tested)
JEPA_MODELS = ("jepa", "jepa_p2")      # exportable to onnxruntime / tensorrt


def prober_opts_for(name: str) -> dict[str, bool]:
    """The ``prober_opts`` of a JEPA model name: the flag set whose
    ``latmpc.models.prober.variant_name`` is ``name`` (``{}`` for ``jepa``)."""
    from itertools import combinations

    from latmpc.models.prober import PROBER_FLAGS, variant_name
    for r in range(len(PROBER_FLAGS) + 1):
        for on in combinations(PROBER_FLAGS, r):
            opts = {f: True for f in on}
            if variant_name(opts) == name:
                return opts
    raise ValueError(f"no prober options give the model name {name!r}")


def _model(name: str, exact_dt_sim: float | None = None):
    if name == "exact":
        from latmpc.plan.mppi import ExactQuadModel
        from latmpc.sim import load_nominal
        kw = {} if exact_dt_sim is None else {"dt_sim": float(exact_dt_sim)}
        return ExactQuadModel(load_nominal(), **kw)
    from latmpc.models import JEPAModel
    if name == "jepa":
        return JEPAModel()                 # unchanged default
    from latmpc.models.prober import PIProber
    m = JEPAModel(prober=PIProber(**prober_opts_for(name)))
    assert m.name == name, (m.name, name)
    return m


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.exact_dt_sim is not None and a.model != "exact":
        sys.exit("--exact-dt-sim applies to --model exact only")
    if a.fast_step and a.what != "plan":
        sys.exit("--fast-step applies to --what plan only")
    if a.planner == "cpp":
        if a.what != "plan":
            sys.exit("--planner cpp applies to --what plan only (a rollout row times the model alone)")
        if a.backend != "torch-cpu" or a.model != "exact":
            sys.exit("--planner cpp needs --backend torch-cpu --model exact: the C++ core runs the nominal-physics "
                     "rollout on the CPU; learned models need the C++ TensorRT runner (L-10g)")
        if a.cuda_graphs or a.fast_step or a.precision != "fp32":
            sys.exit("--planner cpp takes no --cuda-graphs / --fast-step and fp32 only (Python-planner features)")
    if a.engine == "fused" and a.backend != "onnxruntime":
        sys.exit("--engine fused runs on --backend onnxruntime only (a fused TensorRT runner is L-10g)")
    if a.neighbour is None and (a.neighbour_cpus is not None or a.neighbour_size != "s"):
        sys.exit("--neighbour-cpus / --neighbour-size apply with --neighbour only")
    extra = [] if a.exact_dt_sim is None else [f"exact_dt_sim={a.exact_dt_sim:g}"]
    nb, err, summaries = None, None, None
    if a.neighbour is not None:
        nb, nb_note = _start_neighbour(a)
        extra.append(nb_note)
    try:
        if nb is None:
            rows = _record(a, extra)
        else:
            rows, err, summaries = _record_beside(a, extra, nb)
    finally:
        if nb is not None and nb.procs:        # still running: _record_beside raised before stopping it
            summaries = nb.stop()
    for r in rows:
        print(f"S={r['S']:>5} U={r['U']:>3} p50={float(r['p50'])*1e3:8.3f} ms "
              f"p95={float(r['p95'])*1e3:8.3f} ms p99={float(r['p99'])*1e3:8.3f} ms  {r['run_id']}")
    if nb is not None:
        print("neighbour: " + json.dumps(summaries))
        if err:
            print(f"--neighbour {a.neighbour}: {err}", file=sys.stderr)
            return 1
        if not summaries:
            print(f"--neighbour {a.neighbour}: the neighbour left no summary (it died); the traces above were not "
                  "recorded under contention throughout", file=sys.stderr)
            return 1
    return 0


def _start_neighbour(a):
    """Start the ``--neighbour`` (module docstring); returns (neighbour, notes fragment). Exits on bad arguments."""
    from latmpc.runtime.stress import NEIGHBOURS, GpuNeighbour, neighbour_placement
    suffix = "+" + a.neighbour
    if not any(part.endswith(suffix) for part in Path(a.out_dir).parts):
        sys.exit(f"--neighbour {a.neighbour}: traces go under a '{suffix}' mode folder; pass "
                 f"--out-dir traces/<unit>/<mode>{suffix}/timing/<model> (got {a.out_dir})")
    if a.device_mode is None:
        from latmpc.timing.tegrastats import nvpmodel_query
        a.device_mode = nvpmodel_query() or ""
    if not a.device_mode.endswith(suffix):
        a.device_mode += suffix
    if a.neighbour_cpus is not None:
        try:
            cpus = [int(c) for c in a.neighbour_cpus.split(",") if c.strip()]
        except ValueError:
            sys.exit(f"--neighbour-cpus expects a comma list of integers, got {a.neighbour_cpus!r}")
    else:
        cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    pl = neighbour_placement(cpus)
    tag = f"neighbour_{a.neighbour}_{time.strftime('%Y%m%d-%H%M%S')}"
    nb = GpuNeighbour(Path(a.out_dir) / "neighbour", rate=NEIGHBOURS[a.neighbour], seed=0, device=pl["device"],
                      size=a.neighbour_size, tag=tag, threads=pl["threads"], cpus=pl["cpus"], label=a.neighbour)
    nb.start(wait=True)                    # raises when it does not start: nothing is recorded without it
    note = (f"neighbour={a.neighbour}; neighbour_device={pl['device']}"
            + (f"; neighbour_cpus={','.join(map(str, pl['cpus']))}" if pl["cpus"] else "")
            + (f"; neighbour_size={a.neighbour_size}" if a.neighbour_size != "s" else ""))
    print(f"neighbour: {a.neighbour} on {pl['device']} cpus={pl['cpus']} log {Path(a.out_dir) / 'neighbour' / tag}_gpu.csv")
    return nb, note


def _alive(nb) -> bool:
    """Every worker of the neighbour still runs (R1)."""
    return bool(nb.procs) and all(p.is_alive() for p in nb.procs)


def _neighbour_starts(summary: dict) -> list:
    """Wall-clock start times of the neighbour's inferences, from its own log (``t_s`` from its loop start)."""
    import csv
    with open(summary["csv"], newline="", encoding="utf-8") as fh:
        return [float(summary["start_time"]) + float(r["t_s"]) for r in csv.DictReader(fh)]


def _record_beside(a, extra: list, nb) -> tuple[list, str | None, list]:
    """R1 (module docstring): the cells one at a time beside a running neighbour, all or nothing.
    Stops the neighbour; returns (rows written, error or None, the neighbour's summaries)."""
    model, src = _source(a)
    out_dir, nd = Path(a.out_dir), Path(nb.log_dir)
    summary_name = Path(nb.summary_paths[0]).name
    with tempfile.TemporaryDirectory(prefix="latmpc-nb-grid-") as tmp:
        staged, err = [], None
        for U in a.U:                          # record_grid's order: U outer, S inner
            for S in a.S:
                if not _alive(nb):
                    err = f"the neighbour died before cell S={S} U={U}"
                    break
                t_start = time.time()
                row = _record_grid(a, model, src, extra, [S], [U], Path(tmp) / "out", Path(tmp) / "m.csv")[0]
                t_end = time.time()
                if not _alive(nb):
                    err = f"the neighbour died during cell S={S} U={U}"
                    break
                staged.append((row, int(S), int(U), t_start, t_end))
            if err:
                break
        summaries = nb.stop()
        if err is None:
            s = summaries[0] if summaries else None
            if s is None:
                err = "the neighbour left no summary when stopped (it died after the last cell)"
            elif not s.get("n", 0) > 0:
                err = f"the neighbour summary has n = {s.get('n')!r} inferences"
            elif not (s["start_time"] <= staged[0][3] and staged[-1][4] <= s["end_time"]):
                err = "the neighbour's run does not cover the cells"
            else:
                starts = _neighbour_starts(s)
                counts = [sum(t0 <= t < t1 for t in starts) for _, _, _, t0, t1 in staged]
                if min(counts) < 1:
                    S, U = staged[counts.index(0)][1:3]
                    err = f"the neighbour logged no inference during cell S={S} U={U} (stalled)"
        if err is not None:
            return [], f"{err}: no trace, row or cells file of this grid was written (re-run it)", summaries
        # Traces and the cells file first, rows last: a cut in between leaves traces without rows, which a re-run
        # records again, never rows without their proof (critic re-check, note 1).
        dests, cells = [], []
        for (srow, S, U, t_start, t_end), n_nb in zip(staged, counts):
            tmp_trace = Path(srow["trace_path"])
            dest = out_dir / tmp_trace.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp_trace), str(dest))
            dests.append(dest)
            cells.append({"trace": dest.name, "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                          "run_id": srow["run_id"], "S": S, "U": U, "t_start": t_start, "t_end": t_end,
                          "neighbour_n": n_nb})
        (nd / f"{nb.tag}_cells.json").write_text(
            json.dumps({"neighbour": a.neighbour, "summary": summary_name, "cells": cells}, indent=1) + "\n",
            encoding="utf-8")
        rows = []
        for (srow, *_), dest in zip(staged, dests):
            row = {k: v for k, v in srow.items() if k not in WRITER_ONLY}
            row["trace_path"] = str(dest)
            rows.append(append_row(row, a.manifest, git_start=(srow["git_commit"], srow["dirty"])))
    return rows, None, summaries


def _record(a, extra: list) -> list:
    model, src = _source(a)
    return _record_grid(a, model, src, extra, a.S, a.U, a.out_dir, a.manifest)


def _source(a):
    """(model, the model or engine record_grid times): exports and builds any missing .onnx / engine first."""
    model = _model(a.model, a.exact_dt_sim)
    src = model
    work = Path(a.work_dir)
    if a.backend in ("onnxruntime", "tensorrt"):
        if a.model not in JEPA_MODELS:
            sys.exit("onnxruntime/tensorrt backends export the JEPA models only "
                     f"({', '.join(JEPA_MODELS)})")
        if a.engine == "fused":            # L-08c: rollout + MPPI cost in one graph
            from latmpc.export.fused import export_fused_cost as export_rollout
            from latmpc.export.fused import fused_path as onnx_path
        else:
            from latmpc.export.onnx_export import export_rollout, onnx_path
        files = {}
        for U in a.U:
            f = onnx_path(work, model.name, U)
            files[U] = f if f.exists() else export_rollout(model, U, work)
        if a.engine == "fused":
            from latmpc.export.fused import OrtFusedCost
            src = lambda U: OrtFusedCost(files[U], U, providers=a.ort_providers)  # noqa: E731
        elif a.backend == "onnxruntime":
            from latmpc.export.onnx_export import OrtRollout
            src = lambda U: OrtRollout(files[U], U, providers=a.ort_providers)  # noqa: E731
        else:
            from latmpc.export.trt import build_engine, engine_path
            engines = {}
            for U in a.U:
                e = engine_path(files[U], a.precision, calib=a.calib)
                engines[U] = e if e.exists() else build_engine(
                    files[U], a.precision, e, U=U, calib_prefix=a.calib)
            src = engines
    return model, src


def _record_grid(a, model, src, extra: list, S_list, U_list, out_dir, manifest) -> list:
    return record_grid(a.backend, src, S_list, U_list, a.n_warmup, a.n_reps, what=a.what,
                       device=a.device, device_mode=a.device_mode, precision=a.precision,
                       out_dir=out_dir, manifest_path=manifest, model_name=model.name,
                       use_cuda_graphs=a.cuda_graphs, sampler=make_sampler(a.power), fast_step=a.fast_step,
                       extra_notes="; ".join(extra),
                       cadence_s=a.cadence, engine=a.engine, planner=a.planner)


if __name__ == "__main__":
    raise SystemExit(main())
