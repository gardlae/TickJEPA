"""Timing-card recorder: latency (and energy on Jetson) over a grid of S x U (L-10a).

``record_grid(backend, model_or_engine, S_list, U_list, n_warmup, n_reps, *, what, device,
device_mode, precision, out_dir, manifest_path)``

* ``backend``: ``torch-cpu``, ``torch-cuda`` (``torch.cuda.synchronize`` around each call),
  ``onnxruntime`` (CPU provider, or CUDA/TensorRT providers with ``ort_providers``) and
  ``tensorrt``.
* ``model_or_engine``: a DynamicsModel for the torch backends; for onnxruntime / tensorrt a
  dict ``{U: path}``, a path template containing ``{U}``, or a callable ``U -> runner`` where
  the runner has ``rollout``.
* ``what="rollout"`` times one batched ``model.rollout`` of S samples; ``what="plan"`` times a
  full :meth:`MPPI.plan` (Fixed(S, U), CUDA graphs off unless ``use_cuda_graphs``).
* Warm-up calls are run and discarded; only measured calls are written. One trace CSV per
  (S, U) in ``out_dir`` and one ``kind=timing`` manifest row per cell. The CSV columns
  ``latency_s, S, U, t, device, device_mode, precision`` match the L-09 builder; extra
  columns ``backend, what, call``.

L-53: ``fast_step=True`` (``what="plan"``) times the planner's fast step (``MPPIConfig.fast_step``); its noise for
the next rep is prefetched between reps, outside the timed window (the planner's ``prefetch``). Its plan comes
back on the CPU, so its time includes the plan's device-to-host copy (the reference path returns a CUDA
tensor). Plan rows also get the planner's stage times (``st_<stage>_p50_s``, ``st_other_p50_s`` = latency
minus the stages, over the measured reps; read after each rep, outside the timed window).

Planner stack (L-10h): ``planner="cpp"`` (``what="plan"`` only) times :class:`latmpc.plan.cpp.CppMPPI` instead
of :class:`MPPI` (same Fixed(S, U) call, same inputs; torch-cpu, an ExactQuadModel-family model, no CUDA graphs,
no fast step: anything else is refused). Plan rows' notes end with ``planner=<python|cpp>``; the cfg gets
``planner: cpp`` only for ``cpp`` (Python rows keep their config hashes) and ``cpp`` traces are named
``timing_plan_cpp_...``. The C++ core has no stage timers, so ``cpp`` rows have no ``st_*`` keys. Rollout rows
time the model alone and carry no ``planner=`` key.

[assume] Inputs are near-hover (identity attitude, thrust ~6.4 N, float32) and identical for
every cell (seeded), so cells are paired. Latency of the model does not depend on values for
the fixed-shape networks, but MPPI sampling/cost code is shape-only too.
[assume] torch-cuda + fp16 casts a deep copy of the JEPA/prober weights to half and the inputs
to half; the SO(3) integrator in fp16 is numerically poor (accuracy not evaluated here: this
is a timing tool). Torch-cpu supports fp32 only.

Control cadence (L-21b, TASKS L-13 item 3): ``cadence_s`` (CLI ``--cadence 0.05``) starts calls on a
grid of that period instead of back-to-back, sleeping between them, as the LIVE loop issues a plan
every 50 ms; REPLAY indexes a trace by call, so a trace recorded at the control cadence clusters its
bursts as LIVE does. A call that overruns the period makes the next one start at the next grid point
after it ends (the LIVE loop's next replan boundary). The trace CSV then starts with the header line
``# cadence_s: <value>`` (``latmpc.runtime.clock.read_trace`` keeps it in ``meta["comments"]``), and
the row's notes and config record it. Without ``cadence_s`` nothing changes (no header, same config
hash). [assume] Warm-up calls are spaced at the same cadence, so the measured calls start from the
same idle-between-calls state; ``j_per_call`` then includes the idle time between calls.
"""

from __future__ import annotations

import copy
import csv
import gc
import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from latmpc.manifest import append_row
from latmpc.timing.tegrastats import PowerSampler, nvpmodel_query

BACKENDS = ("torch-cpu", "torch-cuda", "onnxruntime", "tensorrt")
PLANNERS = ("python", "cpp")     # L-10h (module docstring "Planner stack")
TRACE_COLUMNS = ("latency_s", "S", "U", "t", "device", "device_mode", "precision", "backend",
                 "what", "call")
H = 10


def make_inputs(S: int, U: int, dtype=torch.float32, seed: int = 0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    xh = 0.05 * torch.randn(S, H, 18, generator=g)
    xh[..., 6:15] += torch.eye(3).reshape(9)
    ah = 6.4 + 0.3 * torch.randn(S, H, 4, generator=g)
    af = 6.4 + 0.3 * torch.randn(S, U, 4, generator=g)
    return tuple(t.to(device=device, dtype=dtype) for t in (xh, ah, af))


def percentiles(lat) -> dict:
    a = np.asarray(lat, dtype=float)
    p50, p95, p99 = np.percentile(a, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99)}


def _runner_for(backend: str, src, U: int):
    """Resolve a DynamicsModel-like object for one U."""
    if backend in ("torch-cpu", "torch-cuda"):
        return src
    if callable(src) and not hasattr(src, "rollout"):
        return src(U)
    if isinstance(src, dict):
        path = src[U]
    elif isinstance(src, (str, Path)):
        path = str(src).format(U=U)
    else:
        return src  # already a runner
    if backend == "onnxruntime":
        from latmpc.export.onnx_export import OrtRollout
        return OrtRollout(path, U)
    from latmpc.export.trt import TRTRollout
    return TRTRollout(path, U)


def _graphs_note(fn, use_cuda_graphs: bool) -> str:
    """Notes fragment for CUDA graphs (P-04): asked for, and whether the planner actually ran them
    (``MPPI`` falls back to eager calls when capture fails, or off-CUDA)."""
    if not use_cuda_graphs:
        return ""
    mp = getattr(fn, "mppi", None)
    if mp is None:
        return "cuda_graphs=1; graphs_used=na; "
    used = bool(mp.use_graphs and not mp._graph_failed and mp._graphs)
    return f"cuda_graphs=1; graphs_used={int(used)}; "


def _to_device(model, device):
    """``model`` with its tensors on ``device``: the model itself for the CPU, a copy otherwise
    (the caller's model is never moved). Covers the JEPA models (``jepa`` / ``prober`` modules),
    any ``nn.Module``, and ``ExactQuadModel`` (its simulator holds device tensors, so it is rebuilt
    on the device with the same ``dt`` and ``dt_sim``)."""
    if torch.device(device).type == "cpu":
        return model
    from latmpc.plan.mppi import ExactQuadModel
    if isinstance(model, ExactQuadModel):
        return ExactQuadModel(model.params, dt=model.dt, dt_sim=model.sim.dt_sim, device=device)
    m = copy.deepcopy(model)
    for part in (getattr(m, "jepa", None), getattr(m, "prober", None)):
        if part is not None:
            part.to(device)
    if isinstance(m, torch.nn.Module):
        m.to(device)
    return m


def _prepare_torch(model, backend: str, precision: str):
    if backend == "torch-cpu":
        if precision != "fp32":
            raise ValueError("torch-cpu supports fp32 only")
        return model, torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError("torch-cuda requested but CUDA is not available")
    model = _to_device(model, "cuda")      # the inputs are made on cuda; the model must be there too
    if precision == "fp32":
        return model, torch.float32
    if precision == "fp16":
        m = copy.deepcopy(model)
        for part in (getattr(m, "jepa", None), getattr(m, "prober", None)):
            if part is not None:
                part.half()
        return m, torch.float16
    raise ValueError("torch-cuda supports fp32/fp16 only (int8 needs tensorrt)")


def _make_call(what: str, runner, S: int, U: int, device, dtype, use_cuda_graphs: bool,
               fast_step: bool = False, engine: str = "model", planner: str = "python"):
    xh, ah, af = make_inputs(S, U, dtype, device=device)
    if engine == "fused" and not hasattr(runner, "rollout_cost"):
        raise ValueError("engine='fused' needs a runner with rollout_cost (latmpc.export.fused.OrtFusedCost)")
    if engine == "model" and what != "rollout" and hasattr(runner, "rollout_cost"):
        raise ValueError("engine='model' with a fused runner would time the fused path under the model label")
    if what == "rollout" and engine == "fused":       # L-08c: one fused rollout + cost call
        from latmpc.export.fused import sample_cost_inputs
        _, _, _, x_ref, a_ref, q, r, MT = sample_cost_inputs(1, U, torch.Generator().manual_seed(0))
        x1, a1 = xh[:1], ah[:1]
        return lambda: runner.rollout_cost(x1, a1, af, x_ref, a_ref, q, r, MT)
    if what == "rollout":
        return lambda: runner.rollout(xh, ah, af)
    if what == "plan":
        from latmpc.plan.mppi import MPPI, MPPIConfig
        if planner == "cpp":             # L-10h; record_grid has refused what the C++ path lacks
            from latmpc.runtime.loop import make_planner
            mp = make_planner("cpp", runner, MPPIConfig(S=S, U=U, use_cuda_graphs=False), device)
        else:
            mp = MPPI(runner, MPPIConfig(S=S, U=U, use_cuda_graphs=use_cuda_graphs, fast_step=fast_step),
                      device=device)
        x1, a1 = xh[0], ah[0]
        ref = torch.zeros(U, 18, dtype=dtype, device=device)
        ref[:, 6:15] = torch.eye(3).reshape(9).to(device=device, dtype=dtype)
        fn = lambda: mp.plan(x1, a1, ref)  # noqa: E731
        fn.mppi = mp                        # P-04: record_grid reports whether graphs were captured
        if fast_step:
            fn.between = lambda: mp.prefetch(S, U)   # L-53: next rep's noise, outside the timed window
        return fn
    raise ValueError("what must be 'rollout' or 'plan'")


def check_cadence(cadence_s: float | None) -> float | None:
    if cadence_s is None:
        return None
    c = float(cadence_s)
    if not math.isfinite(c) or c <= 0:
        raise ValueError(f"cadence_s must be a positive number of seconds, got {cadence_s!r}")
    return c


class _Cadence:
    """Start times on a grid of period ``c`` from the first call (module docstring, L-21b)."""

    def __init__(self, c: float | None, sleep=time.sleep):
        self.c, self.sleep, self.t0, self.k = c, sleep, None, 0

    def wait(self) -> None:
        """Return at the start time of the next call: the first call at once, then the first grid
        point after the previous one that has not passed yet."""
        if self.c is None:
            return
        now = time.perf_counter()
        if self.t0 is None:
            self.t0 = now
            return
        k = max(self.k + 1, math.ceil((now - self.t0) / self.c - 1e-9))
        self.k = k
        while True:
            left = self.t0 + k * self.c - time.perf_counter()
            if left <= 0:
                return
            self.sleep(left)


def time_call(fn: Callable, n_warmup: int, n_reps: int, sync: Callable | None = None,
              cadence_s: float | None = None, sleep=time.sleep):
    """Returns (latencies_s, t_starts_s, t0_abs, t1_abs) over the measured calls only.
    ``cadence_s``: start calls on that period's grid, sleeping between them (module docstring)."""
    cadence_s = check_cadence(cadence_s)
    warm = _Cadence(cadence_s, sleep)
    between = getattr(fn, "between", None)
    for _ in range(n_warmup):
        warm.wait()
        fn()
        if between:
            between()
    if sync:
        sync()
    if n_warmup:
        warm.wait()           # the first measured call starts one period after the last warm-up
    lat, ts = [], []
    gc.collect()
    was = gc.isenabled()
    gc.disable()          # no collector pauses inside measured calls (L-10a critic)
    try:
        lat, ts, t_run0 = _measure(fn, n_reps, sync, _Cadence(cadence_s, sleep))
    finally:
        if was:
            gc.enable()
    return lat, ts, t_run0, time.perf_counter()


def _measure(fn, n_reps, sync, cadence=None):
    lat, ts = [], []
    between = getattr(fn, "between", None)
    mp = getattr(fn, "mppi", None)
    stages = fn.stages = [] if mp is not None else None
    t_run0 = time.perf_counter()
    for _ in range(n_reps):
        if cadence is not None:
            cadence.wait()
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        t1 = time.perf_counter()
        lat.append(t1 - t0)
        ts.append(t0 - t_run0)
        if stages is not None:              # L-53: outside the timed window
            stages.append(getattr(mp, "last_stages", None))   # None for CppMPPI (no stage timers)
        if between:
            between()
    return lat, ts, t_run0


def _stage_notes(fn, lat) -> str:
    """``; st_<stage>_p50_s`` over the measured reps, plus ``st_other_p50_s`` (L-53); "" without timers."""
    recs = getattr(fn, "stages", None)
    if not recs or any(r is None for r in recs):
        return ""
    names = sorted({k for r in recs for k in r})
    out = "".join(f"; st_{k}_p50_s={float(np.percentile([r.get(k, 0.0) for r in recs], 50)):.4g}" for k in names)
    other = [l - sum(r.values()) for l, r in zip(lat, recs)]
    return out + f"; st_other_p50_s={float(np.percentile(other, 50)):.4g}"


def write_trace(path: Path, lat, ts, meta: dict) -> None:
    """One CSV per cell; ``meta["cadence_s"]`` (if set) becomes the header line ``# cadence_s: <s>``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        if meta.get("cadence_s") is not None:
            fh.write(f"# cadence_s: {meta['cadence_s']!r}\n")
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(TRACE_COLUMNS)
        for i, (l, t) in enumerate(zip(lat, ts)):
            w.writerow([repr(l), meta["S"], meta["U"], repr(t), meta["device"],
                        meta["device_mode"], meta["precision"], meta["backend"],
                        meta["what"], i])


def record_grid(backend: str, model_or_engine, S_list, U_list, n_warmup: int = 20,
                n_reps: int = 200, *, what: str = "rollout", device: str = "cpu",
                device_mode: str | None = None, precision: str = "fp32",
                out_dir: str | Path = "runs/timing", manifest_path: str | Path | None = None,
                model_name: str | None = None, use_cuda_graphs: bool = False,
                sampler: PowerSampler | None = None, seed: int = 0,
                extra_notes: str = "", cadence_s: float | None = None,
                fast_step: bool = False, engine: str = "model", planner: str = "python") -> list[dict]:
    """Time every (S, U) cell and write traces + manifest rows. Returns the manifest rows.
    ``cadence_s`` (e.g. 0.05): calls start on that period's grid (module docstring, L-21b).
    ``engine`` (L-08c): ``"model"`` (default, the model-only rollout; rows unchanged) or ``"fused"`` (the
    runner's fused rollout + cost, ``rollout_cost``: one call per rollout cell, the planner's engine path for
    plan cells); fused rows get ``engine=fused`` in notes and config and ``_fused`` in the trace name.
    ``planner`` (L-10h): ``python`` (default) or ``cpp`` for plan cells (module docstring "Planner stack")."""
    if engine not in ("model", "fused"):
        raise ValueError("engine must be 'model' or 'fused'")
    if planner not in PLANNERS:
        raise ValueError(f"planner must be one of {PLANNERS}, got {planner!r}")
    if planner == "cpp":
        bad = [why for why, on in (("what='plan'", what != "plan"), ("backend torch-cpu", backend != "torch-cpu"),
                                   ("precision fp32", precision != "fp32"), ("no CUDA graphs", use_cuda_graphs),
                                   ("no fast step", fast_step), ("engine 'model'", engine != "model")) if on]
        if bad:
            raise ValueError("planner='cpp' times the C++ MPPI step and needs " + ", ".join(bad))
    cadence_s = check_cadence(cadence_s)
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}")
    if n_reps < 1 or n_warmup < 0:
        raise ValueError("n_reps >= 1 and n_warmup >= 0 required")
    if fast_step and what != "plan":
        raise ValueError("fast_step applies to what='plan' only")
    if device_mode is None:
        device_mode = nvpmodel_query() or ""
    cuda = backend == "torch-cuda" or (backend == "tensorrt")
    dev = "cuda" if backend == "torch-cuda" else "cpu"   # tensor device for inputs
    sync = torch.cuda.synchronize if (cuda and torch.cuda.is_available()) else None
    out_dir = Path(out_dir)
    sampler = sampler if sampler is not None else PowerSampler()
    kw = {} if manifest_path is None else {"path": manifest_path}
    rows = []
    stamp = time.strftime("%Y%m%d-%H%M%S")
    with sampler:
        for U in U_list:
            for S in S_list:
                src, dtype = model_or_engine, torch.float32
                if backend.startswith("torch"):
                    src, dtype = _prepare_torch(model_or_engine, backend, precision)
                runner = _runner_for(backend, src, int(U))
                ort_n = getattr(runner, "threads", None) if backend == "onnxruntime" else None
                fn = _make_call(what, runner, int(S), int(U), dev if backend != "tensorrt" else "cuda",
                                dtype, use_cuda_graphs, fast_step, engine, planner)
                lat, ts, t0, t1 = time_call(fn, n_warmup, n_reps, sync, cadence_s=cadence_s)
                meta = {"S": S, "U": U, "device": device, "device_mode": device_mode,
                        "precision": precision, "backend": backend, "what": what,
                        "cadence_s": cadence_s}
                fz = ("_fused" if engine == "fused" else "") + ("_cpp" if planner == "cpp" else "")
                trace = out_dir / f"timing_{what}{fz}_{backend}_{precision}_S{S}_U{U}_{stamp}.csv"
                write_trace(trace, lat, ts, meta)
                pct = percentiles(lat)
                e = sampler.energy_j(t0, t1) if sampler.active else None
                pw = sampler.mean_power_w(t0, t1) if sampler.active else None
                notes = (f"L-10a timing; backend={backend}; what={what}; precision={precision}; "
                         f"n_warmup={n_warmup}; n_reps={n_reps}; mean_s={float(np.mean(lat)):.6g}; "
                         f"j_per_call={'' if e is None else f'{e / n_reps:.6g}'}; "
                         f"power_source={getattr(sampler, 'source', 'tegrastats') if sampler.active else 'none'}; "
                         f"torch_threads={torch.get_num_threads()}; "
                         f"{_graphs_note(fn, use_cuda_graphs)}"
                         f"{'fast_step=1; ' if fast_step else ''}"
                         f"{'engine=fused; ' if engine == 'fused' else ''}"
                         f"{'trt_sync=0; ' if getattr(getattr(fn, 'mppi', None), 'fast_trt_nosync', False) else ''}"
                         f"providers={'|'.join(getattr(runner, 'providers', []) or [])}"
                         f"{'' if ort_n is None else f'; ort_threads={ort_n}'}"
                         f"{_stage_notes(fn, lat)}")
                if cadence_s is not None:
                    notes += f"; cadence_s={cadence_s:g}"
                if extra_notes:
                    notes += f"; {extra_notes}"
                if what == "plan":
                    notes += f"; planner={planner}"      # L-10h: the planner stack of a plan row
                cfg = {"backend": backend, "what": what, "S": int(S), "U": int(U),
                       "precision": precision, "device_mode": device_mode,
                       "n_warmup": n_warmup, "n_reps": n_reps,
                       "torch_threads": torch.get_num_threads(),
                       **({"cuda_graphs": True} if use_cuda_graphs else {}),   # old hashes unchanged
                       **({"fast_step": True} if fast_step else {}),            # L-53, likewise
                       **({"engine": "fused"} if engine == "fused" else {}),    # L-08c, likewise
                       **({"planner": "cpp"} if planner == "cpp" else {}),      # L-10h, likewise
                       "providers": list(getattr(runner, "providers", []) or [])}
                if ort_n is not None:
                    cfg["ort_threads"] = ort_n          # onnxruntime only: other backends' hashes unchanged
                if cadence_s is not None:
                    cfg["cadence_s"] = cadence_s        # absent by default: old config hashes unchanged
                if extra_notes:
                    cfg["extra"] = extra_notes      # e.g. the exact model's substep: a different cell
                row = {"kind": "timing", "seed": seed, "device": device,
                       "device_mode": device_mode,
                       "model": model_name or getattr(model_or_engine, "name", backend),
                       "policy": f"fixed-{what}", "S": S, "U": U,
                       "j_per_s": pw, **pct, "wall_s": t1 - t0,
                       "trace_path": str(trace), "notes": notes}
                rows.append(append_row(row, cfg=cfg, **kw))
    return rows
