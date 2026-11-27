"""Closed-loop episode runner: plant at 100 Hz, planner at model steps, latency charged by a clock.

``run_episode(model, planner_cfg, policy, clock, ref, params, ...)`` works with ANY
:class:`latmpc.models.api.DynamicsModel` (only ``rollout`` is called, through
:class:`latmpc.plan.MPPI`); no JEPA-specific code is used here.

Time structure
--------------
* The plant (:class:`QuadSim`, ``dt_sim``; in LIVE its numpy twin, A4 / D-064 below) advances in control ticks of 10 ms. Tick ``k``
  starts at ``t = k * 0.01``; ``x_k`` is the state at its start, ``a_k`` the action applied
  over it.
* The planner works in model steps of 50 ms (5 ticks). A call is *issued* at tick ``k``
  (``k % replan_ticks == 0``, ``replan_ticks`` a multiple of 5, default 5 = 20 Hz) from the
  state ``x_k``, with 20 Hz history buffers of ``H`` states and actions built the way
  :mod:`latmpc.data.gen` does (below).
* A call charged latency ``L`` lands at tick ``k + ceil(L / 0.01)`` (``L = 0`` lands at
  ``k``: that is the ideal loop). The planner is single threaded: no new call is issued
  before the previous plan has landed; the next call goes out at the first replan
  boundary at or after the landing tick (so a 120 ms call skips boundaries).
* Between calls the executed action comes from the miss policy. ``shift`` (default): the
  newest landed plan's action at model-step index ``(k - plan_tick) // 5`` (clipped to the
  plan length). ``hold``: the last executed action, replaced only when a plan lands (then
  by the new plan's action at that index). Before the first plan: hover thrust.
* ``planner.shift_steps`` is set before each call to ``(k - previous_call_tick) // 5``
  (1 for regular 20 Hz replanning), so the warm start is aligned with the elapsed time.
* First plan (``warm_start``): ``"ref"`` (default) lets MPPI start its first nominal sequence
  from the planning reference's feed-forward thrusts ``a_ref``; ``"hover"`` starts it from the
  plant's hover thrust (the action executed before the first plan and seeded into the history),
  so it does not depend on a nominal-parameter ``a_ref``. Later calls warm-start from the shifted
  previous plan either way. Use ``"hover"`` on a randomised plant with a nominal reference: the
  ``"ref"`` start (up to 1.8x hover) crashed even the true-parameter oracle (L-23 step 3; L-37).

Per-tick log columns: ``tick, t, deadline_met, latency_s, S_used, U_used, pos_err,
att_err`` as in DESIGN §3.5, plus ``call`` (1 when a call was issued at this tick),
``plan_tick`` (tick whose state the executing plan was computed from, -1 none) and
``stale`` (no plan, or the executed plan is more than ``replan_ticks`` old: a replan boundary passed without a fresh plan; on-time calls add nothing, but the start-up ticks before the first plan lands count). ``deadline_met``, ``latency_s``,
``S_used``, ``U_used`` are filled only on ticks where a call was issued (NaN elsewhere);
``pos_err`` (m) and ``att_err`` (degrees, SO(3) geodesic) are for ``x_k`` against the
reference at tick ``k``; ``tilt_deg`` is ``x_k``'s tilt from vertical (for the crash rule).

Per-episode metrics (:func:`envelope_metrics`): all over calls, with a call "missed" when
``latency > deadline_s`` (10 ms): miss rate ``m``, the histogram of consecutive-miss run
lengths, latency p50/p95/p99 (numpy linear quantiles), ``B`` = mean ``S_used * U_used``,
``Lambda`` = p95 / ``deadline_s``. Skipped replan boundaries are NOT counted as misses;
the fraction of stale ticks is reported separately (``stale_frac``). Crash (:mod:`latmpc.crash`,
the L-37 rule: non-finite state, position error > 5 m or tilt > 60 deg at a logged tick): ``crashed``,
``t_fail_s`` and ``fail_reason``, also in the manifest notes. The episode is not stopped at a crash;
its RMSEs are still written, and the envelope fit leaves crashed rows out (:mod:`latmpc.analysis.envelope`).
PREREG A2 (2026-11-19): when the planner raises "all MPPI rollout costs are non-finite" (a diverged state),
the episode is not dropped: replanning stops at that tick (``planner_nonfinite_tick`` in the notes), the
plant runs out the episode on the last plan, and the crash rule judges the logged ticks as usual.

LIVE mode
---------
The plant runs in a separate ``spawn`` process, stepped on a wall-clock schedule (tick
``k`` at ``start + k * 10 ms``); state, executed actions and the current plan are
exchanged through one ``multiprocessing.shared_memory`` block (the plan with a seqlock).
The controller (this process) waits for the replan-boundary state, plans, measures its own
wall time (``MPPI.plan``'s ``t_end - t_start``, which synchronises CUDA) and writes the
plan; it reaches the plant at the next tick boundary the plant process sees. CPUs are
pinned with ``os.sched_setaffinity`` when ``sim_cpus`` / ``ctrl_cpus`` are given and the
call exists; otherwise nothing is pinned (logged either way). Guarantees: the plant clock
is wall time, the charged latency is the measured one, misses arise from real wall-time.
Not guaranteed: hard real time (Python, no RT scheduler; the plant process counts
``sim_overruns`` when a tick's work exceeds 10 ms and the result reports them), exact
cross-run reproducibility (timing varies), or isolation beyond the pinning requested.
PREREG A4 / D-064 (2026-11-22): the plant process integrates with :class:`latmpc.sim.quad_np.QuadSimNP`, QuadSim's
numpy twin (same integrator, agrees to about 1e-14), because QuadSim's per-op torch cost on the Jetson made a 10 ms
tick take 23 ms at 15W-jc and the plant ran 2.3x slower than real time. LIVE rows' notes add
``plant_impl=numpy; sim_overruns=<n>`` (n = ticks that ended after the next tick was due).
Plant timing (2026-11-22, the same fault from the manifest side): every LIVE row's notes also get ``plant_rt``
(= simulated seconds / wall seconds from the start of tick 0 to the start of the last tick; exactly 1.00 when every
tick started on schedule, below 1 when the plant fell behind, 0.43-0.50 on every Orin row of Nov 19-22) and
``plant_step_p50_s`` / ``plant_step_p95_s`` / ``plant_step_max_s`` (one tick's ``step`` wall time), from header
slots 11-14 of the shared block. Rows before this change have no such keys; :func:`latmpc.analysis.plant_rt.plant_rt_of`
recovers their rate from ``loop_unix0/1`` and ``sweep_T_s``. Non-LIVE clocks (:func:`_run_trace`) keep ``QuadSim``.

Choices where DESIGN is silent, each [assume]
---------------------------------------------
* [assume] ``ref`` is a :class:`RefTraj` sampled at the TICK period (dt = 0.01); the
  planner's reference window takes rows ``k + 5 (j + 1)`` (``j`` < U, the last row repeated
  past the end), i.e. the same GP path :mod:`latmpc.data.gen` samples at dt = 0.05.
  ``plan_ref`` (default ``ref``) lets the planner use a nominal-parameter reference while the
  error is measured against ``ref`` (as the data generator does).
* [assume] History: ``x_hist[i]`` is the state at tick ``k - 5 (H - 1 - i)`` (the start
  state before t = 0); ``a_hist[i]`` is the MEAN executed action over the 5 ticks of the
  model step that ended at ``x_hist[i]`` (hover before t = 0). With constant steps it is
  bit-identical to the data generator's buffers.
* [assume] Latency quantisation: ``ceil`` to whole ticks (a met call of 1..10 ms acts one
  tick later), exact zero acts immediately.
* [assume] The per-tick ``call`` metrics (B, m, runs) are over calls, not ticks.
* [assume] Planner noise is seeded by ``seed`` (``MPPIConfig.seed``) and the call index, so
  clocks / policies that make the same calls are paired; ``seed_all(seed)`` is also called.
* [assume] LIVE: seqlock reads on x86-64 memory ordering; no explicit memory fences.

Stage times (L-46, LIVE only)
-----------------------------
Each logged LIVE call records its stages (``info["stages"]``, one dict per call) and the row's notes get
``st_<stage>_{p50,p95,mean}_s`` over the episode's calls, after every existing key. Inside the charged
latency: ``prep``, ``rollout``, ``cost`` (from ``MPPI.last_stages``, see :mod:`latmpc.plan.mppi`),
``d2h`` (CUDA only: the device-to-host copy of the plan, the same tail as ``d2h_tail_*``) and
``other`` = charged latency minus those stages, per call (host work outside the planner's marks; on
CUDA also the gap between host and event clocks; signed). ``st_call_*`` is the charged latency of the
same calls. Outside the charged latency (the call is measured from the planner's ``t_start``, which this
WP does not move): ``state_in`` (the shared-memory read that builds the history buffers) and
``action_out`` (the seqlock write of the plan), both ``perf_counter``. Also: ``st_n`` (calls),
``st_timer`` (``perf_counter`` | ``cuda_event``), ``st_fused`` (1 when CUDA graphs fuse rollout and
cost), ``st_encode=in_rollout`` (no model encodes its history apart from ``rollout``) and
``st_outside=state_in,action_out``. Non-LIVE clocks charge a trace, not this host's time, so their
rows get no stage keys. ``LATMPC_STAGE_TIMERS=0`` turns the planner's timers off (then no keys).

Fast step (L-53, ``mppi.fast_step``): the planner returns a CPU plan whose device-to-host copy is inside
``plan()`` (its stage ``d2h``, before ``t_end``), so the charged latency is ``t_end - t_start`` and ``st_d2h``
comes from the planner's timer. After the plan is published the loop calls ``planner.prefetch(S, U)`` for the
next call's budget, outside the charged latency (outside stage ``prefetch``; ``st_outside`` lists it). Rows get
``fast_step=1`` in the notes; with fast_step off the config hash is unchanged (``to_dict`` leaves the key out).

Board power (L-21b, DESIGN §3.5 "On a Jetson, add J/s", bet L5)
---------------------------------------------------------------
``power`` (a :class:`latmpc.timing.tegrastats.PowerSampler`, or None) is used by LIVE episodes only.
The episode starts it before the plant process (so tegrastats has samples by the first tick) and stops
it after the loop, unless the caller had already started it (then the caller owns it). The row's
``j_per_s`` is the time-weighted mean board power in W (``PowerSampler.mean_power_w``) over the
closed-loop window ``[loop_perf0, loop_perf1]`` (``perf_counter``, from the first tick to the last
call; plant spawn and warm-up plans excluded), and the notes get ``power_source=...; power_n=<samples
in the window>``. ``j_per_s`` stays empty (never 0) without a sampler, off-Jetson (no tegrastats: no
samples), with no sample inside the window, for a non-positive mean, and for every non-LIVE clock.

Randomised plant (L-13b, PREREG amendment A1, bet L3)
-----------------------------------------------------
Off by default. A top-level ``plant: {randomise: table1}`` in a :func:`run_from_config` config flies the Table I
plant ``latmpc.plan.tune.draw_plant(seed)`` (one draw per episode seed, its own RNG stream) instead of the
nominal platform; the references stay nominal-parameter references. The planner's beliefs:
``exact`` = the oracle (ExactQuadModel with the drawn parameters), ``nominal`` = NominalPhysics (nominal
parameters), ``jepa`` / ``pred_gru`` as trained. ``a_ref`` in each call's reference window is multiplied by
the planner's own mass belief over the nominal mass (:func:`a_ref_scale`): ``plant`` (exact: drawn / nominal),
``nominal`` (1) or ``mhat`` (learned models: ``mass_from_history`` of the call's H-step commanded history,
floored at ``MHAT_FLOOR``; 1.0 until the history holds H real model steps, since the pre-start padding is the
flown plant's hover thrust). [assume] The scaled ``a_ref`` is not clipped to the action bounds (as the
2026-11-19 diagnostic). Hover thrust (pre-plan action, history padding, ``warm_start: hover``) comes from the
flown plant, as without the key. The row's cfg gets ``plant: {randomise: table1}`` and its notes
``plant=table1; plant_draw=<seed>; plant_mass_ratio=<x>; a_ref_belief=<plant|nominal|mhat>;
max_hold_ticks=<n>`` (:func:`max_hold_ticks`: the longest run of ticks executing a plan more than
``replan_ticks`` old, the realised hold). Without the key nothing changes: rows, notes and config hashes are
byte-identical to before (``tests/test_plant_randomise.py``).

Escalation reference and perception neighbour (L-27, PREREG amendment A4 draft, D-059 a)
-----------------------------------------------------------------------------------------
Off by default. A top-level ``reference: {kind: lemniscate, speed, period, ramp_s}`` in a :func:`run_from_config`
config flies :func:`latmpc.sim.refgen.lemniscate_reference` (seed ``ref_seed``; missing keys take its defaults
7.0 m/s, 6.0 s, 1.5 s) instead of the GP reference; it cannot be combined with ``kernels:``. The row's
``ref_id`` is ``lem<ref_seed>``, its notes say ``ref_kernels=lemniscate`` and its cfg gets the resolved
``reference`` block (so its config hash differs from a GP row's). ``run_episode(..., neighbour=<GpuNeighbour>)``
stops a running perception neighbour when the closed loop ends (also on an error) and appends its summary to
the notes (``neighbour=<label>; neighbour_device=...; neighbour_hz=...; neighbour_p50_s=...;
neighbour_cpus=...``); a neighbour without a summary (it died) fails the episode. ``latmpc.sweep`` starts it
for a LIVE cell whose ``contention`` is a label of :data:`latmpc.sweep.NEIGHBOURS` (``vit30``), and
:func:`run_from_config` refuses such a LIVE cell without one, so no row is labelled with a neighbour that did
not run. Without the keys nothing changes: rows, notes and config hashes are byte-identical to before
(``tests/test_escalation.py``).

Planner stack (L-10h, D-026 b step 3)
-------------------------------------
``run_episode(..., planner="python" | "cpp")`` and a top-level ``planner:`` key in a :func:`run_from_config`
config (absent = ``python``) pick the planner: ``python`` is :class:`latmpc.plan.mppi.MPPI` (unchanged),
``cpp`` is :class:`latmpc.plan.cpp.CppMPPI` (same ``plan()`` signature and noise, step in C++; built by
:func:`make_planner`). Every episode row's notes end with ``planner=<python|cpp>``; manifest rows without the
key were all recorded by the Python planner and are read as ``python`` (:func:`planner_of_notes`). The row cfg
gets ``planner_impl: cpp`` only for ``cpp``, so Python rows keep their config hashes. ``cpp`` is refused, with a
ValueError and no fallback, for: a model other than ExactQuadModel / NominalPhysics with one parameter set
(learned models, ORT/TRT runners: the C++ TensorRT runner is L-10g), a non-CPU ``device``, and
``mppi.fast_step`` (a Python-planner feature: staged inputs and ``prefetch``). It is a RuntimeError when
``latmpc_cpp`` is not built or stale (``cpp.UNAVAILABLE_REASON``). No-ops under ``cpp``, documented:
``use_cuda_graphs`` (CPU only), the L-46 stage timers (the C++ core has no stage marks, so LIVE ``cpp`` rows
get no ``st_*`` keys) and ``LATMPC_STAGE_TIMERS``. Everything else in the loop (clocks, miss policies, warm
start, Anytime, A2's non-finite stop, the plant arm) is the same code for both planners.
"""

from __future__ import annotations

import csv
import dataclasses
import logging
import math
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
import torch

from latmpc import crash as _crash
from latmpc import manifest as _manifest
from latmpc.plan.mppi import MPPI, MPPIConfig, MODEL_DT
from latmpc.plan.sched import BudgetPolicy, Fixed
from latmpc.sim.quad import QuadParams, QuadSim
from latmpc.sim.quad_np import QuadSimNP
from latmpc.utils import rotation_angle_deg, seed_all, vec9_to_mat

if TYPE_CHECKING:
    from latmpc.timing.tegrastats import PowerSampler

log = logging.getLogger("latmpc.runtime")

TICK_DT = 0.01
STEP_TICKS = int(round(MODEL_DT / TICK_DT))   # 5
DEADLINE_S = 0.01
LOG_COLUMNS = ("tick", "t", "deadline_met", "latency_s", "S_used", "U_used", "pos_err", "att_err",
               "call", "plan_tick", "stale", "tilt_deg")


# --------------------------------------------------------------------------- pure helpers


def envelope_metrics(latency_s: Sequence[float], S_used: Sequence[float] | None = None,
                     U_used: Sequence[float] | None = None,
                     deadline_s: float = DEADLINE_S) -> dict:
    """Envelope metrics of per-call latencies (see module docs)."""
    lat = np.asarray(latency_s, dtype=np.float64)
    if lat.size == 0:
        raise ValueError("no calls")
    miss = lat > deadline_s + 1e-12
    runs, cur = {}, 0
    for m in miss:
        if m:
            cur += 1
        elif cur:
            runs[cur] = runs.get(cur, 0) + 1
            cur = 0
    if cur:
        runs[cur] = runs.get(cur, 0) + 1
    out = {"n_calls": int(lat.size), "n_miss": int(miss.sum()), "miss_rate": float(miss.mean()),
           "run_hist": {int(k): int(v) for k, v in sorted(runs.items())},
           "max_run": int(max(runs)) if runs else 0,
           "p50": float(np.quantile(lat, 0.5)), "p95": float(np.quantile(lat, 0.95)),
           "p99": float(np.quantile(lat, 0.99)), "B": None}
    out["Lambda"] = out["p95"] / deadline_s
    if S_used is not None and U_used is not None:
        out["B"] = float(np.mean(np.asarray(S_used, np.float64) * np.asarray(U_used, np.float64)))
    return out


def build_history(xs: np.ndarray, acts: np.ndarray, k: int, H: int, hover: np.ndarray,
                  spt: int = STEP_TICKS) -> tuple[np.ndarray, np.ndarray]:
    """20 Hz history at tick ``k`` from tick-rate logs ``xs`` (>=k+1, 18) and ``acts`` (>=k, 4)."""
    xi = np.maximum(k - spt * (H - 1 - np.arange(H)), 0)
    x_hist = xs[xi]
    a_hist = np.empty((H, 4), dtype=np.float64)
    for i in range(H):
        e = k - spt * (H - 1 - i)
        s = max(e - spt, 0)
        if e <= 0 or e <= s:
            a_hist[i] = hover
            continue
        seg = acts[s:e]
        a_hist[i] = seg[0] if (seg == seg[0]).all() else seg.mean(0)
    return x_hist, a_hist


WARM_STARTS = ("ref", "hover")
PLANNERS = ("python", "cpp")        # L-10h: the planner stack (module docstring "Planner stack")
DEFAULT_PLANNER = "python"          # rows without a planner= note were recorded by the Python planner
CPP_MODEL_KINDS = ("exact", "nominal")


def planner_of_notes(notes: str) -> str:
    """The ``planner=`` value of a row's notes; ``python`` when the key is absent (pre-L-10h rows)."""
    for seg in (notes or "").split(";"):
        k, sep, v = seg.partition("=")
        if sep and k.strip() == "planner" and v.strip():
            return v.strip()
    return DEFAULT_PLANNER


def check_planner(planner: str) -> str:
    if planner not in PLANNERS:
        raise ValueError(f"planner must be one of {PLANNERS}, got {planner!r}")
    return planner


def make_planner(planner: str, model, cfg: MPPIConfig, device="cpu"):
    """The planner object for ``planner`` (``python``: MPPI; ``cpp``: CppMPPI, with the refusals of the module
    docstring; never a silent fallback to Python)."""
    check_planner(planner)
    if planner == "python":
        return MPPI(model, cfg, device)
    from latmpc.plan import cpp as _cpp
    if not _cpp.available():
        raise RuntimeError(f"planner=cpp: the C++ module is unavailable: {_cpp.UNAVAILABLE_REASON}")
    if torch.device(device).type != "cpu":
        raise ValueError(f"planner=cpp runs on the CPU only (device={device!r}); a CUDA C++ path is L-10g")
    if getattr(cfg, "fast_step", False):
        raise ValueError("planner=cpp has no fast step: mppi.fast_step is a Python-planner feature; unset it")
    try:
        return _cpp.CppMPPI(model, cfg, device="cpu")
    except TypeError as e:
        raise ValueError(f"planner=cpp supports the exact and nominal models only, got "
                         f"{getattr(model, 'name', type(model).__name__)!r} ({e}); learned models need the "
                         "C++ TensorRT runner (L-10g)") from e


def seed_hover_warm_start(planner: MPPI, hover: np.ndarray, U: int) -> None:
    """Make the planner's next (first) call start its nominal sequence from ``hover`` (4,) thrusts
    instead of the reference feed-forward (L-37; the TASKS warm-start item). One extra row is
    seeded because MPPI shifts the warm start by ``shift_steps`` (1) before using it."""
    planner._u_prev = torch.as_tensor(np.asarray(hover, dtype=np.float64), device=planner.device
                                      ).expand(int(U) + 1, 4).clone()


def ref_window(plan_ref, k: int, U: int, spt: int = STEP_TICKS) -> dict:
    idx = np.minimum(k + spt * (1 + np.arange(U)), plan_ref.x_ref.shape[0] - 1)
    return {"x_ref": plan_ref.x_ref[idx], "a_ref": plan_ref.a_ref[idx]}


PLANT_RANDOMISE = ("table1",)                  # L-13b: values of ``plant.randomise``
REFERENCE_KINDS = ("lemniscate",)              # L-27 (A4): values of ``reference.kind``
NEIGHBOUR_LABELS = ("vit30",)                  # L-27 (A4): contention labels that need a running neighbour
A_REF_BELIEFS = ("plant", "nominal", "mhat")   # L-13b: whose mass scales a_ref (module docstring)


def a_ref_scale(arm: dict, k: int, a_hist: np.ndarray, H: int, spt: int = STEP_TICKS) -> float:
    """L-13b: the factor on ``a_ref`` = the planner's mass belief / nominal mass (module docstring).

    ``arm`` holds ``belief``, ``plant_mass`` and ``nominal_mass``; ``a_hist`` is the call's (H, 4) history."""
    belief = arm["belief"]
    if belief == "plant":
        return float(arm["plant_mass"]) / float(arm["nominal_mass"])
    if belief == "nominal":
        return 1.0
    if belief != "mhat":
        raise ValueError(f"a_ref belief must be one of {A_REF_BELIEFS}, got {belief!r}")
    if k < spt * int(H):        # history still padded with the flown plant's hover: no estimate yet
        return 1.0
    from latmpc.models.baselines import MHAT_FLOOR, mass_from_history
    m = float(mass_from_history(torch.as_tensor(np.asarray(a_hist, np.float64))[None])[0])
    return max(m, MHAT_FLOOR) / float(arm["nominal_mass"])


def _call_window(plan_ref, k: int, U: int, a_hist, H: int, arm: dict | None, info: dict) -> dict:
    """``ref_window`` with L-13b's a_ref scale applied when ``arm`` is on (the scale is logged in ``info``)."""
    w = ref_window(plan_ref, k, U)
    if arm is None:
        return w
    sc = a_ref_scale(arm, k, a_hist, H)
    info.setdefault("a_ref_scale", []).append(sc)
    return {"x_ref": w["x_ref"], "a_ref": w["a_ref"] * sc}


def max_hold_ticks(plan_tick: np.ndarray, replan_ticks: int) -> int:
    """Longest run of ticks executing a plan more than ``replan_ticks`` old (ticks before any plan: no)."""
    pt = np.asarray(plan_tick, dtype=np.int64)
    k = np.arange(pt.size)
    hold = (pt >= 0) & (k - pt > int(replan_ticks))
    best = cur = 0
    for h in hold:
        cur = cur + 1 if h else 0
        best = max(best, cur)
    return int(best)


def select_action(miss_policy: str, plan_actions, plan_tick: int, adopted: bool, k: int,
                  last_a, spt: int = STEP_TICKS):
    """Action executed at tick ``k`` (see module docs); ``plan_actions`` (U,4) or None."""
    if plan_actions is None:
        return last_a
    if miss_policy == "shift" or adopted:
        idx = min((k - plan_tick) // spt, plan_actions.shape[0] - 1)
        return plan_actions[idx]
    return last_a


def pin_cpus(cpus: Sequence[int] | None, who: str) -> list[int] | None:
    """``os.sched_setaffinity(0, cpus)`` where available; logs; returns the applied set or None."""
    if not cpus:
        return None
    if not hasattr(os, "sched_setaffinity"):
        log.info("%s: sched_setaffinity unavailable; not pinned", who)
        return None
    avail = os.sched_getaffinity(0)
    use = sorted(set(int(c) for c in cpus) & set(avail))
    if not use:
        log.warning("%s: none of cpus %s available (%s); not pinned", who, list(cpus), sorted(avail))
        return None
    os.sched_setaffinity(0, use)
    log.info("%s: pinned to cpus %s", who, use)
    return use


# --------------------------------------------------------------------------- result


@dataclasses.dataclass
class EpisodeResult:
    log: dict                    # per-tick arrays (LOG_COLUMNS)
    metrics: dict                # envelope metrics + rmse_pos (m), rmse_att (deg), stale_frac, ...
    x: np.ndarray                # (n_ticks + 1, 18) plant states
    a: np.ndarray                # (n_ticks, 4) executed actions
    calls: dict                  # per call: tick, latency_s, S_used, U_used, deadline_met
    info: dict                   # run info (clock, affinity, sim_overruns, wall_s, ...)
    manifest_row: dict | None = None

    def write_log(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(LOG_COLUMNS)
            n = len(self.log["tick"])
            for i in range(n):
                w.writerow([("" if isinstance(v, float) and math.isnan(v) else v)
                            for v in (self.log[c][i].item() for c in LOG_COLUMNS)])
        return path


# --------------------------------------------------------------------------- shared memory (LIVE)

(_H_TICK, _H_SEQ, _H_PLANU, _H_PLANTICK, _H_READY, _H_GO, _H_START, _H_DONE, _H_OVERRUN,
 _H_AFF_SIM, _H_ERR, _H_T_END, _H_STEP_P50, _H_STEP_P95, _H_STEP_MAX) = range(15)   # 11-14: plant timing
_HDR_N = 16


class _Views:
    def __init__(self, buf, n: int, Umax: int):
        f = np.ndarray
        off = 0

        def take(shape):
            nonlocal off
            a = f(shape, dtype=np.float64, buffer=buf, offset=off)
            off += int(np.prod(shape)) * 8
            return a
        self.hdr = take((_HDR_N,))
        self.plan = take((Umax, 4))
        self.xlog = take((n + 1, 18))
        self.alog = take((n, 4))
        self.ptick = take((n,))
        self.nbytes = off


def _sim_worker(name: str, n: int, Umax: int, params: QuadParams, x0: np.ndarray, rt: int,
                miss_policy: str, dt_sim: float, cpus) -> None:
    """Plant process: steps ticks on the wall clock, reads plans, writes states/actions."""
    from multiprocessing import shared_memory
    torch.set_num_threads(1)
    shm = shared_memory.SharedMemory(name=name)
    try:
        v = _Views(shm.buf, n, Umax)
        try:
            applied = pin_cpus(cpus, "sim")
            v.hdr[_H_AFF_SIM] = float(sum(1 << c for c in applied)) if applied else 0.0
            # PREREG A4 / D-064: QuadSim's numpy twin (agrees to ~1e-14); torch's per-op cost made the Orin's
            # plant 2.3x slower than real time. REPLAY/CONSTANT/QUANTILE keep QuadSim (_run_trace).
            sim = QuadSimNP(params, dt_sim=dt_sim)
            sim.reset(x0)
            hover = sim.clamp_action(np.full(4, params.hover_thrust()))
            sim.step(hover, TICK_DT)             # warm up, then restart from x0
            xk = sim.reset(x0)
            v.xlog[0] = xk
            step_s = np.empty(n)
            v.hdr[_H_READY] = 1.0
            while v.hdr[_H_GO] == 0.0:
                time.sleep(1e-3)
            start = float(v.hdr[_H_START])
            seq, plan_act, plan_tick = 0, None, -1
            last_a = hover
            overruns = 0
            for k in range(n):
                target = start + k * TICK_DT
                while True:
                    left = target - time.perf_counter()
                    if left <= 0:
                        break
                    if left > 1.5e-3:
                        time.sleep(left - 1e-3)
                v.hdr[_H_TICK] = float(k)
                if k == n - 1:
                    v.hdr[_H_T_END] = time.perf_counter()   # start of the last tick (= start + (n-1) dt at real time)
                adopted = False
                s1 = v.hdr[_H_SEQ]
                if s1 != seq and int(s1) % 2 == 0:
                    u, pt = int(v.hdr[_H_PLANU]), int(v.hdr[_H_PLANTICK])
                    cand = v.plan[:u].copy()
                    if v.hdr[_H_SEQ] == s1:
                        seq, plan_act, plan_tick, adopted = s1, torch.from_numpy(cand), pt, True
                a = select_action(miss_policy, plan_act, plan_tick, adopted, k, last_a)
                a = sim.clamp_action(np.asarray(a, dtype=np.float64).reshape(4))
                last_a = a
                v.alog[k] = a
                v.ptick[k] = float(plan_tick if plan_act is not None else -1)
                t_step = time.perf_counter()
                xk = sim.step(a, TICK_DT)
                v.xlog[k + 1] = xk
                t_now = time.perf_counter()
                step_s[k] = t_now - t_step
                if t_now > target + TICK_DT:
                    overruns += 1
            v.hdr[_H_OVERRUN] = float(overruns)
            v.hdr[_H_STEP_P50] = float(np.percentile(step_s, 50))
            v.hdr[_H_STEP_P95] = float(np.percentile(step_s, 95))
            v.hdr[_H_STEP_MAX] = float(step_s.max())
            v.hdr[_H_TICK] = float(n)
        except BaseException:
            v.hdr[_H_ERR] = 1.0
            raise
        finally:
            v.hdr[_H_DONE] = 1.0
            del v
    finally:
        shm.close()


# --------------------------------------------------------------------------- the runner


def _budget_of(policy: BudgetPolicy, cfg: MPPIConfig):
    return policy.budget(cfg)



def _observe(policy, pinfo, lat: float, met: bool) -> None:
    """Tell the budget policy what this call cost. A policy with ``observe_latency`` (Feedback)
    gets the latency the CLOCK charged: under REPLAY/CONSTANT/QUANTILE that is the device trace,
    not this host's compute time (L-12 finding); under LIVE the two are the same."""
    if hasattr(policy, "observe_latency"):
        policy.observe_latency(float(lat))
    else:
        policy.observe(dataclasses.replace(pinfo, deadline_met=met))

def _charged_latency(clock, call: int, measured_s: float, S: int, U: int) -> float:
    if hasattr(clock, "budget_latency"):
        return float(clock.budget_latency(call, S, U))
    return float(clock.plan_latency(measured_s, call))


def _cuda_notes(planner, info: dict) -> str:
    """P-04 notes for CUDA planners ("" on CPU, so CPU rows are unchanged): whether CUDA graphs were asked
    for and actually ran, and the per-call tail after the planner's t_end that a CUDA call pays (result
    bookkeeping syncs plus the device-to-host copy), which the anytime stop rule does not budget for."""
    if getattr(getattr(planner, "device", None), "type", "cpu") != "cuda":
        return ""
    asked = bool(planner.cfg.use_cuda_graphs)
    used = bool(planner.use_graphs and not planner._graph_failed and planner._graphs)
    out = f"; cuda_graphs={int(asked)}; graphs_used={int(used)}"
    if info.get("live"):
        out += "; d2h_charged=1"     # LIVE: the device-to-host copy of the plan is in the call's latency
    tail = info.get("tail_s") or []
    if tail:
        out += (f"; d2h_tail_p50_s={float(np.percentile(tail, 50)):.3g}"
                f"; d2h_tail_max_s={float(np.max(tail)):.3g}")
    return out


STAGES_IN = ("prep", "rollout", "cost", "d2h")      # L-46: stages inside the charged latency
STAGES_OUT = ("state_in", "action_out", "prefetch")  # measured, outside the charged latency (prefetch: L-53)


def _stage_record(st: dict | None, lat: float, d2h: float | None, state_in: float,
                  action_out: float) -> dict | None:
    """One LIVE call's stage times (s) from ``MPPI.last_stages`` ``st``; None when the timers were off (L-46)."""
    if st is None:
        return None
    rec = {k: float(st.get(k, 0.0)) for k in ("prep", "rollout", "cost")}
    if d2h is not None:
        rec["d2h"] = float(d2h)
    elif "d2h" in st:
        rec["d2h"] = float(st["d2h"])   # L-53 fast step: the copy is inside plan(), on the planner's timer
    rec["other"] = float(lat) - sum(rec.values())
    rec.update(call=float(lat), state_in=float(state_in), action_out=float(action_out))
    return rec


def stage_notes(planner, info: dict) -> str:
    """``; st_...`` notes of an episode's LIVE stage records ("" without any; module docstring)."""
    recs = info.get("stages") or []
    if not recs:
        return ""
    cuda = getattr(getattr(planner, "device", None), "type", "cpu") == "cuda"
    fused = int(cuda and bool(planner.use_graphs and not planner._graph_failed and planner._graphs))
    outside = "state_in,action_out" + (",prefetch" if any("prefetch" in r for r in recs) else "")
    out = (f"; st_n={len(recs)}; st_timer={'cuda_event' if cuda else 'perf_counter'}; st_fused={fused}"
           f"; st_encode=in_rollout; st_outside={outside}")
    for k in STAGES_IN + ("other", "call") + STAGES_OUT:
        v = [r[k] for r in recs if k in r]
        if not v:
            continue
        out += (f"; st_{k}_p50_s={float(np.percentile(v, 50)):.4g}; st_{k}_p95_s={float(np.percentile(v, 95)):.4g}"
                f"; st_{k}_mean_s={float(np.mean(v)):.4g}")
    return out


def run_episode(model, planner_cfg: MPPIConfig, policy: BudgetPolicy | None, clock, ref,
                params: QuadParams, *, miss_policy: str = "shift", seed: int = 0,
                T_s: float = 5.0, plan_ref=None, x0=None, replan_ticks: int = STEP_TICKS,
                deadline_s: float = DEADLINE_S, H: int = 10, device="cpu", dt_sim: float = 1e-3,
                manifest_path: str | Path | None = None, log_path: str | Path | None = None,
                device_name: str = "cpu", device_mode: str = "", contention: str = "",
                ref_id: str | None = None, notes: str = "",
                sim_cpus: Sequence[int] | None = None, ctrl_cpus: Sequence[int] | None = None,
                warm_start: str = "ref", power: PowerSampler | None = None,
                plant_arm: dict | None = None, planner: str = DEFAULT_PLANNER,
                ref_cfg: dict | None = None, neighbour=None,
                ) -> EpisodeResult:
    """Run one closed-loop episode (see the module docstring for the semantics).

    ``model`` is any DynamicsModel; ``planner_cfg`` the :class:`MPPIConfig` (its ``seed`` is
    replaced by ``seed``); ``policy`` a BudgetPolicy (None = ``Fixed(S, U)`` of the config);
    ``clock`` a Clock (``clock.mode == "LIVE"`` runs the plant in a separate process);
    ``ref`` a tick-rate (dt = 0.01) RefTraj; ``params`` the plant's QuadParams.
    ``manifest_path`` (required to write a row; never defaults to the tracked file) gets one
    ``kind=episode`` row; ``log_path`` gets the per-tick CSV (its path goes in ``trace_path``).
    ``warm_start`` selects the first plan's warm start: ``"ref"`` (default, the reference's
    feed-forward) or ``"hover"`` (see the module docstring).
    ``power`` (``PowerSampler | None``): board power of a LIVE episode into ``j_per_s`` (module docstring).
    ``plant_arm`` (L-13b, None = off): ``{randomise, draw, plant_mass, nominal_mass, belief}``; ``params`` must
    then be the drawn plant. It scales ``a_ref`` per call and adds the row's plant cfg key and notes.
    ``planner`` (L-10h): ``python`` (default, :class:`MPPI`) or ``cpp`` (:class:`latmpc.plan.cpp.CppMPPI`;
    :func:`make_planner` refuses unsupported models, devices and options); the row's notes get ``planner=``.
    ``ref_cfg`` (L-27, None = off): the resolved ``reference`` block, added to the row cfg. ``neighbour`` (L-27,
    None = off): a started :class:`latmpc.runtime.stress.GpuNeighbour` (``label`` attribute), stopped here when the
    loop ends; its summary goes into the notes (module docstring "Escalation reference").
    """
    check_planner(planner)
    if plant_arm is not None:
        if plant_arm.get("randomise") not in PLANT_RANDOMISE:
            raise ValueError(f"plant_arm.randomise must be one of {PLANT_RANDOMISE}")
        if plant_arm.get("belief") not in A_REF_BELIEFS:
            raise ValueError(f"plant_arm.belief must be one of {A_REF_BELIEFS}")
    if miss_policy not in ("shift", "hold"):
        raise ValueError("miss_policy must be 'shift' or 'hold'")
    if warm_start not in WARM_STARTS:
        raise ValueError(f"warm_start must be one of {WARM_STARTS}, got {warm_start!r}")
    if replan_ticks < STEP_TICKS or replan_ticks % STEP_TICKS:
        raise ValueError(f"replan_ticks must be a positive multiple of {STEP_TICKS}")
    if abs(ref.dt - TICK_DT) > 1e-12:
        raise ValueError(f"ref must be sampled at the tick period {TICK_DT}, got dt={ref.dt}")
    plan_ref = ref if plan_ref is None else plan_ref
    if abs(plan_ref.dt - TICK_DT) > 1e-12:
        raise ValueError("plan_ref must be sampled at the tick period")
    seed_all(seed)
    policy = Fixed(planner_cfg.S, planner_cfg.U) if policy is None else policy
    cfg = dataclasses.replace(planner_cfg, seed=int(seed))
    n = int(round(T_s / TICK_DT))
    if n < 1:
        raise ValueError("T_s too short")
    x0 = np.asarray(ref.x_ref[0] if x0 is None else x0, dtype=np.float64)
    live = getattr(clock, "mode", "") == "LIVE"
    budget = _budget_of(policy, cfg)
    hover = np.full(4, params.hover_thrust(), dtype=np.float64)
    hover = np.clip(hover, params.a_min, params.a_max)
    planner_name = planner
    planner = make_planner(planner_name, model, cfg, device)
    t_wall = time.perf_counter()
    runner = _run_live if live else _run_trace
    power = power if live else None           # non-LIVE clocks charge a trace: no board power
    own_power = power is not None and not power.active
    if own_power:
        power.start()                          # a no-op off-Jetson (exe=None)
    try:
        xs, acts, ptick, calls, info = runner(
            model=model, planner=planner, cfg=cfg, policy=policy, budget=budget, clock=clock,
            plan_ref=plan_ref, params=params, x0=x0, n=n, rt=int(replan_ticks), miss_policy=miss_policy,
            deadline_s=float(deadline_s), H=int(H), hover=hover, dt_sim=float(dt_sim),
            sim_cpus=sim_cpus, ctrl_cpus=ctrl_cpus, warm_start=warm_start, arm=plant_arm)
        j_per_s, power_note = _episode_power(power, info)
    finally:
        if own_power:
            power.stop()
        nb_summaries = neighbour.stop() if neighbour is not None else None
    neighbour_note = "" if neighbour is None else neighbour_notes(neighbour, nb_summaries)
    wall_s = time.perf_counter() - t_wall
    info.update(wall_s=wall_s, clock=clock.mode, planner=planner_name)
    if info.get("sim_overruns", 0) > 0:      # A4 / D-064: the plant fell behind wall time; also in the row's notes
        log.warning("LIVE plant: %d of %d ticks ended after the next tick was due (sim_overruns)", info["sim_overruns"], n)

    # ---- per-tick log
    k = np.arange(n)
    ridx = np.minimum(k, ref.x_ref.shape[0] - 1)
    xr = ref.x_ref[ridx]
    pos_err = np.linalg.norm(xs[:n, 0:3] - xr[:, 0:3], axis=-1)
    Rx = vec9_to_mat(torch.as_tensor(xs[:n, 6:15]))
    Rr = vec9_to_mat(torch.as_tensor(xr[:, 6:15]))
    att_err = rotation_angle_deg(Rr, Rx).numpy()
    nan = np.full(n, np.nan)
    lg = {"tick": k.astype(np.int64), "t": k * TICK_DT, "deadline_met": nan.copy(),
          "latency_s": nan.copy(), "S_used": nan.copy(), "U_used": nan.copy(),
          "pos_err": pos_err, "att_err": att_err, "call": np.zeros(n, np.int64),
          "plan_tick": ptick.astype(np.int64)}
    ck = np.asarray(calls["tick"], dtype=np.int64)
    ok = ck < n
    for c_name, key in (("latency_s", "latency_s"), ("S_used", "S_used"), ("U_used", "U_used")):
        lg[c_name][ck[ok]] = np.asarray(calls[key], dtype=np.float64)[ok]
    lg["deadline_met"][ck[ok]] = np.asarray(calls["deadline_met"], dtype=np.float64)[ok]
    lg["call"][ck[ok]] = 1
    # stale: the executed action comes from a plan more than one replan period old, i.e. a
    # replan boundary passed with no fresh plan. On-time calls (L <= 10 ms) score 0; a call of
    # 120 ms scores the blocked time that the per-call miss rate m does not show (L-09 critic).
    lg["stale"] = ((lg["plan_tick"] < 0) | (k - lg["plan_tick"] > replan_ticks)).astype(np.int64)
    lg["tilt_deg"] = _crash.tilt_deg(xs[:n])

    # ---- metrics
    if len(calls["tick"]):
        met = envelope_metrics(calls["latency_s"], calls["S_used"], calls["U_used"], deadline_s)
    else:
        met = {"n_calls": 0, "n_miss": 0, "miss_rate": float("nan"), "run_hist": {}, "max_run": 0,
               "p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "B": None,
               "Lambda": float("nan")}
    met["rmse_pos"] = float(np.sqrt(np.mean(pos_err ** 2)))
    met["rmse_att"] = float(np.sqrt(np.mean(att_err ** 2)))
    met["stale_frac"] = float(lg["stale"].mean())
    met["finite"] = bool(np.isfinite(xs).all())
    crash = _crash.first_crash(xs[:n], xr, TICK_DT)       # the ticks the log records
    met.update(crashed=crash["crash"], t_fail_s=crash["t_crash"], fail_reason=crash["reason"])

    res = EpisodeResult(lg, met, xs, acts, calls, info)
    if log_path is not None:
        res.write_log(log_path)
    if manifest_path is not None:
        from latmpc.config import to_dict
        row_cfg = {"planner": to_dict(cfg), "policy": repr(policy), "miss_policy": miss_policy,
                   "clock": clock.describe() if hasattr(clock, "describe") else {"mode": clock.mode},
                   "T_s": float(T_s), "replan_ticks": int(replan_ticks), "deadline_s": deadline_s,
                   "H": int(H), "dt_sim": dt_sim, "model": getattr(model, "name", type(model).__name__)}
        if warm_start != "ref":          # the default leaves the config hash of existing rows unchanged
            row_cfg["warm_start"] = warm_start
        if planner_name != DEFAULT_PLANNER:   # L-10h: likewise, Python rows keep their config hashes
            row_cfg["planner_impl"] = planner_name
        if ref_cfg is not None:          # L-27: only when on, so GP rows keep their config hashes
            row_cfg["reference"] = dict(ref_cfg)
        plant_note = ""
        if plant_arm is not None:        # L-13b: only when on, so existing rows' config hashes are unchanged
            row_cfg["plant"] = {"randomise": plant_arm["randomise"]}
            ratio = float(plant_arm["plant_mass"]) / float(plant_arm["nominal_mass"])
            plant_note = (f"; plant={plant_arm['randomise']}; plant_draw={int(plant_arm['draw'])}"
                          f"; plant_mass_ratio={ratio:.4f}; a_ref_belief={plant_arm['belief']}"
                          f"; max_hold_ticks={max_hold_ticks(ptick, replan_ticks)}")
        nums = lambda v: None if v is None or (isinstance(v, float) and math.isnan(v)) else v  # noqa: E731
        Smean = float(np.mean(calls["S_used"])) if len(calls["tick"]) else None
        Umean = float(np.mean(calls["U_used"])) if len(calls["tick"]) else None
        row = {"kind": "episode", "seed": int(seed), "device": device_name, "device_mode": device_mode,
               "model": getattr(model, "name", type(model).__name__), "policy": f"{policy.name}/{miss_policy}",
               "clock": clock.mode, "contention": contention,
               "ref_id": ref_id if ref_id is not None else f"gp{getattr(ref, 'seed', '')}",
               "S": Smean, "U": Umean, "B": met["B"], "lambda": nums(met["Lambda"]),
               "miss_rate": nums(met["miss_rate"]), "rmse_pos": met["rmse_pos"],
               "rmse_att": met["rmse_att"], "p50": nums(met["p50"]), "p95": nums(met["p95"]),
               "p99": nums(met["p99"]), "j_per_s": j_per_s, "wall_s": wall_s,
               "trace_path": str(log_path) if log_path is not None else "",
               # "; " after the caller's notes, so their last key=value stays clean (a REPLAY row's
               # protocol_replayed=devpoint-v0 used to parse as "devpoint-v0 rmse_att in deg")
               "notes": (notes.strip().rstrip(";").rstrip() + "; " if notes.strip() else "")
                        + f"rmse_att in deg; run_hist={met['run_hist']}; "
                        f"stale_frac={met['stale_frac']:.3f}; " + _crash.notes_fields(crash)
                        + (f"; loop_unix0={info['loop_unix0']:.3f}; loop_unix1={info['loop_unix1']:.3f}"
                           f"; plant_impl=numpy; sim_overruns={info.get('sim_overruns', '')}"   # A4 / D-064
                           if "loop_unix1" in info else "")
                        + plant_notes(info)
                        + _cuda_notes(planner, info) + stage_notes(planner, info)
                        + ("; fast_step=1" if cfg.fast_step else "")
                        + ("; trt_sync=0" if getattr(planner, "fast_trt_nosync", False) else "")
                        + power_note + plant_note + neighbour_note
                        + (f"; planner_nonfinite_tick={info['planner_nonfinite_tick']}"
                           if "planner_nonfinite_tick" in info else "")
                        + f"; planner={planner_name}"}       # L-10h: the planner stack, on every row
        res.manifest_row = _manifest.append_row(row, manifest_path, cfg=row_cfg)
    return res


def plant_notes(info: dict) -> str:
    """The LIVE plant process's realised rate and step times as notes (``""`` for non-LIVE rows, which charge a
    trace); ``plant_impl`` and ``sim_overruns`` are written beside ``loop_unix`` (module docstring "Plant timing")."""
    if not info.get("live") or "plant_rt" not in info:
        return ""
    return (f"; plant_rt={info['plant_rt']:.3f}; plant_step_p50_s={info['plant_step_p50_s']:.5f}"
            f"; plant_step_p95_s={info['plant_step_p95_s']:.5f}; plant_step_max_s={info['plant_step_max_s']:.5f}")


def _episode_power(power, info: dict) -> tuple[float | None, str]:
    """(mean board W over the closed-loop window or None, notes fragment); module docstring."""
    if power is None or "loop_perf0" not in info:
        return None, ""
    t0, t1 = info["loop_perf0"], info["loop_perf1"]
    n_in = sum(1 for t, _ in list(power.samples) if t0 <= t <= t1)
    w = power.mean_power_w(t0, t1) if n_in else None
    if w is None or not math.isfinite(w) or w <= 0:
        return None, ""
    return float(w), f"; power_source={getattr(power, 'source', 'tegrastats')}; power_n={n_in}"


# ---- non-LIVE (REPLAY / CONSTANT / QUANTILE / any offline Clock)


def _run_trace(*, model, planner, cfg, policy, budget, clock, plan_ref, params, x0, n, rt,
               miss_policy, deadline_s, H, hover, dt_sim, sim_cpus, ctrl_cpus, warm_start="ref", arm=None):
    sim = QuadSim(params, dt_sim=dt_sim)
    x = sim.reset(torch.as_tensor(x0))
    xs = np.empty((n + 1, 18))
    acts = np.empty((n, 4))
    ptick = np.empty(n)
    xs[0] = x[0].numpy()
    calls = {"tick": [], "latency_s": [], "S_used": [], "U_used": [], "deadline_met": []}
    cur_act, cur_tick = None, -1
    pending = None            # (arrive_tick, actions, plan_tick)
    last_a = torch.as_tensor(hover)
    last_call_tick = None
    call = 0
    anytime = bool(budget.anytime)
    hover_t = last_a
    info: dict[str, Any] = {"live": False}
    for k in range(n):
        adopted = False
        if pending is not None and pending[0] <= k:
            _, cur_act, cur_tick = pending
            pending, adopted = None, True
        if pending is None and k % rt == 0 and "planner_nonfinite_tick" not in info:
            x_hist, a_hist = build_history(xs, acts, k, H, hover)
            U = int(budget.U)
            if anytime:
                S = clock.samples_fit(call, policy.plan_deadline(deadline_s), U, int(budget.S), int(cfg.chunk))
                pol = Fixed(S, U)
            else:
                pol = policy
            planner.shift_steps = 1 if last_call_tick is None else max(1, (k - last_call_tick) // STEP_TICKS)
            if last_call_tick is None and warm_start == "hover":
                seed_hover_warm_start(planner, hover, max(U, int(cfg.U)))
            try:
                plan, pinfo = planner.plan(x_hist, a_hist, _call_window(plan_ref, k, U, a_hist, H, arm, info), None, pol)
            except FloatingPointError:
                # A2 (2026-11-19): every rollout cost non-finite (the state has left the model's range). Stop
                # replanning; the plant runs out on the last plan and the L-37 rule judges the logged ticks.
                info["planner_nonfinite_tick"] = int(k)
            else:
                plan = plan.detach().cpu()   # the plant is on the CPU; the copy is outside the measured call
                measured = pinfo.t_end - pinfo.t_start
                lat = _charged_latency(clock, call, measured, pinfo.S_used, pinfo.U_used)
                if lat < 0 or not math.isfinite(lat):
                    raise ValueError(f"clock charged an invalid latency {lat}")
                arrive = k + int(math.ceil(lat / TICK_DT - 1e-9))
                calls["tick"].append(k)
                calls["latency_s"].append(lat)
                calls["S_used"].append(pinfo.S_used)
                calls["U_used"].append(pinfo.U_used)
                calls["deadline_met"].append(bool(lat <= deadline_s + 1e-12))
                _observe(policy, pinfo, lat, bool(lat <= deadline_s + 1e-12))
                last_call_tick = k
                call += 1
                if arrive <= k:
                    cur_act, cur_tick, adopted = plan, k, True
                else:
                    pending = (arrive, plan, k)
        a = select_action(miss_policy, cur_act, cur_tick, adopted, k, last_a)
        a = sim.clamp_action(torch.as_tensor(a)[None])[0]
        last_a = a
        acts[k] = a.numpy()
        ptick[k] = cur_tick if cur_act is not None else -1
        xs[k + 1] = sim.step(a, TICK_DT)[0].numpy()
    return xs, acts, ptick, calls, info


# ---- LIVE


def _run_live(*, model, planner, cfg, policy, budget, clock, plan_ref, params, x0, n, rt,
              miss_policy, deadline_s, H, hover, dt_sim, sim_cpus, ctrl_cpus, warm_start="ref", arm=None):
    import multiprocessing as mp
    from multiprocessing import shared_memory
    Umax = max(int(budget.U), int(cfg.U))
    size = 8 * (_HDR_N + Umax * 4 + (n + 1) * 18 + n * 4 + n)
    shm = shared_memory.SharedMemory(create=True, size=size)
    v = _Views(shm.buf, n, Umax)
    v.hdr[:] = 0.0
    v.hdr[_H_TICK] = -1.0
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_sim_worker, args=(shm.name, n, Umax, params, x0, rt, miss_policy,
                                                 dt_sim, list(sim_cpus) if sim_cpus else None))
    old_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    old_threads = torch.get_num_threads()
    calls = {"tick": [], "latency_s": [], "S_used": [], "U_used": [], "deadline_met": []}
    info: dict[str, Any] = {"live": True}
    try:
        proc.start()
        t0 = time.perf_counter()
        while v.hdr[_H_READY] == 0.0:
            if not proc.is_alive() or time.perf_counter() - t0 > 120:
                raise RuntimeError("plant process failed to start")
            time.sleep(5e-3)
        ctrl = pin_cpus(ctrl_cpus, "controller")
        if ctrl:
            torch.set_num_threads(len(ctrl))
        sim_mask = int(v.hdr[_H_AFF_SIM])
        info["affinity"] = {"ctrl": ctrl, "sim": [c for c in range(64) if sim_mask >> c & 1] or None}
        # warm-up plan (excluded from the log): first-call overheads must not be charged
        planner.reset()
        xh0, ah0 = build_history(v.xlog[:1].copy(), np.zeros((0, 4)), 0, H, hover)
        planner.plan(xh0, ah0, ref_window(plan_ref, 0, int(budget.U)), None, Fixed(min(int(budget.S), int(cfg.chunk)), int(budget.U)))
        planner.plan(xh0, ah0, ref_window(plan_ref, 0, int(budget.U)), None, Fixed(int(budget.S), int(budget.U)))  # full-S allocations too
        fast = bool(getattr(planner.cfg, "fast_step", False))
        if fast and budget.anytime:
            # L-53: the fast step's Fixed calls capture one fused graph, not the anytime chunk graphs (full chunk
            # and remainder): capture those here too, without a deadline, and keep the chunk-cost EWMA as it was
            ewma = dict(planner.chunk_cost_s)
            planner.plan(xh0, ah0, ref_window(plan_ref, 0, int(budget.U)), None, policy)
            planner.chunk_cost_s = ewma
        planner.reset()
        if fast:
            nb = policy.budget(cfg)
            planner.prefetch(int(nb.S), int(nb.U))  # L-53: the first call's noise, before the episode clock
        v.hdr[_H_START] = time.perf_counter() + 0.05
        info["loop_perf0"] = float(v.hdr[_H_START])  # L-21b: the same window on perf_counter (power)
        info["loop_unix0"] = time.time() + 0.05      # P-04: closed-loop window, for external power logs
        v.hdr[_H_GO] = 1.0
        call, next_k, last_call_tick = 0, 0, None
        while next_k < n:
            k = next_k
            while v.hdr[_H_TICK] < k:
                if v.hdr[_H_ERR] or not proc.is_alive():
                    raise RuntimeError("plant process died")
                time.sleep(2e-4)
            t_si = time.perf_counter()     # L-46 stage "state_in" (shared-memory read)
            x_hist, a_hist = build_history(v.xlog[:k + 1].copy(), v.alog[:k].copy(), k, H, hover)
            state_in = time.perf_counter() - t_si
            planner.shift_steps = 1 if last_call_tick is None else max(1, (k - last_call_tick) // STEP_TICKS)
            if last_call_tick is None and warm_start == "hover":
                seed_hover_warm_start(planner, hover, max(int(budget.U), int(cfg.U)))
            try:
                plan, pinfo = planner.plan(x_hist, a_hist, _call_window(plan_ref, k, int(budget.U), a_hist, H, arm, info),
                                           policy.plan_deadline(deadline_s) if budget.anytime else None, policy)
            except FloatingPointError:
                # A2 (2026-11-19): every rollout cost non-finite. On the Orin GPU at Lambda ~ 16 a crashed plant
                # drifts until every rollout overflows, and the error used to drop the episode (no row), which
                # removed crashes from L3. Stop replanning; the plant runs out on the last plan, and the L-37 rule
                # judges the logged ticks as for any episode (crash.py: a harness exception is still not a crash).
                info["planner_nonfinite_tick"] = int(k)
                break
            d2h = None
            if plan.is_cuda:
                # P-04: a CUDA plan must reach host memory before the plant can use it, so the
                # device-to-host copy is charged to the call (CPU plans are measured as before)
                arr = plan.detach().cpu().numpy()
                measured = time.perf_counter() - pinfo.t_start
                d2h = measured - (pinfo.t_end - pinfo.t_start)
                info.setdefault("tail_s", []).append(d2h)
            else:
                arr = plan.numpy()
                measured = pinfo.t_end - pinfo.t_start
            lat = float(clock.plan_latency(measured, call))
            t_ao = time.perf_counter()     # L-46 stage "action_out" (seqlock write of the plan)
            v.hdr[_H_SEQ] += 1.0
            v.plan[:arr.shape[0]] = arr
            v.hdr[_H_PLANU] = float(arr.shape[0])
            v.hdr[_H_PLANTICK] = float(k)
            v.hdr[_H_SEQ] += 1.0
            rec = _stage_record(getattr(planner, "last_stages", None), lat, d2h, state_in,
                                time.perf_counter() - t_ao)
            if rec is not None:
                info.setdefault("stages", []).append(rec)
            met = bool(lat <= deadline_s + 1e-12)
            calls["tick"].append(k)
            calls["latency_s"].append(lat)
            calls["S_used"].append(pinfo.S_used)
            calls["U_used"].append(pinfo.U_used)
            calls["deadline_met"].append(met)
            _observe(policy, pinfo, lat, met)
            if fast:
                t_pf = time.perf_counter()     # L-53 stage "prefetch": next call's noise, outside the latency
                nb = policy.budget(cfg)
                planner.prefetch(int(nb.S), int(nb.U))
                if rec is not None:
                    rec["prefetch"] = time.perf_counter() - t_pf
            last_call_tick = k
            call += 1
            cur = int(v.hdr[_H_TICK])
            next_k = -(-max(cur, k + 1) // rt) * rt
        info["loop_unix1"] = time.time()
        info["loop_perf1"] = time.perf_counter()
        t0 = time.perf_counter()
        while v.hdr[_H_DONE] == 0.0:
            if time.perf_counter() - t0 > 60:
                raise RuntimeError("plant process did not finish")
            time.sleep(1e-3)
        if v.hdr[_H_ERR]:
            raise RuntimeError("plant process raised")
        xs, acts, ptick = v.xlog.copy(), v.alog.copy(), v.ptick.copy()
        info["sim_overruns"] = int(v.hdr[_H_OVERRUN])
        # the plant's realised rate (simulated s / wall s from the start of tick 0 to the start of tick n-1;
        # exactly 1.00 when every tick started on schedule) and step cost (module docstring "Plant timing")
        t_start, t_end = float(v.hdr[_H_START]), float(v.hdr[_H_T_END])
        info["plant_rt"] = ((n - 1) * TICK_DT) / (t_end - t_start) if n > 1 and t_end > t_start else float("nan")
        info["plant_step_p50_s"] = float(v.hdr[_H_STEP_P50])
        info["plant_step_p95_s"] = float(v.hdr[_H_STEP_P95])
        info["plant_step_max_s"] = float(v.hdr[_H_STEP_MAX])
    finally:
        if proc.is_alive():
            proc.join(timeout=5)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        if old_aff is not None and hasattr(os, "sched_setaffinity"):
            os.sched_setaffinity(0, old_aff)
        torch.set_num_threads(old_threads)
        del v
        try:
            shm.close()
        finally:
            shm.unlink()   # never leave a /dev/shm segment behind
    return xs, acts, ptick, calls, info


# --------------------------------------------------------------------------- CLI


def apply_overrides(cfg: dict, sets) -> dict:
    """Apply ``["a.b=3", ...]`` to a nested config dict (values parsed as YAML scalars/lists)."""
    import yaml
    for item in sets or ():
        key, _, val = item.partition("=")
        if not key or not _:
            raise ValueError(f"--set expects key=value, got {item!r}")
        d = cfg
        parts = key.split(".")
        for p_ in parts[:-1]:
            d = d.setdefault(p_, {})
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


def neighbour_notes(neighbour, summaries) -> str:
    """Notes fragment of a stopped neighbour (L-27); raises when it left no summary (it died mid-episode)."""
    if not summaries:
        raise RuntimeError(f"perception neighbour {getattr(neighbour, 'label', '?')!r} left no summary "
                           "(it died during the episode): the row would claim contention that did not run")
    sm = summaries[0]
    cpus = sm.get("cpus")
    return (f"; neighbour={getattr(neighbour, 'label', 'gpu_vit')}; neighbour_device={sm.get('device', '')}"
            f"; neighbour_hz={float(sm.get('achieved_hz', float('nan'))):.2f}"
            f"; neighbour_p50_s={float(sm.get('p50_latency_s', float('nan'))):.5f}"
            + (f"; neighbour_cpus={','.join(str(int(c_)) for c_ in cpus)}" if cpus else "")
            + (f"; neighbour_size={sm['size']}" if sm.get("size", "s") != "s" else ""))   # tiny: tests only


def reference_spec(c: dict) -> dict | None:
    """The resolved ``reference:`` block of a config (L-27, PREREG A4), or None when absent or null."""
    rc = c.get("reference")
    if rc is None:
        return None
    from latmpc.sim.refgen import LEMNISCATE_DEFAULTS
    if (not isinstance(rc, dict) or rc.get("kind") not in REFERENCE_KINDS
            or not set(rc) <= {"kind", *LEMNISCATE_DEFAULTS}):
        raise ValueError(f"reference: expects {{kind: one of {REFERENCE_KINDS}, "
                         f"{', '.join(LEMNISCATE_DEFAULTS)}}}, got {rc!r}")
    if c.get("kernels") is not None:
        raise ValueError("reference: and kernels: are exclusive (kernels: picks a GP reference)")
    return {"kind": rc["kind"], **{k: float(rc.get(k, v)) for k, v in LEMNISCATE_DEFAULTS.items()}}


def episode_reference(c: dict, n_ref: int, nom: QuadParams):
    """The episode's reference and its label for the manifest notes (L-47).

    ``kernels:`` in the config is either a mapping ``axis -> [[period, length_scale, sigma], ...]``
    (label ``config``) or the string ``default`` (``DEFAULT_KERNELS``, mean speed 0.34 m/s: the
    references every LIVE row flew before L-47, kept so those rows reproduce). Without the key the
    reference uses ``CALIBRATED_KERNELS`` (label ``calibrated``, 2.0 m/s, D-024 c), the references
    the training data and the G1 smoke fly. A ``reference: {kind: lemniscate, ...}`` block (L-27,
    :func:`reference_spec`) gives :func:`latmpc.sim.refgen.lemniscate_reference` instead (label ``lemniscate``).
    """
    from latmpc.sim.refgen import CALIBRATED_KERNELS, DEFAULT_KERNELS, gp_reference, lemniscate_reference

    spec = reference_spec(c)
    if spec is not None:
        return lemniscate_reference(int(c.get("ref_seed", 0)), n_ref, speed=spec["speed"], period=spec["period"],
                                    ramp_s=spec["ramp_s"], params=nom, dt=TICK_DT), spec["kind"]
    k = c.get("kernels")
    if k is None:
        kernels, label = CALIBRATED_KERNELS, "calibrated"
    elif isinstance(k, str):
        if k.strip().lower() != "default":
            raise ValueError(f"kernels: {k!r}: a string must be 'default'; give a mapping otherwise")
        kernels, label = DEFAULT_KERNELS, "default"
    else:
        kernels, label = k, "config"
    return gp_reference(int(c.get("ref_seed", 0)), n_ref, kernels, params=nom, dt=TICK_DT), label


def run_from_config(path: str | Path, manifest_path: str | Path | None = None,
                    log_dir: str | Path | None = None, overrides=None,
                    power: PowerSampler | None = None, neighbour=None) -> EpisodeResult:
    """Run the episode described by a YAML config (``configs/episode_smoke.yaml``).

    ``clock.mode`` is LIVE / REPLAY / CONSTANT / QUANTILE; non-LIVE modes take either
    ``clock.trace`` (a trace CSV) or ``clock.synth`` (kwargs of
    :func:`latmpc.runtime.inject.from_envelope`: ``n, lam, m, mean_run, seed``). The model
    is the exact simulator model (``ExactQuadModel``, nominal platform) unless the config has a
    ``model:`` block (``kind`` exact | nominal | jepa | pred_gru, ``ckpt``, ``backend`` torch |
    onnxruntime | tensorrt, ``precision``, ``U``; see :mod:`latmpc.runtime.model_factory`).
    ``device`` (default cpu) is the planner's torch device; ``device_name`` / ``device_mode`` are
    manifest labels, as is ``contention`` (P-04: a label only, e.g. ``gpu-vit30``; the stress
    neighbour itself is started by the caller, ``latmpc.runtime.stress``).
    ``overrides`` is a list of ``dotted.key=value`` edits (CLI ``--set``).
    An optional top-level ``notes`` string (``key=value; key=value``) is copied into the row's notes,
    so a protocol can mark its rows. ``kernels:`` picks the reference (:func:`episode_reference`;
    ``CALIBRATED_KERNELS`` without it), and the row's notes say which (``ref_kernels=``).
    Nothing is appended to a manifest unless ``manifest_path`` is given. ``power`` (``PowerSampler |
    None``) is passed to :func:`run_episode` (LIVE only: ``j_per_s``).
    An optional top-level ``plant: {randomise: table1}`` (L-13b, off when absent or null) flies the Table I
    plant draw of the episode seed (module docstring "Randomised plant").
    An optional top-level ``planner: python | cpp`` (L-10h; absent = ``python``) picks the planner stack (module
    docstring "Planner stack"); ``cpp`` with a model other than ``exact`` / ``nominal`` on the torch backend is
    refused before the model is built.
    An optional top-level ``reference: {kind: lemniscate, speed, period, ramp_s}`` (L-27, off when absent or null)
    flies the figure-eight reference; ``neighbour`` is a started perception neighbour, required (and only allowed)
    for a LIVE config whose ``contention`` is in :data:`NEIGHBOUR_LABELS` (module docstring "Escalation reference").
    """
    import yaml
    from latmpc.plan.sched import Anytime
    from latmpc.runtime import clock as ck
    from latmpc.runtime import model_factory
    from latmpc.runtime import inject
    from latmpc.sim.quad import load_nominal

    c = apply_overrides(yaml.safe_load(Path(path).read_text()), overrides)
    nom = load_nominal()
    m = dict(c.get("mppi", {}))
    for key in ("sigma", "Q", "R"):
        if key in m:
            m[key] = tuple(m[key])
    cfg = MPPIConfig(**m)
    pol = c.get("policy", {"kind": "fixed", "S": cfg.S, "U": cfg.U})
    policy = (Anytime(pol["U"], pol.get("S_max"), pol.get("deadline_s")) if pol["kind"] == "anytime"
              else Fixed(pol["S"], pol["U"]))
    cc = c.get("clock", {"mode": "CONSTANT", "synth": {"n": 100, "lam": 0.8, "m": 0.02, "mean_run": 2.0}})
    if cc["mode"].upper() == "LIVE":
        clock = ck.LiveClock()
    else:
        tr = cc["trace"] if "trace" in cc else inject.from_envelope(**cc["synth"])
        clock = ck.make_clock(cc["mode"], tr, **({"q": cc["q"]} if "q" in cc else {}))
    T_s = float(c.get("T_s", 2.0))
    n_ref = int(round(T_s / TICK_DT)) + STEP_TICKS * (int(pol["U"]) + 2) + 1
    ref, ref_kernels = episode_reference(c, n_ref, nom)
    ref_spec = reference_spec(c)
    contention = str(c.get("contention") or "")
    if neighbour is not None and (contention not in NEIGHBOUR_LABELS or cc["mode"].upper() != "LIVE"):
        raise ValueError(f"a neighbour runs only beside a LIVE cell labelled one of {NEIGHBOUR_LABELS}; "
                         f"got contention={contention!r}, clock={cc['mode']!r}")
    if neighbour is None and contention in NEIGHBOUR_LABELS and cc["mode"].upper() == "LIVE":
        raise ValueError(f"contention {contention!r} on a LIVE cell needs a running neighbour (latmpc.sweep starts "
                         "it); refusing to write a row that claims contention which did not run")
    device = c.get("device", "cpu")
    mcfg = dict(c.get("model") or {"kind": "exact"})
    if mcfg.get("kind", "exact") in ("exact", "nominal"):
        mcfg.setdefault("dt_sim", float(c.get("model_dt_sim", 0.025)))
    mcfg.setdefault("U", int(pol["U"]))
    planner = check_planner(str(c.get("planner") or DEFAULT_PLANNER))
    if planner == "cpp" and (mcfg.get("kind", "exact") not in CPP_MODEL_KINDS
                             or mcfg.get("backend", "torch") != "torch"):
        raise ValueError(f"planner: cpp supports model.kind {CPP_MODEL_KINDS} on the torch backend only, got "
                         f"kind={mcfg.get('kind', 'exact')!r} backend={mcfg.get('backend', 'torch')!r}; learned "
                         "models need the C++ TensorRT runner (L-10g)")
    params, plant_arm = nom, None
    if c.get("plant") is not None:                 # L-13b: the randomised-plant arm (module docstring)
        pc = c["plant"]
        rnd = pc.get("randomise") if isinstance(pc, dict) else None
        if rnd not in PLANT_RANDOMISE or set(pc) != {"randomise"}:
            raise ValueError(f"plant: expects {{randomise: one of {PLANT_RANDOMISE}}}, got {pc!r}")
        from latmpc.plan.tune import draw_plant
        params = draw_plant(int(c.get("seed", 0)), nom)
        kind = mcfg.get("kind", "exact")
        plant_arm = {"randomise": rnd, "draw": int(c.get("seed", 0)), "plant_mass": float(params.mass),
                     "nominal_mass": float(nom.mass),
                     "belief": {"exact": "plant", "nominal": "nominal"}.get(kind, "mhat")}
    model = (model_factory.build(mcfg, device) if plant_arm is None
             else model_factory.build(mcfg, device, plant_params=params))
    untrained = mcfg.get("kind") in ("jepa", "pred_gru") and not mcfg.get("ckpt")
    extra = str(c.get("notes") or "").strip().rstrip(";").strip()   # optional ``notes:``: ``key=value; key=value``
    notes = (f"config={Path(path).name}" + (f"; {extra}" if extra else "")
             + ("; untrained=1 (no ckpt: timing only, tracking numbers are not results)" if untrained else ""))
    b = getattr(model, "action_bounds", None)      # L-45: the bounds MPPI clamps samples to ("none": unclamped)
    notes += "; action_bounds=" + ("none" if b is None else f"{float(b[0]):g}..{float(b[1]):g}")
    notes += f"; ref_kernels={ref_kernels}"        # L-47: rows before it flew DEFAULT_KERNELS (0.34 m/s)
    if mcfg.get("ckpt") and "ckpt=" not in extra:
        notes += f"; ckpt={mcfg['ckpt']}"     # P-04: which trained checkpoint (several seeds per model)
    log_path = None if log_dir is None else Path(log_dir) / f"{c.get('name', 'episode')}_{c.get('seed', 0)}.csv"
    return run_episode(model, cfg, policy, clock, ref, params, miss_policy=c.get("miss_policy", "shift"),
                       seed=int(c.get("seed", 0)), T_s=T_s, replan_ticks=int(c.get("replan_ticks", 5)),
                       deadline_s=float(c.get("deadline_s", DEADLINE_S)), H=int(c.get("H", 10)),
                       dt_sim=float(c.get("dt_sim", 1e-3)), manifest_path=manifest_path,
                       log_path=log_path, device=device, device_name=c.get("device_name", "cpu"),
                       device_mode=c.get("device_mode", ""), notes=notes,
                       contention=contention,
                       sim_cpus=c.get("sim_cpus"), ctrl_cpus=c.get("ctrl_cpus"),
                       warm_start=str(c.get("warm_start", "ref")), power=power, plant_arm=plant_arm,
                       planner=planner, ref_id=None if ref_spec is None else f"lem{int(c.get('ref_seed', 0))}",
                       ref_cfg=ref_spec, neighbour=neighbour)


if __name__ == "__main__":  # pragma: no cover
    import argparse
    import json
    ap = argparse.ArgumentParser(description="Run one closed-loop episode from a YAML config")
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", default=None, help="manifest CSV to append one episode row to")
    ap.add_argument("--log-dir", default=None)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set policy.S=256 --set device_mode=MAXN (repeatable)")
    a = ap.parse_args()
    out = run_from_config(a.config, a.manifest, a.log_dir, overrides=a.set)
    print(json.dumps(out.metrics, default=str))
