"""L-10fa / L-10fb: C++ MPPI core (``latmpc_cpp``) against the Python reference planner (CPU, float64).

* rollout parity: the C++ NominalPhysics Rollout vs ExactQuadModel.rollout (same params, dt, dt_sim);
* so3_log parity (generic, small-angle and near-pi branches);
* plan parity, Fixed budget, identical noise (draw_noise is shared): CppMPPI.plan vs MPPI.plan over
  call sequences with shifted warm starts, for wrench/motor noise, cost_norm on/off, with/without a_ref;
* both miss policies (shift, hold): the loop's trace runner (``runtime.loop._run_trace``) driven by each
  planner with a charged latency that makes calls miss and skip boundaries; executed actions must match;
  plus the C++ select_action against the Python one;
* L-10fb Anytime parity (identical noise): a budget large enough to finish (deadline None and a long one),
  and an early stop at the same chunk count. The early stop is made deterministic by an injected clock on
  the Python side (``latmpc.plan.mppi.time`` patched with a fake perf_counter) and the C++ wrapper's
  ``stop_after_chunks`` hook set to the chunk count Python reached; the real time rule of the C++ core is
  checked separately (a preset chunk-cost EWMA larger than the deadline stops both after chunk 1, no mocks);
  both miss policies through the loop's trace runner with each planner driven in Anytime mode;
* L-10fa critic notes: motor-noise soft weighting, action_bounds == params.a_min/a_max, select_action
  argument checks, FloatingPointError for a NaN / det <= 0 attitude, the source hash against a stale module.

Tolerance 1e-5 (abs on actions/states, rel on costs). Skipped (unittest skip) when the module is not built
(build: experiments/latent-mpc/cpp/README.md).
"""

import dataclasses
import types
import unittest
from unittest import mock

import numpy as np
import torch

from latmpc.plan import MPPI, Anytime, ExactQuadModel, Fixed, MPPIConfig, PlanInfo
from latmpc.plan import cpp as cppw
from latmpc.plan import mppi as mppi_mod
from latmpc.sim import load_nominal
from latmpc.utils import so3_exp, so3_log

NOM = load_nominal()
DT = torch.float64
TOL = 1e-5
H = 10

needs_cpp = unittest.skipIf(cppw.latmpc_cpp is None, cppw.UNAVAILABLE_REASON or "latmpc_cpp not available")


def rand_rot(g, scale):
    return so3_exp(torch.as_tensor(g.normal(0.0, scale, 3)))


def rand_state(g, att_scale=0.3):
    x = torch.zeros(18, dtype=DT)
    x[0:3] = torch.as_tensor(g.normal(0, 0.5, 3))
    x[3:6] = torch.as_tensor(g.normal(0, 1.0, 3))
    x[6:15] = rand_rot(g, att_scale).reshape(9)
    x[15:18] = torch.as_tensor(g.normal(0, 0.5, 3))
    return x


def inputs(seed, U=8, with_aref=True):
    g = np.random.default_rng(seed)
    x = rand_state(g)
    x_hist = x.expand(H, 18).clone()
    a_hist = torch.as_tensor(NOM.hover_thrust() + g.normal(0, 0.5, (H, 4)))
    x_ref = torch.stack([rand_state(g, 0.2) for _ in range(U - 2)])   # shorter: last row repeated
    if not with_aref:
        return x_hist, a_hist, x_ref
    a_ref = torch.as_tensor(NOM.hover_thrust() + g.normal(0, 0.3, (U + 3, 4)))  # longer: cut
    return x_hist, a_hist, {"x_ref": x_ref, "a_ref": a_ref}


@needs_cpp
class TestRolloutParity(unittest.TestCase):
    def test_nominal_rollout_matches_exact_model(self):
        g = np.random.default_rng(1)
        for dt_sim in (5e-3, 1e-2):
            m = ExactQuadModel(NOM, dt_sim=dt_sim)
            c = cppw.cpp_rollout_model(m)
            n, U = 12, 9
            x0 = rand_state(g, 0.6)
            x_hist = x0.expand(H, 18).clone()
            a_hist = torch.as_tensor(NOM.hover_thrust() + g.normal(0, 2.0, (H, 4)))
            a_fut = torch.as_tensor(g.uniform(-2.0, NOM.a_max + 2.0, (n, U, 4)))   # some out of bounds
            ref = m.rollout(x_hist.expand(n, -1, -1).contiguous(), a_hist.expand(n, -1, -1).contiguous(), a_fut)
            got = torch.from_numpy(c.rollout(x_hist.numpy(), a_hist.numpy(), a_fut.numpy()))
            err = float((got - ref).abs().max())
            self.assertLess(err, TOL, f"dt_sim={dt_sim}: max |d| {err:.3g}")
            self.assertEqual(c.substeps, int(round(0.05 / dt_sim)))

    def test_so3_log_branches(self):
        g = np.random.default_rng(2)
        vecs = [g.normal(0, 1, 3) for _ in range(5)] + [np.array([1e-6, -2e-6, 3e-6]), np.zeros(3)]
        for ax in (np.array([1.0, 0, 0]), np.array([0.3, -0.8, 0.5])):
            ax = ax / np.linalg.norm(ax)
            vecs += [ax * (np.pi - 1e-3), ax * (np.pi - 5e-3)]
        for v in vecs:
            R = so3_exp(torch.as_tensor(v))
            want = so3_log(R).numpy()
            got = cppw.latmpc_cpp.so3_log(R.numpy())
            self.assertLess(float(np.abs(got - want).max()), 1e-9, f"v={v}")


@needs_cpp
class TestPlanParity(unittest.TestCase):
    def _pair(self, cfg, model=None):
        model = model or ExactQuadModel(NOM)
        return MPPI(model, cfg), cppw.CppMPPI(model, cfg)

    def _compare_calls(self, cfg, seeds, shifts, with_aref=True, label=""):
        py, cc = self._pair(cfg)
        worst = 0.0
        for call, (s, k) in enumerate(zip(seeds, shifts)):
            py.shift_steps = cc.shift_steps = k
            args = inputs(s, cfg.U, with_aref)
            ua, ia = py.plan(*args)
            ub, ib = cc.plan(*args)
            self.assertIsInstance(ib, PlanInfo)
            self.assertEqual(tuple(ub.shape), tuple(ua.shape))
            self.assertEqual(ub.dtype, ua.dtype)
            self.assertEqual((ib.S_used, ib.U_used, ib.chunks_done, ib.deadline_met),
                             (ia.S_used, ia.U_used, ia.chunks_done, ia.deadline_met))
            err = float((ub - ua).abs().max())
            worst = max(worst, err)
            self.assertLess(err, TOL, f"{label} call {call}: max |d| {err:.3g}")
            for f in ("cost_min", "cost_mean"):
                a, b = getattr(ia, f), getattr(ib, f)
                self.assertLess(abs(a - b), TOL * max(1.0, abs(a)), f"{label} call {call} {f}: {a} vs {b}")
            self.assertLess(float((cc._u_prev - py._u_prev).abs().max()), TOL)
        return worst

    def test_fixed_parity_variants(self):
        base = MPPIConfig(S=48, U=8, use_cuda_graphs=False, seed=3)
        variants = {
            "wrench/norm": base,
            "motor/norm": dataclasses.replace(base, noise_space="motor"),
            "wrench/raw lam=100": dataclasses.replace(base, cost_norm=False, lam=100.0),
            "wrench/norm sigma_scale=2": dataclasses.replace(base, sigma_scale=2.0),
            # L-10fa critic: motor noise with soft weights (cost_norm on, lam 1 => weights spread over samples)
            "motor/norm lam=1 (soft)": dataclasses.replace(base, noise_space="motor", lam=1.0),
            "motor/raw lam=100": dataclasses.replace(base, noise_space="motor", cost_norm=False, lam=100.0),
        }
        for label, cfg in variants.items():
            with self.subTest(label):
                self._compare_calls(cfg, seeds=(10, 11, 12, 13), shifts=(1, 1, 3, 20), label=label)
        with self.subTest("no a_ref"):
            self._compare_calls(base, seeds=(20, 21, 22), shifts=(1, 2, 1), with_aref=False, label="no a_ref")

    def test_reset_seed_policy_and_warm_start_setter(self):
        cfg = MPPIConfig(S=32, U=6, use_cuda_graphs=False, seed=0)
        py, cc = self._pair(cfg)
        args = inputs(5, 6)
        for p in (py, cc):
            p.plan(*args)
            p.reset(seed=7)
            p._u_prev = torch.full((7, 4), NOM.hover_thrust(), dtype=DT)   # seed_hover_warm_start
        pol = Fixed(24, 9)                                                # policy overrides cfg (S, U)
        ua, ia = py.plan(*inputs(6, 9), None, pol)
        ub, ib = cc.plan(*inputs(6, 9), None, pol)
        self.assertEqual((ib.S_used, ib.U_used), (24, 9))
        self.assertLess(float((ub - ua).abs().max()), TOL)

    def test_all_nonfinite_raises_and_keeps_warm_start(self):
        cfg = MPPIConfig(S=8, U=4, use_cuda_graphs=False)
        cc = cppw.CppMPPI(ExactQuadModel(NOM), cfg)
        x_hist, a_hist, ref = inputs(3, 4)
        cc.plan(x_hist, a_hist, ref)
        before = cc._u_prev.clone()
        bad = dict(ref, x_ref=torch.full_like(ref["x_ref"], float("nan")))
        with self.assertRaises(FloatingPointError):
            cc.plan(x_hist, a_hist, bad)
        self.assertTrue(torch.equal(cc._u_prev, before))


@needs_cpp
class TestMissPolicies(unittest.TestCase):
    def test_select_action_matches_loop(self):
        from latmpc.runtime.loop import select_action
        g = np.random.default_rng(4)
        plan = g.normal(size=(6, 4))
        last = g.normal(size=4)
        for pol in ("shift", "hold"):
            for adopted in (False, True):
                for k in range(0, 40, 3):
                    want = select_action(pol, plan, 2, adopted, k, last)
                    got = cppw.latmpc_cpp.select_action(pol, plan, 2, adopted, k, last, 5)
                    self.assertTrue(np.array_equal(got, np.asarray(want)), (pol, adopted, k))
            self.assertTrue(np.array_equal(cppw.latmpc_cpp.select_action(pol, None, -1, False, 3, last, 5), last))

    def test_closed_loop_trace_runner_both_policies(self):
        """Same loop, same CONSTANT latency (60 ms: misses and skipped boundaries, shift_steps 2..3)."""
        from latmpc.runtime import clock as ck
        from latmpc.runtime.loop import _budget_of, _run_trace
        from latmpc.sim.refgen import gp_reference
        n, U = 40, 6
        ref = gp_reference(1, n + 5 * U + 20, params=NOM, dt=0.01)
        cfg = MPPIConfig(S=24, U=U, use_cuda_graphs=False, seed=9)
        pol = Fixed(cfg.S, cfg.U)
        hover = np.full(4, NOM.hover_thrust())
        for miss in ("shift", "hold"):
            for warm in ("ref", "hover"):
                out = []
                for make in (MPPI, cppw.CppMPPI):
                    m = ExactQuadModel(NOM, dt_sim=0.025)
                    out.append(_run_trace(
                        model=m, planner=make(m, cfg), cfg=cfg, policy=pol, budget=_budget_of(pol, cfg),
                        clock=ck.ConstantClock(ck.Trace(np.array([0.06]))), plan_ref=ref, params=NOM,
                        x0=np.asarray(ref.x_ref[0]), n=n, rt=5, miss_policy=miss, deadline_s=0.01, H=H,
                        hover=hover, dt_sim=5e-3, sim_cpus=None, ctrl_cpus=None, warm_start=warm, arm=None))
                (xa, aa, pa, ca, _), (xb, ab, pb, cb, _) = out
                with self.subTest(miss=miss, warm=warm):
                    self.assertGreaterEqual(len(ca["tick"]), 3)
                    self.assertEqual(list(ca["tick"]), list(cb["tick"]))
                    self.assertTrue(np.array_equal(pa, pb))
                    err = float(np.abs(aa - ab).max())
                    self.assertLess(err, TOL, f"{miss}/{warm}: actions max |d| {err:.3g}")
                    self.assertLess(float(np.abs(xa - xb).max()), TOL)


class FakeClock:
    """Injected perf_counter for the Python planner: every read advances ``tick`` seconds."""

    def __init__(self, tick=1e-3):
        self.t, self.tick = 0.0, tick

    def perf_counter(self):
        self.t += self.tick
        return self.t


def py_plan_fake_clock(py, clock, *args):
    """MPPI.plan with ``latmpc.plan.mppi.time`` replaced by ``clock`` (deterministic Anytime stop)."""
    with mock.patch.object(mppi_mod, "time", types.SimpleNamespace(perf_counter=clock.perf_counter)):
        return py.plan(*args)


@needs_cpp
class TestAnytimeParity(unittest.TestCase):
    """Anytime: same samples (draw_noise), same chunks, same weighting over the samples that finished."""

    def _pair(self, cfg):
        model = ExactQuadModel(NOM)
        py = MPPI(model, cfg)
        py.stage_timers = False          # no extra clock reads (FakeClock counts reads)
        return py, cppw.CppMPPI(model, cfg)

    def _check(self, ua, ia, ub, ib, cc, py, label, met=True):
        self.assertEqual((ib.S_used, ib.U_used, ib.chunks_done), (ia.S_used, ia.U_used, ia.chunks_done), label)
        if met:
            self.assertEqual(ib.deadline_met, ia.deadline_met, label)
        self.assertEqual(ub.dtype, ua.dtype)
        err = float((ub - ua).abs().max())
        self.assertLess(err, TOL, f"{label}: max |d| {err:.3g}")
        for f in ("cost_min", "cost_mean"):
            a, b = getattr(ia, f), getattr(ib, f)
            self.assertLess(abs(a - b), TOL * max(1.0, abs(a)), f"{label} {f}: {a} vs {b}")
        self.assertLess(float((cc._u_prev - py._u_prev).abs().max()), TOL)
        self.assertEqual(len(cc.last_chunk_s), ib.chunks_done)
        self.assertEqual(cc.last_costs.shape, (ib.S_used,))
        self.assertAlmostEqual(float(np.min(cc.last_costs)), ib.cost_min, delta=1e-9 * max(1.0, abs(ib.cost_min)))
        return err

    def test_budget_large_enough_to_finish(self):
        base = MPPIConfig(S=44, U=8, chunk=8, use_cuda_graphs=False, seed=5)   # 5 full chunks + 4
        for label, cfg in {"wrench": base, "motor": dataclasses.replace(base, noise_space="motor"),
                           "wrench raw": dataclasses.replace(base, cost_norm=False, lam=100.0)}.items():
            for deadline in (None, 30.0):
                py, cc = self._pair(cfg)
                for call, (s, k) in enumerate(zip((30, 31, 32), (1, 2, 1))):
                    py.shift_steps = cc.shift_steps = k
                    args = inputs(s, cfg.U)
                    ua, ia = py.plan(*args, deadline, Anytime(cfg.U))
                    ub, ib = cc.plan(*args, deadline, Anytime(cfg.U))
                    with self.subTest(label=label, deadline=deadline, call=call):
                        self.assertEqual((ia.S_used, ia.chunks_done), (44, 6))
                        self._check(ua, ia, ub, ib, cc, py, f"{label}/{deadline}/{call}")
                # full chunks only feed the EWMA, kept per U
                self.assertEqual(set(cc.chunk_cost_s), {cfg.U})
                self.assertGreater(cc.chunk_cost_s[cfg.U], 0.0)
        # Anytime with S_max, and the same samples as Fixed when every chunk runs
        py, cc = self._pair(base)
        args = inputs(33, base.U)
        ua, ia = py.plan(*args, None, Anytime(base.U, S_max=20))
        ub, ib = cc.plan(*args, None, Anytime(base.U, S_max=20))
        self.assertEqual((ib.S_used, ib.chunks_done), (20, 3))
        self._check(ua, ia, ub, ib, cc, py, "S_max=20")
        uf, _ = cppw.CppMPPI(ExactQuadModel(NOM), base).plan(*args, None, Fixed(20, base.U))
        self.assertLess(float((uf - ub).abs().max()), 1e-12)

    def test_early_stop_same_chunk_count(self):
        base = MPPIConfig(S=48, U=8, chunk=8, use_cuda_graphs=False, seed=6)    # 6 chunks if it finishes
        worst = 0.0
        for label, cfg in {"wrench": base, "motor soft": dataclasses.replace(base, noise_space="motor", lam=1.0)}.items():
            py, cc = self._pair(cfg)
            clock = FakeClock(1e-3)
            seen = set()
            for call, (s, k, dl) in enumerate(zip((40, 41, 42, 43), (1, 1, 3, 2), (0.008, 0.008, 0.005, 0.0115))):
                py.shift_steps = cc.shift_steps = k
                args = inputs(s, cfg.U)
                ua, ia = py_plan_fake_clock(py, clock, *args, dl, Anytime(cfg.U))
                cc.stop_after_chunks = ia.chunks_done
                ub, ib = cc.plan(*args, None, Anytime(cfg.U))
                seen.add(ia.chunks_done)
                with self.subTest(label=label, call=call):
                    self.assertLess(ia.chunks_done, 6)
                    self.assertEqual(ia.S_used, 8 * ia.chunks_done)
                    worst = max(worst, self._check(ua, ia, ub, ib, cc, py, f"{label}/{call}", met=False))
            self.assertTrue(any(n > 1 for n in seen), seen)   # stops after more than one chunk too
        cc.stop_after_chunks = 0
        with self.assertRaises(ValueError):
            cc.plan(*inputs(1, 8), None, Anytime(8))

    def test_time_rule_stops_both_after_first_chunk(self):
        """The real (unmocked) time rule: an EWMA larger than the deadline stops after chunk 1 in both."""
        cfg = MPPIConfig(S=40, U=6, chunk=8, use_cuda_graphs=False, seed=8)
        py, cc = self._pair(cfg)
        for call, s in enumerate((50, 51)):
            py.chunk_cost_s[cfg.U] = cc.chunk_cost_s[cfg.U] = 1e3
            args = inputs(s, cfg.U)
            ua, ia = py.plan(*args, 0.5, Anytime(cfg.U))
            ub, ib = cc.plan(*args, 0.5, Anytime(cfg.U))
            self.assertEqual((ia.chunks_done, ia.S_used), (1, 8))
            self._check(ua, ia, ub, ib, cc, py, f"time rule {call}", met=False)
            self.assertLess(cc.chunk_cost_s[cfg.U], 1e3)          # updated from the measured chunk
            self.assertGreater(cc.chunk_cost_s[cfg.U], 0.69e3)    # (1 - 0.3) * 1e3 + 0.3 * dt
        # without a deadline the EWMA plays no role: every chunk runs
        cc.chunk_cost_s[cfg.U] = 1e3
        _, ib = cc.plan(*inputs(52, cfg.U), None, Anytime(cfg.U))
        self.assertEqual(ib.chunks_done, 5)

    def test_overshoot_at_most_about_one_chunk(self):
        """DESIGN §4 invariant, real clock, C++: with a learned EWMA the call ends near the deadline."""
        cfg = MPPIConfig(S=4096, U=10, chunk=64, use_cuda_graphs=False, seed=1)
        cc = cppw.CppMPPI(ExactQuadModel(NOM), cfg)
        args = inputs(60, cfg.U)
        cc.plan(*args, None, Anytime(cfg.U, S_max=256))       # learn the EWMA
        deadline = 4.0 * cc.chunk_cost_s[cfg.U]
        _, ib = cc.plan(*args, deadline, Anytime(cfg.U))
        self.assertLess(ib.S_used, cfg.S)
        over = (ib.t_end - ib.t_start) - deadline
        self.assertLess(over, 3.0 * max(cc.last_chunk_s) + 2e-3, f"overshoot {over:.3g} s")


class AnytimeAdapter:
    """Loop-facing planner that runs every call of ``_run_trace`` as an Anytime call (the trace runner
    converts Anytime budgets to Fixed(S) itself). ``stop`` per call: Python under a FakeClock, C++ with
    ``stop_after_chunks`` replaying the chunk counts Python reached (``counts``)."""

    def __init__(self, inner, deadline_s, fake=None, counts=None):
        self.inner, self.deadline_s, self.fake, self.counts = inner, deadline_s, fake, counts
        self.chunks: list[int] = []
        self.cfg, self.device = inner.cfg, inner.device

    shift_steps = property(lambda s: s.inner.shift_steps, lambda s, v: setattr(s.inner, "shift_steps", v))
    _u_prev = property(lambda s: s.inner._u_prev, lambda s, v: setattr(s.inner, "_u_prev", v))

    def reset(self, seed=None):
        self.inner.reset(seed)

    def plan(self, x_hist, a_hist, win, deadline_s, policy):
        S, U, _ = policy.budget(self.cfg)
        pol = Anytime(int(U), S_max=int(S))
        if self.counts is not None:
            self.inner.stop_after_chunks = self.counts[len(self.chunks)]
        if self.fake is not None:
            out = py_plan_fake_clock(self.inner, self.fake, x_hist, a_hist, win, self.deadline_s, pol)
        else:
            out = self.inner.plan(x_hist, a_hist, win, self.deadline_s, pol)
        self.chunks.append(out[1].chunks_done)
        return out


@needs_cpp
class TestAnytimeMissPolicies(unittest.TestCase):
    def test_closed_loop_trace_runner_anytime_both_policies(self):
        from latmpc.runtime import clock as ck
        from latmpc.runtime.loop import _budget_of, _run_trace
        from latmpc.sim.refgen import gp_reference
        n, U = 40, 6
        ref = gp_reference(1, n + 5 * U + 20, params=NOM, dt=0.01)
        cfg = MPPIConfig(S=32, U=U, chunk=8, use_cuda_graphs=False, seed=11)
        pol = Fixed(cfg.S, cfg.U)
        hover = np.full(4, NOM.hover_thrust())
        for budget_label, deadline in (("finish", None), ("early", 0.008)):
            for miss in ("shift", "hold"):
                for warm in ("ref", "hover"):
                    m = ExactQuadModel(NOM, dt_sim=0.025)
                    py = MPPI(m, cfg)
                    py.stage_timers = False
                    pa_ = AnytimeAdapter(py, deadline, fake=FakeClock(1e-3) if deadline else None)
                    cc = cppw.CppMPPI(m, cfg)
                    cb_ = AnytimeAdapter(cc, None if deadline is None else 1e9,
                                         counts=None if deadline is None else pa_.chunks)
                    out = []
                    for planner in (pa_, cb_):
                        out.append(_run_trace(
                            model=m, planner=planner, cfg=cfg, policy=pol, budget=_budget_of(pol, cfg),
                            clock=ck.ConstantClock(ck.Trace(np.array([0.06]))), plan_ref=ref, params=NOM,
                            x0=np.asarray(ref.x_ref[0]), n=n, rt=5, miss_policy=miss, deadline_s=0.01, H=H,
                            hover=hover, dt_sim=5e-3, sim_cpus=None, ctrl_cpus=None, warm_start=warm, arm=None))
                    (xa, aa, pa, ca, _), (xb, ab, pb, cb, _) = out
                    with self.subTest(budget=budget_label, miss=miss, warm=warm):
                        self.assertGreaterEqual(len(ca["tick"]), 3)
                        self.assertEqual(pa_.chunks, cb_.chunks)
                        if deadline is None:
                            self.assertEqual(set(pa_.chunks), {4})
                        else:
                            self.assertTrue(all(1 <= c < 4 for c in pa_.chunks), pa_.chunks)
                        self.assertEqual(list(ca["tick"]), list(cb["tick"]))
                        self.assertEqual(list(ca["S_used"]), list(cb["S_used"]))
                        self.assertTrue(np.array_equal(pa, pb))
                        err = float(np.abs(aa - ab).max())
                        self.assertLess(err, TOL, f"{budget_label}/{miss}/{warm}: actions max |d| {err:.3g}")
                        self.assertLess(float(np.abs(xa - xb).max()), TOL)


@needs_cpp
class TestCriticNotes(unittest.TestCase):
    def test_action_bounds_equal_params(self):
        for dt_sim in (5e-3, 1e-2):
            m = ExactQuadModel(NOM, dt_sim=dt_sim)
            c = cppw.cpp_rollout_model(m)
            self.assertEqual(c.action_bounds(), (float(NOM.a_min), float(NOM.a_max)))
            self.assertEqual(c.action_bounds(), tuple(float(v) for v in m.action_bounds))
        m = ExactQuadModel(NOM)
        m.action_bounds = (0.0, 5.0)                     # disagrees with params: refused
        with self.assertRaises(ValueError):
            cppw.cpp_rollout_model(m)

    def test_select_action_argument_checks(self):
        plan = np.zeros((3, 4))
        with self.assertRaises(ValueError):
            cppw.latmpc_cpp.select_action("shift", plan, 0, False, 1, np.zeros(3), 5)
        with self.assertRaises(ValueError):
            cppw.latmpc_cpp.select_action("shift", None, 0, False, 1, np.zeros(5), 5)
        for spt in (0, -1):
            with self.assertRaises(ValueError):
                cppw.latmpc_cpp.select_action("hold", plan, 0, True, 1, np.zeros(4), spt)

    def test_nan_or_improper_attitude_is_floating_point_error(self):
        m = ExactQuadModel(NOM)
        c = cppw.cpp_rollout_model(m)
        cc = cppw.CppMPPI(m, MPPIConfig(S=8, U=4, use_cuda_graphs=False))
        a_fut = np.full((2, 4, 4), NOM.hover_thrust())
        for label, mod in (("nan", lambda x: x.__setitem__(6, float("nan"))),
                           ("det<0", lambda x: x.__setitem__(slice(6, 15), torch.tensor(
                               [1.0, 0, 0, 0, 1.0, 0, 0, 0, -1.0], dtype=DT)))):
            x_hist, a_hist, ref = inputs(7, 4)
            mod(x_hist[-1])
            with self.subTest(label):
                with self.assertRaises(FloatingPointError):
                    c.rollout(x_hist.numpy(), a_hist.numpy(), a_fut)
                with self.assertRaises(FloatingPointError):
                    cc.plan(x_hist, a_hist, ref)

    def test_source_hash_matches_and_stale_module_is_refused(self):
        self.assertTrue(cppw.latmpc_cpp.HAS_ANYTIME)
        self.assertEqual(cppw.latmpc_cpp.SOURCE_HASH, cppw.checkout_source_hash())
        reason = cppw.UNAVAILABLE_REASON
        try:
            with mock.patch.object(cppw, "checkout_source_hash", return_value="0" * 64), \
                    self.assertWarns(UserWarning):
                self.assertIsNone(cppw._import_cpp())
            self.assertIn("stale", cppw.UNAVAILABLE_REASON)
        finally:
            cppw.UNAVAILABLE_REASON = reason


class TestSkip(unittest.TestCase):
    def test_wrapper_imports_without_module(self):
        """The wrapper module always imports; ``available()`` reports whether latmpc_cpp was found."""
        self.assertEqual(cppw.available(), cppw.latmpc_cpp is not None)
        if cppw.latmpc_cpp is None:
            with self.assertRaises(ImportError):
                cppw.CppMPPI(ExactQuadModel(NOM), MPPIConfig(S=4, U=2))


if __name__ == "__main__":
    unittest.main()
