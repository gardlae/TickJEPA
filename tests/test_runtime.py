"""L-09: clocks, closed-loop runner, latency injector (CPU, small S, short episodes).

DESIGN §4 clock invariants: zero latency equals the ideal loop; REPLAY is bit-reproducible;
CONSTANT and QUANTILE match the trace statistics. Plus: miss policies, envelope metrics on a
hand-built trace, injector tolerances, LIVE end to end against a sleeping dummy model.
lam = 100 as in the L-08 tests; every manifest goes to a temporary file.
"""

import dataclasses
import math
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch

from latmpc import manifest as mf
from latmpc.plan import MPPI, Anytime, ExactQuadModel, Fixed, MPPIConfig
from latmpc.runtime import clock as ck
from latmpc.runtime import inject
from latmpc.runtime.loop import (STEP_TICKS, build_history, envelope_metrics, run_episode,
                                 select_action)
from latmpc.sim import QuadSim, load_nominal
from latmpc.sim.refgen import gp_reference

NOM = load_nominal()
U_H = 4
CFG = MPPIConfig(S=16, U=U_H, lam=100.0, chunk=8, use_cuda_graphs=False, cost_norm=False)
DT_SIM = 5e-3
T_S = 1.0
N_TICKS = 100
REF = gp_reference(1, N_TICKS + 5 * U_H + 20, params=NOM, dt=0.01)


def model():
    return ExactQuadModel(NOM, dt_sim=0.025)


def zero_clock():
    return ck.ConstantClock(ck.Trace.zeros(1))


def run(clock, policy=None, miss="shift", seed=0, **kw):
    return run_episode(model(), CFG, policy, clock, REF, NOM, miss_policy=miss, seed=seed,
                       T_s=kw.pop("T_s", T_S), dt_sim=DT_SIM, **kw)


def ideal_loop(seed=0):
    """The data/gen.py loop, written out: replan every model step, no latency."""
    cfg = dataclasses.replace(CFG, seed=seed)
    planner = MPPI(model(), cfg)
    planner.shift_steps = 1
    sim = QuadSim(NOM, dt_sim=DT_SIM)
    x = sim.reset(torch.as_tensor(REF.x_ref[0]))
    H = 10
    hover = torch.full((4,), NOM.hover_thrust(), dtype=torch.float64)
    xg, ag = [x[0]] * H, [hover] * H
    xs = [x[0]]
    ref5 = REF.x_ref[::5]
    aref5 = REF.a_ref[::5]
    for i in range(N_TICKS // 5):
        plan, _ = planner.plan(torch.stack(xg[-H:]), torch.stack(ag[-H:]),
                               {"x_ref": ref5[i + 1:i + 1 + U_H], "a_ref": aref5[i + 1:i + 1 + U_H]})
        a = sim.clamp_action(plan[0][None])[0]
        for _ in range(5):
            x = sim.step(a, 0.01)
            xs.append(x[0])
        xg.append(x[0])
        ag.append(a)
    return torch.stack(xs).numpy()


class TestTraceAndClocks(unittest.TestCase):
    def test_csv_roundtrip_exact(self):
        rng = np.random.default_rng(0)
        lat = rng.lognormal(-5, 0.5, 50)
        tr = ck.Trace(lat, S=np.full(50, 64), U=np.full(50, 20), t=np.arange(50) * 0.05,
                      meta={"device": "orin", "device_mode": "maxn", "precision": "fp16",
                            "comments": {"note": "x"}})
        with tempfile.TemporaryDirectory() as d:
            p = ck.write_trace(Path(d) / "t.csv", tr)
            back = ck.read_trace(p)
            p2 = ck.write_trace(Path(d) / "t2.csv", lat)           # minimal: latency only
            back2 = ck.read_trace(p2)
        self.assertTrue(np.array_equal(back.latency_s, lat))
        self.assertTrue(np.array_equal(back.S, tr.S) and np.array_equal(back.t, tr.t))
        self.assertEqual(back.meta["device"], "orin")
        self.assertEqual(back.meta["precision"], "fp16")
        self.assertEqual(back.meta["comments"]["note"], "x")
        self.assertTrue(np.array_equal(back2.latency_s, lat) and back2.S is None)

    def test_constant_quantile_replay_match_trace(self):
        lat = inject.lognormal(500, 0.006, 0.012, seed=3).latency_s
        tr = ck.Trace(lat)
        self.assertEqual(ck.ConstantClock(tr).plan_latency(None, 7), float(lat.mean()))
        self.assertEqual(ck.QuantileClock(tr).plan_latency(0.5, 0), float(np.quantile(lat, 0.95)))
        self.assertEqual(ck.QuantileClock(tr, q=0.5).plan_latency(None, 99), float(np.quantile(lat, 0.5)))
        rc = ck.ReplayClock(tr)
        self.assertEqual([rc.plan_latency(None, i) for i in (0, 1, 500, 501)],
                         [lat[0], lat[1], lat[0], lat[1]])      # wraps
        self.assertEqual(ck.LiveClock().plan_latency(0.0123, 5), 0.0123)
        for c in (rc, ck.ConstantClock(tr), ck.QuantileClock(tr), ck.LiveClock()):
            self.assertIsInstance(c, ck.Clock)
        self.assertEqual({rc.mode, ck.ConstantClock(tr).mode, ck.QuantileClock(tr).mode,
                          ck.LiveClock().mode}, {"REPLAY", "CONSTANT", "QUANTILE", "LIVE"})

    def test_cost_model_and_anytime_fit(self):
        S = np.tile([8, 16, 32], 10)
        lat = 0.002 + 2e-4 * S * 4
        tr = ck.Trace(lat, S=S, U=np.full(30, 4))
        cm = ck.CostModel.fit(tr)
        self.assertAlmostEqual(cm.overhead_s, 0.002, places=9)
        self.assertAlmostEqual(cm.per_cell_s, 2e-4, places=12)
        rc = ck.ReplayClock(tr)
        fits = [rc.samples_fit(0, d, 4, 32, 8) for d in (0.005, 0.01, 0.02, 0.03, 1.0)]
        self.assertEqual(fits, [8, 8, 16, 32, 32])                 # >= one chunk; monotone in deadline
        self.assertEqual(sorted(fits), fits)
        # a recorded budget is charged as recorded; another budget by the cost model
        self.assertAlmostEqual(rc.budget_latency(0, 8, 4), lat[0], places=12)
        self.assertAlmostEqual(rc.budget_latency(0, 16, 4), lat[0] + 2e-4 * 8 * 4, places=12)
        with self.assertRaises(ValueError):
            ck.ReplayClock(ck.Trace(lat)).samples_fit(0, 0.01, 4, 32, 8)   # no S/U columns


class TestMetrics(unittest.TestCase):
    def test_hand_built(self):
        lat = [0.005, 0.02, 0.03, 0.005, 0.012, 0.004, 0.05, 0.05, 0.05, 0.004]
        S = [10] * 10
        U = [2, 2, 2, 2, 2, 4, 4, 4, 4, 4]
        m = envelope_metrics(lat, S, U, 0.01)
        self.assertEqual(m["n_miss"], 6)
        self.assertAlmostEqual(m["miss_rate"], 0.6)
        self.assertEqual(m["run_hist"], {1: 1, 2: 1, 3: 1})
        self.assertEqual(m["max_run"], 3)
        self.assertAlmostEqual(m["B"], 30.0)
        self.assertAlmostEqual(m["p50"], float(np.quantile(lat, 0.5)))
        self.assertAlmostEqual(m["p99"], float(np.quantile(lat, 0.99)))
        self.assertAlmostEqual(m["Lambda"], float(np.quantile(lat, 0.95)) / 0.01)
        self.assertEqual(envelope_metrics([0.001, 0.002], deadline_s=0.01)["run_hist"], {})

    def test_history_matches_gen_buffers(self):
        xs = np.arange(26 * 18, dtype=float).reshape(26, 18)
        acts = np.repeat(np.arange(25.0)[:, None] // 5, 4, 1) + 1.0
        hover = np.zeros(4)
        xh, ah = build_history(xs, acts, 25, 3, hover)
        self.assertTrue(np.array_equal(xh, xs[[15, 20, 25]]))
        self.assertTrue(np.array_equal(ah[:, 0], [3.0, 4.0, 5.0]))   # constant steps -> the step's action
        xh, ah = build_history(xs, acts, 0, 3, hover)
        self.assertTrue((xh == xs[0]).all() and (ah == 0).all())     # padded with start state / hover

    def test_select_action(self):
        plan = torch.arange(12.0).reshape(3, 4)
        last = torch.full((4,), -1.0)
        self.assertTrue(torch.equal(select_action("shift", plan, 0, False, 7, last), plan[1]))
        self.assertTrue(torch.equal(select_action("shift", plan, 0, False, 99, last), plan[2]))  # clipped
        self.assertTrue(torch.equal(select_action("hold", plan, 0, False, 7, last), last))
        self.assertTrue(torch.equal(select_action("hold", plan, 0, True, 7, last), plan[1]))
        self.assertTrue(torch.equal(select_action("shift", None, -1, False, 3, last), last))


class TestInject(unittest.TestCase):
    def test_distribution_targets(self):
        for gen in (inject.lognormal, inject.gamma):
            tr = gen(60000, 0.006, 0.012, seed=1)
            s = tr.stats()
            self.assertAlmostEqual(s["mean"] / 0.006, 1.0, delta=0.03, msg=gen.__name__)
            self.assertAlmostEqual(s["p95"] / 0.012, 1.0, delta=0.04, msg=gen.__name__)
        c = inject.constant(5, 0.004)
        self.assertTrue((c.latency_s == 0.004).all())

    def test_seeded_and_streams(self):
        a = inject.bursty(500, 0.2, 4, seed=5).latency_s
        b = inject.bursty(500, 0.2, 4, seed=5).latency_s
        c = inject.bursty(500, 0.2, 4, seed=6).latency_s
        self.assertTrue(np.array_equal(a, b))
        self.assertFalse(np.array_equal(a, c))
        # changing the bad level does not move the miss pattern (separate streams)
        d = inject.bursty(500, 0.2, 4, bad_s=0.05, seed=5).latency_s
        self.assertTrue(np.array_equal(a > 0.01, d > 0.01))

    def test_spikes(self):
        tr = inject.periodic_spikes(1000, 0.004, 0.03, period=10, width=2, phase=3)
        miss = tr.latency_s > 0.01
        self.assertAlmostEqual(miss.mean(), 0.2)
        self.assertEqual(list(np.flatnonzero(miss)[:4]), [3, 4, 13, 14])

    def test_envelope_targets(self):
        for lam, m, run in ((2.0, 0.2, 4.0), (3.0, 0.1, 8.0), (1.5, 0.3, 2.0), (0.8, 0.02, 2.0)):
            tr = inject.from_envelope(20000, lam, m, run, seed=11)
            em = envelope_metrics(tr.latency_s, deadline_s=0.01)
            n_runs = sum(em["run_hist"].values())
            mean_run = em["n_miss"] / max(n_runs, 1)
            tag = f"(lam={lam}, m={m}, run={run})"
            self.assertAlmostEqual(em["miss_rate"], m, delta=0.02, msg=tag)
            self.assertAlmostEqual(em["Lambda"] / lam, 1.0, delta=0.08 if lam >= 1.3 else 0.15, msg=tag)
            if m >= 0.1:
                self.assertAlmostEqual(mean_run / run, 1.0, delta=0.15, msg=tag)
        with self.assertRaises(ValueError):
            inject.from_envelope(10, 2.0, 0.02, 2.0)    # Lambda > 1 needs m > 5%
        with self.assertRaises(ValueError):
            inject.from_envelope(10, 0.5, 0.3, 2.0)


class TestLoopTrace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ideal = ideal_loop()

    def test_stale_counts_blocked_boundaries_not_on_time_calls(self):
        """L-09 critic: stale = a replan boundary passed with no fresh plan."""
        res = {L: run(ck.ReplayClock(ck.Trace(np.full(7, L)))) for L in (0.005, 0.010, 0.011, 0.120)}
        for L in (0.005, 0.010):   # only the start-up tick before the first plan lands
            self.assertLessEqual(res[L].metrics["stale_frac"], 1.0 / N_TICKS + 1e-12, L)
            self.assertEqual(res[L].metrics["miss_rate"], 0.0, L)
        self.assertEqual(res[0.011].metrics["miss_rate"], 1.0)
        self.assertEqual(res[0.120].metrics["miss_rate"], 1.0)      # m cannot tell them apart...
        self.assertGreater(res[0.120].metrics["stale_frac"], res[0.011].metrics["stale_frac"])  # stale can
        self.assertGreater(res[0.011].metrics["stale_frac"], 0.0)

    def test_trace_mixing_rollout_and_plan_is_refused(self):
        import tempfile, os
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "t.csv")
            with open(f, "w") as fh:
                fh.write("latency_s,S,U,what\n0.004,128,20,rollout\n0.006,128,20,plan\n")
            with self.assertRaises(ValueError):
                ck.read_trace(f)

    def test_feedback_sees_charged_not_host_latency(self):
        """REPLAY of a slow device trace (30 ms/call): a Feedback policy must react to the
        trace, not to this host's compute time (L-12 finding, fixed in loop._observe)."""
        from latmpc.plan.sched import Feedback
        S0 = int(CFG.S)
        fb = Feedback(target_p95=0.008, window=8, S_min=8, S_max=S0, U=int(CFG.U), S0=S0)
        r = run(ck.ReplayClock(ck.Trace(np.full(9, 0.030))), policy=fb)
        self.assertTrue(r.metrics["finite"])
        self.assertLess(fb.S, S0)   # it cut S: it saw 30 ms, not the host's few ms

    def test_zero_latency_equals_ideal(self):
        for miss in ("shift", "hold"):
            r = run(zero_clock(), miss=miss)
            np.testing.assert_allclose(r.x, self.ideal, rtol=0, atol=1e-12, err_msg=miss)
            self.assertEqual(r.metrics["miss_rate"], 0.0)
            self.assertEqual(r.metrics["stale_frac"], 0.0)
            self.assertEqual(r.metrics["n_calls"], N_TICKS // 5)
        # plan_latency of a zero trace through a REPLAY clock too (frozen == frozen)
        r = run(ck.ReplayClock(ck.Trace.zeros(7)))
        np.testing.assert_allclose(r.x, self.ideal, rtol=0, atol=1e-12)

    def test_replay_bit_reproducible_and_paired(self):
        tr = inject.bursty(40, 0.4, 3, seed=2)
        a = run(ck.ReplayClock(tr), seed=4)
        b = run(ck.ReplayClock(tr), seed=4)
        self.assertTrue(np.array_equal(a.x, b.x) and np.array_equal(a.a, b.a))
        self.assertTrue(np.array_equal(a.calls["latency_s"], b.calls["latency_s"]))
        for k in ("miss_rate", "rmse_pos", "rmse_att", "p95", "B"):
            self.assertEqual(a.metrics[k], b.metrics[k])
        # same trace under hold: identical charged latencies (paired), different plant path
        h = run(ck.ReplayClock(tr), miss="hold", seed=4)
        self.assertTrue(np.array_equal(h.calls["latency_s"], a.calls["latency_s"]))
        self.assertFalse(np.array_equal(h.x, a.x))
        self.assertFalse(np.array_equal(run(ck.ReplayClock(tr), seed=5).x, a.x))

    def test_latency_to_landing_tick_monotone_and_policies(self):
        first = []
        for L in (0.0, 0.004, 0.01, 0.011, 0.03, 0.049):
            r = run(ck.ConstantClock(ck.Trace(np.array([L]))), T_s=0.5)
            pt = r.log["plan_tick"]
            first.append(int(np.argmax(pt >= 0)))
            self.assertEqual(first[-1], math.ceil(L / 0.01 - 1e-9))
        self.assertEqual(sorted(first), first)
        # L = 30 ms: call at 0 lands at tick 3, call at 5 lands at 8, ...
        sh = run(ck.ConstantClock(ck.Trace(np.array([0.03]))))
        ho = run(ck.ConstantClock(ck.Trace(np.array([0.03]))), miss="hold")
        pt = sh.log["plan_tick"]
        self.assertEqual(list(pt[:10]), [-1, -1, -1, 0, 0, 0, 0, 0, 5, 5])
        self.assertEqual(sh.metrics["miss_rate"], 1.0)
        self.assertEqual(sh.metrics["run_hist"], {sh.metrics["n_calls"]: 1})
        hover = NOM.hover_thrust()
        self.assertTrue(np.allclose(sh.a[:3], hover) and np.allclose(ho.a[:3], hover))  # no plan yet
        # shift: tick 5..7 use the old plan's model-step index 1; hold repeats tick 4's action
        self.assertTrue(np.array_equal(ho.a[5], ho.a[4]) and np.array_equal(ho.a[7], ho.a[4]))
        self.assertFalse(np.array_equal(sh.a[5], sh.a[4]))
        self.assertTrue(np.array_equal(sh.a[5], sh.a[7]))      # same model step -> same action
        self.assertTrue(np.array_equal(sh.a[3], ho.a[3]))      # a new plan lands: same action
        self.assertGreater(sh.metrics["stale_frac"], 0.0)

    def test_skipped_boundaries_and_slow_planner(self):
        r = run(ck.ConstantClock(ck.Trace(np.array([0.12]))), T_s=0.8)
        # call at 0 lands at tick 12 -> next call at boundary 15, lands 27 -> next 30, ...
        self.assertEqual(list(r.calls["tick"][:3]), [0, 15, 30])

    def test_manifest_row_and_log(self):
        with tempfile.TemporaryDirectory() as d:
            mp = Path(d) / "manifest.csv"
            tracked = mf.DEFAULT_MANIFEST
            before = tracked.read_bytes() if tracked.exists() else None
            tr = inject.bursty(40, 0.4, 3, seed=2)
            r = run(ck.ReplayClock(tr), manifest_path=mp, log_path=Path(d) / "tick.csv",
                    device_name="unit", device_mode="test")
            rows = mf.read_manifest(mp)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["kind"], "episode")
            self.assertEqual(row["clock"], "REPLAY")
            self.assertEqual(row["device"], "unit")
            self.assertAlmostEqual(float(row["miss_rate"]), r.metrics["miss_rate"])
            self.assertAlmostEqual(float(row["lambda"]), r.metrics["Lambda"])
            self.assertAlmostEqual(float(row["B"]), r.metrics["B"])
            self.assertEqual(row["j_per_s"], "")
            self.assertTrue(row["config_hash"])
            lines = (Path(d) / "tick.csv").read_text().splitlines()
            self.assertEqual(lines[0], "tick,t,deadline_met,latency_s,S_used,U_used,pos_err,att_err,"
                                       "call,plan_tick,stale,tilt_deg")
            self.assertEqual(len(lines), N_TICKS + 1)
            # the L-37 crash rule is recorded in the notes and agrees with the log and the metrics
            from latmpc import crash
            flag = "crashed=1" if r.metrics["crashed"] else "crashed=0"
            self.assertIn(flag, row["notes"])
            self.assertIn("crash_rule=L-37", row["notes"])
            self.assertEqual(crash.row_status(row)[0], r.metrics["crashed"])
            self.assertEqual(crash.check_log(Path(d) / "tick.csv")[0], r.metrics["crashed"])
            run(ck.ReplayClock(tr), manifest_path=mp)      # second row, new run_id
            self.assertEqual(len(mf.read_manifest(mp)), 2)
            self.assertEqual(tracked.read_bytes() if tracked.exists() else None, before)

    def test_anytime_under_replay(self):
        S = np.tile([8, 16, 32], 10)
        tr = ck.Trace(0.002 + 2e-4 * S * U_H, S=S, U=np.full(30, U_H))
        r = run(ck.ReplayClock(tr), Anytime(U_H, S_max=32))
        self.assertTrue((np.asarray(r.calls["S_used"]) == 8).all())     # only one chunk fits 10 ms
        self.assertEqual(r.metrics["miss_rate"], 0.0)
        self.assertEqual(r.metrics["B"], 8 * U_H)
        r2 = run_episode(model(), dataclasses.replace(CFG, S=32), Anytime(U_H, S_max=32),
                         ck.ReplayClock(tr), REF, NOM, T_s=0.5, dt_sim=DT_SIM, deadline_s=0.03)
        self.assertTrue((np.asarray(r2.calls["S_used"]) == 32).all())

    def test_any_dynamics_model(self):
        class Stub:                       # not ours: only `rollout` is needed
            name = "stub"

            def rollout(self, x_hist, a_hist, a_fut):
                return x_hist[:, -1:].expand(-1, a_fut.shape[1], -1).contiguous()

            def cost_per_rollout_step(self):
                return {"flops": 0, "params": 0}

        r = run_episode(Stub(), CFG, None, zero_clock(), REF, NOM, T_s=0.3, dt_sim=DT_SIM)
        self.assertTrue(r.metrics["finite"])
        self.assertEqual(r.metrics["n_calls"], 6)


class TestConfig(unittest.TestCase):
    def test_smoke_config_runs(self):
        from latmpc.runtime.loop import run_from_config
        cfg = Path(__file__).resolve().parents[1] / "configs" / "episode_smoke.yaml"
        with tempfile.TemporaryDirectory() as d:
            r = run_from_config(cfg, Path(d) / "m.csv", d)
            self.assertEqual(len(mf.read_manifest(Path(d) / "m.csv")), 1)
            self.assertTrue(r.metrics["finite"])


class SleepModel:
    """Dummy model: a real planner whose rollout takes ``sleep_s`` of wall time."""

    name = "sleepy"

    def __init__(self, sleep_s):
        self.inner = ExactQuadModel(NOM, dt_sim=0.025)
        self.action_bounds = self.inner.action_bounds
        self.sleep_s = sleep_s

    def rollout(self, x_hist, a_hist, a_fut):
        if self.sleep_s:
            time.sleep(self.sleep_s)
        return self.inner.rollout(x_hist, a_hist, a_fut)

    def cost_per_rollout_step(self):
        return self.inner.cost_per_rollout_step()


class BlowUpModel:
    """Exact model whose rollouts turn non-finite after ``after`` rollout calls, so MPPI raises
    "all MPPI rollout costs are non-finite" as a diverged state does on the Orin GPU (A2)."""

    def __init__(self, after):
        self.inner = ExactQuadModel(NOM, dt_sim=0.025)
        self.action_bounds = self.inner.action_bounds
        self.after, self.n = after, 0

    def rollout(self, x_hist, a_hist, a_fut):
        self.n += 1
        out = self.inner.rollout(x_hist, a_hist, a_fut)
        return out * float("nan") if self.n > self.after else out

    def cost_per_rollout_step(self):
        return self.inner.cost_per_rollout_step()


class TestPlannerBlowUp(unittest.TestCase):
    """PREREG A2: a planner blow-up stops replanning; the episode is kept and judged by the L-37 rule."""

    def check(self, res, mp):
        rows = mf.read_manifest(mp)
        self.assertEqual(len(rows), 1)                          # the episode is not dropped
        tick = res.info["planner_nonfinite_tick"]
        self.assertIn(f"planner_nonfinite_tick={tick}", rows[0]["notes"])
        self.assertIn("crash_rule=L-37", rows[0]["notes"])
        self.assertGreater(res.metrics["n_calls"], 0)
        self.assertTrue(all(t < tick for t in res.calls["tick"]))   # no call at or after the failure
        last = max(res.calls["tick"])
        self.assertTrue((res.log["plan_tick"][tick:] <= last).all())   # the plant holds the last plan
        return rows[0]

    def test_trace_loop_keeps_the_episode(self):
        with tempfile.TemporaryDirectory() as d:
            mp = Path(d) / "manifest.csv"
            res = run_episode(BlowUpModel(6), CFG, None, zero_clock(), REF, NOM, T_s=T_S, dt_sim=DT_SIM,
                              manifest_path=mp)
            self.check(res, mp)
        ok = run(zero_clock())
        self.assertNotIn("planner_nonfinite_tick", ok.info)

    def test_first_call_failure_keeps_a_row_without_B(self):
        with tempfile.TemporaryDirectory() as d:
            mp = Path(d) / "manifest.csv"
            res = run_episode(BlowUpModel(0), CFG, None, zero_clock(), REF, NOM, T_s=T_S, dt_sim=DT_SIM,
                              manifest_path=mp)
            rows = mf.read_manifest(mp)
        self.assertEqual(res.info["planner_nonfinite_tick"], 0)
        self.assertEqual(res.metrics["n_calls"], 0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["B"], "")                            # the envelope fit skips it

    def test_live_loop_keeps_the_episode(self):
        cfg = dataclasses.replace(CFG, S=8, chunk=8)
        with tempfile.TemporaryDirectory() as d:
            mp = Path(d) / "manifest.csv"
            res = run_episode(BlowUpModel(8), cfg, Fixed(8, U_H), ck.LiveClock(), REF, NOM, T_s=0.8,
                              dt_sim=DT_SIM, manifest_path=mp)
            self.check(res, mp)


class TestLive(unittest.TestCase):
    def live(self, sleep_s, **kw):
        cfg = dataclasses.replace(CFG, S=8, chunk=8)
        return run_episode(SleepModel(sleep_s), cfg, Fixed(8, U_H), ck.LiveClock(), REF, NOM,
                           T_s=0.8, dt_sim=DT_SIM, **kw)

    def test_live_end_to_end_misses_follow_sleep(self):
        cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
        with tempfile.TemporaryDirectory() as d:
            mp = Path(d) / "manifest.csv"
            slow = self.live(0.03, manifest_path=mp, sim_cpus=cpus[:1], ctrl_cpus=cpus[-1:])
            fast = self.live(0.0)
            rows = mf.read_manifest(mp)
        self.assertEqual(slow.metrics["n_calls"] > 3, True)
        self.assertGreaterEqual(slow.metrics["p50"], 0.03)
        self.assertGreater(slow.metrics["miss_rate"], 0.9)
        self.assertLess(fast.metrics["p50"], slow.metrics["p50"])
        self.assertTrue(slow.metrics["finite"] and fast.metrics["finite"])
        self.assertEqual(len(slow.log["tick"]), 80)
        self.assertTrue(np.allclose(slow.x[0], REF.x_ref[0]))
        # real latencies land late: first plan reaches the plant after the first call's latency
        first = int(np.argmax(slow.log["plan_tick"] >= 0))
        self.assertGreaterEqual(first, 3)
        self.assertGreater(slow.metrics["stale_frac"], 0.0)
        self.assertEqual(rows[0]["clock"], "LIVE")
        self.assertEqual(rows[0]["kind"], "episode")
        self.assertIn("sim_overruns", slow.info)
        if hasattr(os, "sched_setaffinity"):
            self.assertEqual(slow.info["affinity"]["ctrl"], cpus[-1:])
            self.assertEqual(slow.info["affinity"]["sim"], cpus[:1])
            self.assertEqual(sorted(os.sched_getaffinity(0)), cpus)    # restored


if __name__ == "__main__":
    unittest.main()
