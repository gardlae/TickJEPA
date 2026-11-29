"""MPPI fast step (``MPPIConfig.fast_step``) gives the reference path's plans.

CPU (always): fast vs reference, Fixed and Anytime, both noise spaces, prefetch hit and miss, reset,
warm-start shifts 1 and 2, the hover warm start, some non-finite costs, all non-finite (raises), cfg changes,
fp32 tensor inputs; the loop's stage record and notes. CUDA (skipped without a GPU): the captured fast graph
matches the reference over several calls, float64 numpy inputs (as the LIVE loop) and float32 device tensors
(as the timing CLI). TensorRT (skipped without tensorrt): the fast graph around a TRT rollout.
"""

from __future__ import annotations

import dataclasses
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import torch

from latmpc import manifest as mf
from latmpc.models import JEPAModel
from latmpc.plan import Anytime, ExactQuadModel, Fixed, MPPIConfig
from latmpc.plan.mppi import MPPI, draw_noise
from latmpc.runtime import clock as ck
from latmpc.runtime.loop import _stage_record, run_episode, seed_hover_warm_start, stage_notes
from latmpc.sim import load_nominal
from latmpc.sim.refgen import gp_reference

NOM = load_nominal()
U = 5
REF = gp_reference(3, 200, params=NOM, dt=0.01)
CUDA = torch.cuda.is_available()


def _inputs(k=0):
    x = np.tile(REF.x_ref[k], (10, 1))
    x[:, 0:3] += 0.01 * np.arange(10)[:, None]
    a = np.full((10, 4), NOM.hover_thrust()) + 0.05 * np.sin(np.arange(40).reshape(10, 4))
    ref = {"x_ref": REF.x_ref[k + 5:k + 5 + 5 * (U - 2):5], "a_ref": REF.a_ref[k + 5:k + 5 + 5 * (U - 2):5]}
    return x, a, ref   # U - 2 reference rows: _fit_rows pads


class BadRows:
    """Exact model whose rollout is non-finite for the samples in ``bad`` (all: every sample)."""

    name = "bad"

    def __init__(self, bad=(3, 7), device="cpu"):
        self.inner = ExactQuadModel(NOM, dt_sim=0.025, device=device)
        self.action_bounds = self.inner.action_bounds
        self.bad = bad

    def rollout(self, x_hist, a_hist, a_fut):
        X = self.inner.rollout(x_hist, a_hist, a_fut)
        if self.bad == "all":
            return X + float("inf")
        X = X.clone()
        for i in self.bad:
            if i < X.shape[0]:
                X[i, -1, 0] = float("inf") if i % 2 else float("nan")
        return X

    def cost_per_rollout_step(self):
        return {}


def _pair(model, cfg, device="cpu"):
    return MPPI(model, cfg, device), MPPI(model, dataclasses.replace(cfg, fast_step=True), device)


class TestFastParityCPU(unittest.TestCase):
    def _check(self, ref, fast, policy, calls=4, prefetch=(), shifts=(1, 2, 1, 2), deadline=None, k0=0,
               mean_rtol=0.0):
        for i in range(calls):
            ref.shift_steps = fast.shift_steps = shifts[i % len(shifts)]
            if i in prefetch:
                b = policy.budget(fast.cfg)
                fast.prefetch(b.S, b.U)
            x, a, r = _inputs(k0 + 5 * i)
            ur, ir = ref.plan(x, a, r, deadline, policy)
            uf, if_ = fast.plan(x, a, r, deadline, policy)
            self.assertEqual(uf.device.type, "cpu")
            self.assertEqual(uf.dtype, ur.dtype)
            self.assertTrue(torch.equal(uf, ur.cpu()), f"call {i}: max |d| {float((uf - ur.cpu()).abs().max())}")
            self.assertEqual((if_.S_used, if_.U_used, if_.chunks_done), (ir.S_used, ir.U_used, ir.chunks_done))
            self.assertEqual(if_.cost_min, ir.cost_min)
            if mean_rtol:      # masked mean over the finite costs: same value, rounding may differ
                self.assertAlmostEqual(if_.cost_mean, ir.cost_mean, delta=mean_rtol * abs(ir.cost_mean))
            else:
                self.assertEqual(if_.cost_mean, ir.cost_mean)

    def test_fixed_and_anytime_both_noise_spaces(self):
        for ns in ("wrench", "motor"):
            for cost_norm in (True, False):
                for pol in (Fixed(24, U), Anytime(U, 20)):
                    with self.subTest(ns=ns, cost_norm=cost_norm, policy=pol):
                        cfg = MPPIConfig(S=24, U=U, chunk=8, noise_space=ns, cost_norm=cost_norm,
                                         lam=0.5 if cost_norm else 100.0)
                        ref, fast = _pair(ExactQuadModel(NOM, dt_sim=0.025), cfg)
                        self._check(ref, fast, pol, prefetch=(1, 2))

    def test_prefetch_hit_miss_and_values(self):
        cfg = MPPIConfig(S=16, U=U)
        ref, fast = _pair(ExactQuadModel(NOM, dt_sim=0.025), cfg)
        self._check(ref, fast, Fixed(16, U), calls=2)
        fast.prefetch(16, U)                                    # hit: the planner already has this shape
        sl = fast._fs_su[(16, U)]
        self.assertTrue(np.array_equal(sl.noise_np, draw_noise(cfg.seed, 2, 16, U).numpy()))
        self._check(ref, fast, Fixed(16, U), calls=1, k0=10)
        self.assertEqual(fast.fast_prefetch_hits, 1)
        fast.prefetch(32, U)                                    # miss: another S (drawn on demand)
        self._check(ref, fast, Fixed(16, U), calls=1, k0=15)
        self.assertEqual(fast.fast_prefetch_hits, 1)
        fast.prefetch(8, 3)                                     # unseen shape: own array, copied in on a hit
        ref.shift_steps = fast.shift_steps = 1
        x, a, r = _inputs(20)
        self.assertTrue(torch.equal(fast.plan(x, a, r, None, Fixed(8, 3))[0], ref.plan(x, a, r, None, Fixed(8, 3))[0]))
        self.assertEqual(fast.fast_prefetch_hits, 2)

    def test_reset_invalidates_prefetch(self):
        cfg = MPPIConfig(S=16, U=U)
        ref, fast = _pair(ExactQuadModel(NOM, dt_sim=0.025), cfg)
        self._check(ref, fast, Fixed(16, U), calls=2)
        fast.prefetch(16, U)
        ref.reset(seed=3)
        fast.reset(seed=3)
        self.assertIsNone(fast._fs_pref)
        self._check(ref, fast, Fixed(16, U), calls=2)
        self.assertEqual(fast.fast_prefetch_hits, 0)

    def test_prefetch_is_a_noop_without_fast_step(self):
        mp = MPPI(ExactQuadModel(NOM, dt_sim=0.025), MPPIConfig(S=8, U=U))
        mp.prefetch(8, U)
        self.assertIsNone(mp._fs_pref)

    def test_hover_warm_start_and_large_shift(self):
        cfg = MPPIConfig(S=16, U=U)
        ref, fast = _pair(ExactQuadModel(NOM, dt_sim=0.025), cfg)
        hover = np.full(4, NOM.hover_thrust())
        for p in (ref, fast):
            seed_hover_warm_start(p, hover, U + 3)              # a longer foreign warm start
        self._check(ref, fast, Fixed(16, U), calls=4, shifts=(1, 7, 2, 1))

    def test_some_costs_non_finite(self):
        cfg = MPPIConfig(S=16, U=U, chunk=8)
        for pol in (Fixed(16, U), Anytime(U, 16)):
            with self.subTest(policy=pol):
                ref, fast = _pair(BadRows((3, 7, 12)), cfg)
                self._check(ref, fast, pol, calls=3, mean_rtol=1e-13)   # plans: exact here

    def test_all_non_finite_raises_and_keeps_warm_start(self):
        cfg = MPPIConfig(S=8, U=U)
        good = ExactQuadModel(NOM, dt_sim=0.025)
        ref, fast = _pair(good, cfg)
        self._check(ref, fast, Fixed(8, U), calls=2)
        ref.model = fast.model = BadRows("all")
        x, a, r = _inputs(30)
        for p in (ref, fast):
            with self.assertRaises(FloatingPointError):
                p.plan(x, a, r)
        ref.model = fast.model = good
        self._check(ref, fast, Fixed(8, U), calls=2, k0=35)    # warm start unchanged by the failed call

    def test_cfg_change_refreshes_constants(self):
        cfg = MPPIConfig(S=16, U=U)
        ref, fast = _pair(ExactQuadModel(NOM, dt_sim=0.025), cfg)
        self._check(ref, fast, Fixed(16, U), calls=2)
        k = fast._fs_consts[torch.float64]
        ptr = k.sigma.data_ptr()
        for p in (ref, fast):
            p.cfg = dataclasses.replace(p.cfg, sigma_scale=2.0, R=(0.1, 0.2, 0.3, 0.4), lam=0.3)
        self._check(ref, fast, Fixed(16, U), calls=2, k0=10)
        self.assertEqual(k.sigma.data_ptr(), ptr)               # refreshed in place

    def test_float32_tensor_inputs(self):
        cfg = MPPIConfig(S=32, U=U)
        ref, fast = _pair(JEPAModel(), cfg)
        x, a, r = _inputs(0)
        xt, at = torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(a, dtype=torch.float32)
        rt = torch.as_tensor(r["x_ref"], dtype=torch.float32)
        for i in range(3):
            ur, ir = ref.plan(xt, at, rt)
            uf, if_ = fast.plan(xt, at, rt)
            self.assertEqual(uf.dtype, torch.float32)
            self.assertTrue(torch.equal(uf, ur))
            self.assertEqual(if_.cost_min, ir.cost_min)

    def test_stages_cpu(self):
        cfg = MPPIConfig(S=16, U=U, fast_step=True)
        mp = MPPI(ExactQuadModel(NOM, dt_sim=0.025), cfg)
        x, a, r = _inputs(0)
        _, info = mp.plan(x, a, r)
        st = mp.last_stages
        self.assertEqual(set(st), {"prep", "rollout", "cost"})
        self.assertLessEqual(sum(st.values()), info.t_end - info.t_start + 1e-9)


class TestLoopFastStep(unittest.TestCase):
    def test_stage_record_takes_d2h_from_the_planner(self):
        rec = _stage_record({"prep": 1e-3, "rollout": 2e-3, "d2h": 0.5e-3}, 4e-3, None, 1e-4, 1e-4)
        self.assertEqual(rec["d2h"], 0.5e-3)
        self.assertAlmostEqual(rec["other"], 0.5e-3, places=12)
        rec2 = _stage_record({"prep": 1e-3, "rollout": 2e-3}, 4e-3, 0.3e-3, 1e-4, 1e-4)   # reference: unchanged
        self.assertEqual(rec2["d2h"], 0.3e-3)
        rec["prefetch"] = 2e-5

        class P:
            device = torch.device("cpu")
            use_graphs, _graph_failed, _graphs = False, False, {}
        n = stage_notes(P(), {"stages": [rec]})
        self.assertIn("st_outside=state_in,action_out,prefetch", n)
        self.assertIn("st_prefetch_p50_s=", n)
        self.assertIn("st_d2h_p50_s=", n)

    def test_episode_same_trajectory_and_notes(self):
        cfg = MPPIConfig(S=8, U=4, lam=100.0, cost_norm=False, use_cuda_graphs=False)
        out = {}
        with tempfile.TemporaryDirectory() as d:
            for fs in (False, True):
                mp = Path(d) / f"m{int(fs)}.csv"
                clock = ck.ConstantClock(ck.Trace(np.array([0.004, 0.006])))
                r = run_episode(ExactQuadModel(NOM, dt_sim=0.025), dataclasses.replace(cfg, fast_step=fs),
                                Fixed(8, 4), clock, REF, NOM, T_s=0.3, dt_sim=0.005, manifest_path=mp)
                out[fs] = (r, mf.read_manifest(mp)[0])
        self.assertTrue(np.array_equal(out[False][0].x, out[True][0].x))
        self.assertIn("fast_step=1", out[True][1]["notes"])
        self.assertNotIn("fast_step", out[False][1]["notes"])
        self.assertNotEqual(out[False][1]["config_hash"], out[True][1]["config_hash"])

    def test_off_leaves_config_hashes_unchanged(self):
        """Golden hashes computed at 17922bc (before the fast step) with latmpc.config.config_hash."""
        from latmpc.config import config_hash, from_dict, to_dict
        from latmpc.data.gen import DataGenConfig
        self.assertEqual(config_hash(MPPIConfig()), "5d9b62010320")
        self.assertEqual(config_hash(MPPIConfig(S=256, U=10, sigma_scale=2.0, noise_space="motor")),
                         "01f9e8a9336f")
        self.assertEqual(config_hash(DataGenConfig()), "3569eeb9e1a4")      # shards (merge.py) still merge
        self.assertNotIn("fast_step", to_dict(DataGenConfig())["mppi"])
        on = MPPIConfig(fast_step=True)
        self.assertNotEqual(config_hash(on), "5d9b62010320")
        self.assertEqual(from_dict(MPPIConfig, to_dict(on)), on)
        self.assertEqual(from_dict(MPPIConfig, to_dict(MPPIConfig())), MPPIConfig())


@unittest.skipUnless(CUDA, "CUDA not available")
class TestFastParityCUDA(unittest.TestCase):
    def _model(self):
        m = JEPAModel()
        m.jepa.to("cuda")
        m.prober.to("cuda")
        return m

    def _run(self, cfg, policy, inputs, calls=4, prefetch=True):
        m = self._model()
        ref, fast = _pair(m, cfg, "cuda")
        for i in range(calls):
            ref.shift_steps = fast.shift_steps = 1 + i % 2
            if prefetch and i:
                b = policy.budget(cfg)
                fast.prefetch(b.S, b.U)
            x, a, r = inputs(i)
            ur, ir = ref.plan(x, a, r, None, policy)
            uf, if_ = fast.plan(x, a, r, None, policy)
            self.assertEqual(uf.device.type, "cpu")
            self.assertTrue(torch.equal(uf, ur.cpu()), f"call {i}: max |d| {float((uf - ur.cpu()).abs().max())}")
            self.assertEqual(if_.cost_min, ir.cost_min)
            self.assertEqual(if_.cost_mean, ir.cost_mean)
        return ref, fast

    def test_graph_parity_numpy_float64(self):
        for ns in ("wrench", "motor"):
            with self.subTest(ns=ns):
                cfg = MPPIConfig(S=128, U=10, noise_space=ns, use_cuda_graphs=True)
                _, fast = self._run(cfg, Fixed(128, 10), lambda i: _inputs(5 * i))
                self.assertFalse(fast._graph_failed)
                self.assertTrue(any(k[0] == "fast" for k in fast._graphs))
                self.assertEqual(set(fast.last_stages), {"prep", "rollout", "d2h"})
                self.assertIsNotNone(fast._fs_stream)
                self.assertNotEqual(fast._fs_stream, torch.cuda.default_stream())

    def test_graph_parity_float32_device_tensors(self):
        xh = torch.as_tensor(_inputs(0)[0], dtype=torch.float32, device="cuda")
        ah = torch.as_tensor(_inputs(0)[1], dtype=torch.float32, device="cuda")
        ref = torch.zeros(10, 18, device="cuda")
        ref[:, 6:15] = torch.eye(3, device="cuda").reshape(9)
        cfg = MPPIConfig(S=128, U=10, use_cuda_graphs=True)
        self._run(cfg, Fixed(128, 10), lambda i: (xh, ah, ref))

    def test_eager_and_anytime(self):
        cfg = MPPIConfig(S=128, U=10, chunk=64, use_cuda_graphs=False)
        self._run(cfg, Fixed(128, 10), lambda i: _inputs(5 * i), calls=3)
        cfg = MPPIConfig(S=128, U=10, chunk=64, use_cuda_graphs=True)
        _, fast = self._run(cfg, Anytime(10, 128), lambda i: _inputs(5 * i), calls=3)
        self.assertIn("d2h", fast.last_stages)

    def test_capture_failure_hover_warm_start_and_non_finite(self):
        cfg = MPPIConfig(S=64, U=U, use_cuda_graphs=True)
        ref, fast = _pair(BadRows((3, 7), device="cuda"), cfg, "cuda")
        hover = np.full(4, NOM.hover_thrust())
        for p in (ref, fast):
            seed_hover_warm_start(p, hover, U)
        with warnings.catch_warnings(record=True) as w:   # the exact model is not capturable (QuadSim.reset)
            warnings.simplefilter("always")
            for i in range(3):
                x, a, r = _inputs(5 * i)
                ur, ir = ref.plan(x, a, r)
                uf, if_ = fast.plan(x, a, r)
                self.assertTrue(torch.equal(uf, ur.cpu()))
                self.assertEqual(if_.cost_min, ir.cost_min)
        self.assertTrue(fast._graph_failed)                  # capture failed -> the same steps, eagerly
        self.assertTrue(any("fast step" in str(x.message) for x in w))


    def test_graph_that_disagrees_with_eager_falls_back(self):
        from latmpc.plan import mppi as mppi_mod
        real = mppi_mod._FastGraph

        class Bad(real):                     # a capture that "succeeds" but whose check fails
            def __init__(self, body, out):
                super().__init__(body, out)
                self.check = self.check + 1.0
        mppi_mod._FastGraph = Bad
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                _, fast = self._run(MPPIConfig(S=64, U=10, use_cuda_graphs=True), Fixed(64, 10),
                                    lambda i: _inputs(5 * i), calls=3)
        finally:
            mppi_mod._FastGraph = real
        self.assertTrue(fast._graph_failed)
        self.assertFalse(any(k[0] == "fast" for k in fast._graphs))
        self.assertTrue(any("differs from eager (same inputs" in str(x.message) for x in w))

    def test_graph_that_ignores_its_inputs_falls_back_at_capture(self):
        from latmpc.plan import mppi as mppi_mod
        real = mppi_mod._FastGraph

        class Frozen(real):                  # replays nothing: only the perturbed-input check can see it
            def replay(self):
                return None
        mppi_mod._FastGraph = Frozen
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                _, fast = self._run(MPPIConfig(S=64, U=10, use_cuda_graphs=True), Fixed(64, 10),
                                    lambda i: _inputs(5 * i), calls=3)
        finally:
            mppi_mod._FastGraph = real
        self.assertTrue(fast._graph_failed)
        self.assertTrue(any("perturbed inputs" in str(x.message) for x in w))

    def test_trt_sync_flag_on_runner(self):
        class FakeTRT:                       # stands in for TRTRollout's flag (no tensorrt here)
            trt_sync = True
            name = "fake"

            def __init__(self, inner):
                self.inner = inner

            def rollout(self, *a):
                return self.inner.rollout(*a)
        m = FakeTRT(self._model())
        ref = MPPI(m, MPPIConfig(S=64, U=10), "cuda")
        x, a, r = _inputs(0)
        ref.plan(x, a, r)
        self.assertTrue(m.trt_sync)          # the reference path leaves the runner alone
        fast = MPPI(m, MPPIConfig(S=64, U=10, fast_step=True), "cuda")
        fast.plan(x, a, r)
        self.assertFalse(m.trt_sync)
        self.assertTrue(fast.fast_trt_nosync)


try:
    from latmpc.export import trt as _trt
    HAVE_TRT = _trt.HAVE_TRT
except Exception:  # noqa: BLE001
    HAVE_TRT = False


@unittest.skipUnless(CUDA and HAVE_TRT, "needs CUDA and tensorrt (the Orin)")
class TestFastTensorRT(unittest.TestCase):  # pragma: no cover - device only
    def test_fast_graph_around_trt_matches_reference(self):
        from latmpc.export.onnx_export import export_rollout
        from latmpc.export.trt import TRTRollout, build_engine
        from latmpc.runtime.model_factory import _OnDevice
        m = JEPAModel()
        with tempfile.TemporaryDirectory() as d:
            onnx = export_rollout(m, 10, Path(d))
            eng = build_engine(onnx, "fp32", Path(d) / "e.plan", U=10, s_range=(64, 128, 256))
            runner = lambda: _OnDevice(TRTRollout(eng, 10), "trt", m.action_bounds)  # noqa: E731
            cfg = MPPIConfig(S=128, U=10, use_cuda_graphs=True)
            ref = MPPI(runner(), dataclasses.replace(cfg, use_cuda_graphs=False), "cuda")
            fast = MPPI(runner(), dataclasses.replace(cfg, fast_step=True), "cuda")
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                for i in range(4):
                    ref.shift_steps = fast.shift_steps = 1 + i % 2
                    if i:
                        fast.prefetch(128, 10)
                    x, a, r = _inputs(5 * i)
                    ur, ir = ref.plan(x, a, r)
                    uf, if_ = fast.plan(x, a, r)
                    self.assertTrue(torch.allclose(uf, ur.cpu(), rtol=1e-6, atol=1e-6))
            self.assertFalse(fast._graph_failed, [str(x.message) for x in w])


if __name__ == "__main__":
    unittest.main()
