"""L-45: the GRU under MPPI sees and predicts what it sees and predicts open-loop (review finding E).

Open-loop the predictive GRUs beat JEPA-P2 (k = 60), yet in closed loop they crash (G1 smoke 24/24; RTX 5080
LIVE 6-73 m). Before that becomes a paper finding, this rules out the interface explanations:

1. ``test_batched_rollout_equals_open_loop``: inside ``MPPI.plan`` (S > 1, two calls so the warm-start shift is
   exercised) the model is called with exactly the history it was given, and every sample's predicted trajectory
   equals the model's own single-sample open-loop rollout of that action sequence (``model.rollout``, the call
   ``latmpc.eval`` makes) to 1e-5, on the CPU and (when present) on CUDA. Checks hidden state across the batch,
   normalisation and dtype. The sample-0 sequence of the second call equals the first call's plan shifted by one
   step (the warm start). Every model declares ``action_bounds`` and all its samples lie within them: the critic
   found the GRU had none, so MPPI planned it over unclamped thrusts while JEPA's were clamped (fixed with this
   test; GRU LIVE rows before the fix say nothing about bounds in their notes, later ones say
   ``action_bounds=lo..hi``).
2. ``test_loop_history_matches_dataset_windows``: the closed loop's ``build_history`` at a step boundary equals the
   dataset window (``latmpc.data.dataset``: ``a_hist[j]`` produced ``x_hist[j]``) of the same tick-rate
   trajectory, exactly, at step boundaries with each action held for the whole step (the ``a_hist`` alignment).
   Not checked: LIVE steps where a late plan switches mid-step (``a_hist`` is then an average) and the first H
   calls' hover padding; JEPA sees both too.
Both for pred and pred_phys (a g1long and a g1gpu checkpoint each) and JEPA-P2 as the control. Checkpoints that are
absent (e.g. an exported tree without weights) are skipped with a reason.
"""

import unittest
from pathlib import Path

import numpy as np
import torch

from latmpc.plan.mppi import MPPI, MPPIConfig
from latmpc.runtime.loop import STEP_TICKS, TICK_DT, build_history
from latmpc.sim.quad import QuadSim, load_nominal

ROOT = Path(__file__).resolve().parents[1]
CKPTS = ("g1long-pred-s0", "g1gpu-pred-s0", "g1long-pred_phys-s0", "g1gpu-pred_phys-s0",
         "g1long-jepa_p2-s0", "g1gpu-jepa_p2-s0")
H, U, S = 10, 10, 16


def _load(name, device="cpu"):
    path = ROOT / "weights" / "ckpt" / f"{name}.pt"
    if not path.exists():
        return None
    from latmpc.train import load_model
    return load_model(path, device)


def _trajectory(n_steps, seed=0):
    """Tick-rate plant trajectory with each action held for one model step (as the loop's plant sees it):
    xs (n_steps*STEP_TICKS + 1, 18), acts per tick, and the per-step actions."""
    p = load_nominal()
    sim = QuadSim(p, dt_sim=1e-3)
    rng = np.random.default_rng(seed)
    hover = p.hover_thrust()
    a_step = np.clip(hover + rng.normal(0.0, 0.05 * hover, (n_steps, 4)), p.a_min, p.a_max)
    x0 = np.zeros(18)
    x0[6:15] = np.eye(3).reshape(9)
    xs = [sim.reset(torch.as_tensor(x0[None]))[0].numpy()]
    acts = []
    for i in range(n_steps):
        for _ in range(STEP_TICKS):
            acts.append(a_step[i])
            xs.append(sim.step(torch.as_tensor(a_step[i][None]), TICK_DT)[0].numpy())
    return np.asarray(xs), np.asarray(acts), a_step, np.clip(np.full(4, hover), p.a_min, p.a_max)


class _Recorder:
    """Wraps a model; records every batched rollout call MPPI makes."""

    def __init__(self, model):
        self.model, self.calls = model, []
        self.name = getattr(model, "name", "m")
        self.action_bounds = getattr(model, "action_bounds", None)

    def rollout(self, x_hist, a_hist, a_fut):
        X = self.model.rollout(x_hist, a_hist, a_fut)
        self.calls.append((x_hist.clone(), a_hist.clone(), a_fut.clone(), X.clone()))
        return X


class TestGruMppiParity(unittest.TestCase):
    def setUp(self):
        xs, acts, self.a_step, self.hover = _trajectory(2 * H)
        k = H * STEP_TICKS + STEP_TICKS          # a step boundary with a full history behind it
        self.x_hist, self.a_hist = build_history(xs, acts, k, H, self.hover)
        x_ref = np.repeat(xs[k][None], U, 0)
        x_ref[:, 0:3] += 0.05 * np.arange(1, U + 1)[:, None]      # a short climb, so the plan is not trivial
        self.ref = {"x_ref": x_ref, "a_ref": np.repeat(self.hover[None], U, 0)}

    def _check(self, device):
        for name in CKPTS:
            model = _load(name, device)
            with self.subTest(ckpt=name, device=device):
                if model is None:
                    self.skipTest(f"weights/ckpt/{name}.pt is absent")
                self.assertIsNotNone(getattr(model, "action_bounds", None), f"{name} declares no action_bounds")
                rec = _Recorder(model)
                # eager, as the LIVE rows ran (cuda_graphs=0); MPPIConfig defaults to graphs on CUDA
                mp = MPPI(rec, MPPIConfig(S=S, U=U, seed=3, use_cuda_graphs=False), device=device)
                u1, _ = mp.plan(self.x_hist, self.a_hist, self.ref)
                mp.shift_steps = 1
                mp.plan(self.x_hist, self.a_hist, self.ref)
                self.assertEqual(len(rec.calls), 2)
                lo, hi = (float(v) for v in rec.action_bounds)
                for c, (xh, ah, a, X) in enumerate(rec.calls):
                    self.assertEqual(tuple(a.shape), (S, U, 4))
                    self.assertTrue(bool((a >= lo).all() and (a <= hi).all()), f"{name}: samples outside the bounds")
                    # the history reaches the model unchanged, the same for every sample
                    np.testing.assert_array_equal(xh[0].cpu().numpy(), self.x_hist)
                    np.testing.assert_array_equal(ah[0].cpu().numpy(), self.a_hist)
                    self.assertTrue(bool((xh == xh[:1]).all()) and bool((ah == ah[:1]).all()))
                    for s in range(S):     # every sample equals its own single-sample open-loop rollout
                        X1 = model.rollout(xh[:1], ah[:1], a[s:s + 1])
                        torch.testing.assert_close(X[s:s + 1], X1, rtol=0, atol=1e-5,
                                                   msg=f"{name} call {c} sample {s}")
                # warm start: the second call's noise-free sample is the first plan shifted by one step
                a0 = rec.calls[1][2][0]
                expect = torch.cat((u1[1:], u1[-1:]), 0).clamp(lo, hi)
                torch.testing.assert_close(a0, expect.to(a0.dtype), rtol=0, atol=1e-9)

    def test_batched_rollout_equals_open_loop(self):
        self._check("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA (the 5080 LIVE rows planned on CUDA)")
    def test_batched_rollout_equals_open_loop_cuda(self):
        self._check("cuda")

    def test_exported_model_wrapper_keeps_the_bounds(self):
        """ORT/TRT models are wrapped (model_factory._OnDevice); the wrapper must carry the torch model's bounds."""
        from latmpc.runtime.model_factory import _OnDevice
        for name in ("g1gpu-pred-s0", "g1gpu-jepa_p2-s0"):
            model = _load(name)
            with self.subTest(ckpt=name):
                if model is None:
                    self.skipTest(f"weights/ckpt/{name}.pt is absent")
                w = _OnDevice(model, name + "-ort", getattr(model, "action_bounds", None))
                self.assertEqual(w.action_bounds, model.action_bounds)
                rec = _Recorder(w)
                MPPI(rec, MPPIConfig(S=S, U=U, seed=3), device="cpu").plan(self.x_hist, self.a_hist, self.ref)
                lo, hi = (float(v) for v in model.action_bounds)
                a = rec.calls[0][2]
                self.assertTrue(bool((a >= lo).all() and (a <= hi).all()))

    def test_loop_history_matches_dataset_windows(self):
        xs, acts, a_step, hover = _trajectory(2 * H, seed=1)
        x_steps = xs[::STEP_TICKS]                 # state at each model-step boundary
        for m in (H, H + 3, 2 * H - 1):            # window anchor (current step index)
            k = m * STEP_TICKS
            xh, ah = build_history(xs, acts, k, H, hover)
            np.testing.assert_array_equal(xh, x_steps[m - H + 1:m + 1])       # x_hist = x[i-H+1 : i+1]
            np.testing.assert_array_equal(ah, a_step[m - H:m])                # a_hist = a[i-H : i]


if __name__ == "__main__":
    unittest.main()
