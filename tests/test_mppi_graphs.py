"""P-04: MPPI cost weights stay in persistent buffers, so captured CUDA graphs read live memory.

Found on the RTX 5080 (2026-11-14): plan() made fresh Q/R tensors per call, a captured graph kept the old
addresses, and graph-mode plans diverged from eager ones from the second call on (then non-finite costs).
"""

import platform
import unittest

import torch

from latmpc.models import JEPAModel
from latmpc.plan.mppi import MPPI, MPPIConfig, draw_noise
from latmpc.plan.sched import Anytime
from latmpc.timing.recorder import make_inputs


def _ref(U, device):
    ref = torch.zeros(U, 18, device=device)
    ref[:, 6:15] = torch.eye(3, device=device).reshape(9)
    return ref


class TestCostBuffers(unittest.TestCase):
    def test_q_r_buffers_persist_across_calls(self):
        mp = MPPI(JEPAModel(), MPPIConfig(S=32, U=5), device="cpu")
        xh, ah, _ = make_inputs(1, 5, torch.float32)
        mp.plan(xh[0], ah[0], _ref(5, "cpu"))
        q, r = mp._Q.data_ptr(), mp._R.data_ptr()
        for _ in range(3):
            mp.plan(xh[0], ah[0], _ref(5, "cpu"))
        self.assertEqual((mp._Q.data_ptr(), mp._R.data_ptr()), (q, r))
        self.assertEqual(mp._Q.tolist(), [float(v) for v in mp.cfg.Q])


class _BigHalfModel:
    """A model whose fp16 rollout is finite but whose fp16 cost would overflow (|x| = 100)."""
    name = "big"

    def rollout(self, x_hist, a_hist, a_fut):
        X = torch.zeros(a_fut.shape[0], a_fut.shape[1], 18, dtype=torch.float16)
        X[..., 0:3] = 100.0
        X[..., 6:15] = torch.eye(3, dtype=torch.float16).reshape(9)
        return X


class TestHalfCost(unittest.TestCase):
    def test_fp16_rollout_cost_is_summed_in_fp32(self):
        mp = MPPI(_BigHalfModel(), MPPIConfig(S=8, U=5), device="cpu")
        xh, ah, _ = make_inputs(1, 5, torch.float16)
        ref = _ref(5, "cpu").half()
        u, info = mp.plan(xh[0], ah[0], ref)       # raised "all MPPI rollout costs are non-finite" in fp16
        self.assertTrue(torch.isfinite(u).all())
        self.assertGreater(info.cost_min, 65504.0)   # beyond the fp16 range, finite in fp32


# The castfix check's draws: 50 calls x 3 sizes, 18.56 M elements.
_CAST_GRID = [(call, S, U) for call in range(50) for S, U in ((64, 10), (1024, 10), (4096, 20))]
_X86_HOST = platform.machine().lower() in ("x86_64", "amd64")


def _fp16_ulp_diffs(tc, casts):
    """``casts(e)`` -> two fp16 casts of each float64 draw ``e`` of _CAST_GRID. Asserts that they agree in sign and
    are at most 1 ULP apart (same-sign fp16 bit patterns are ordered by magnitude); returns (elements, differing)."""
    n = nd = 0
    for call, S, U in _CAST_GRID:
        a, b = (t.cpu() for t in casts(draw_noise(0, call, S, U)))
        tc.assertTrue(torch.equal(torch.signbit(a), torch.signbit(b)), (call, S, U))
        d = (a.view(torch.int16).int() - b.view(torch.int16).int()).abs()
        tc.assertLessEqual(int(d.max()), 1, (call, S, U))
        n, nd = n + d.numel(), nd + int((d > 0).sum())
    return n, nd


class TestHostHalfCast(unittest.TestCase):
    """The host's float64 -> float16 cast (found on the Orin Nano, 2026-11-14): torch rounds through float32 on x86,
    and once on aarch64, where c10::Half is built from a native float16_t. The two differ only where the float32
    value is an fp16 tie, by 1 ULP: about 1 element in 16384 of normal draws."""

    def test_host_cast_vs_cast_through_fp32(self):
        n, nd = _fp16_ulp_diffs(self, lambda e: (e.to(torch.float16), e.to(torch.float32).to(torch.float16)))
        self.assertLess(nd, n / 4096)   # one rounding (torch 2.8.0's c10 built for aarch64, under qemu): 1137 of n
        if _X86_HOST:
            self.assertEqual(nd, 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestNoiseCastOnDevice(unittest.TestCase):
    """Test B fix: the planner casts the float64 noise on its device, ``.to(device).to(dtype)``, not on the host.

    Correction (2026-11-14, Orin Nano): this said the values equal the old host-side cast's, and one test checked it
    for fp32 and fp16. That holds on the RTX 5080's x86 host; on the Orin fp16 failed at S 1024, U 10 (call 0: 2 of
    40960 elements, 1 ULP each), because its aarch64 host rounds once (TestHostHalfCast) and the CUDA cast twice.
    """

    def test_fp32_cast_is_bit_identical(self):
        for call, S, U in _CAST_GRID:
            e = draw_noise(0, call, S, U)
            self.assertTrue(torch.equal(e.to(device="cuda", dtype=torch.float32),
                                        e.to(device="cuda").to(torch.float32)), (call, S, U))

    def test_fp16_cast_rounds_through_fp32(self):
        # exact on every device: the CUDA cast rounds float64 -> float32 -> float16
        for call, S, U in _CAST_GRID:
            e = draw_noise(0, call, S, U)
            self.assertTrue(torch.equal(e.to(torch.float32).to(device="cuda", dtype=torch.float16),
                                        e.to(device="cuda").to(torch.float16)), (call, S, U))

    def test_fp16_cast_within_one_ulp_of_host_cast(self):
        # the old host cast: the same bits on x86, at most 1 ULP off (at fp16 ties) elsewhere
        n, nd = _fp16_ulp_diffs(self, lambda e: (e.to(device="cuda", dtype=torch.float16),
                                                 e.to(device="cuda").to(torch.float16)))
        self.assertLess(nd, n / 4096)
        if _X86_HOST:
            self.assertEqual(nd, 0)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestGraphsMatchEager(unittest.TestCase):
    def test_graph_plans_equal_eager_plans(self):
        model = JEPAModel()
        model.jepa.to("cuda")
        model.prober.to("cuda")
        xh, ah, _ = make_inputs(256, 10, torch.float32, device="cuda")
        for pol in (None, Anytime(10, 256)):
            pe = MPPI(model, MPPIConfig(S=256, U=10, chunk=64), device="cuda")
            pg = MPPI(model, MPPIConfig(S=256, U=10, chunk=64, use_cuda_graphs=True), device="cuda")
            for _ in range(20):
                ue, _ = pe.plan(xh[0], ah[0], _ref(10, "cuda"), None, pol)
                ug, _ = pg.plan(xh[0], ah[0], _ref(10, "cuda"), None, pol)
                self.assertTrue(torch.equal(ue, ug))
            self.assertTrue(pg._graphs and not pg._graph_failed)


if __name__ == "__main__":
    unittest.main()
