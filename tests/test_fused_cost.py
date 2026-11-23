"""L-08c: the fused rollout + MPPI cost ONNX graph, the weighting graph, the planner's engine path and the
timing card's ``engine="fused"``.

Models: the JEPA with the default prober and with the L-23 P2 prober (D-036 a), small random prober weights
as in test_export_p2.py. Cost parity is max |d| / max(1, |c|) (the costs are O(1e4) on these near-hover
inputs, so an absolute 1e-5 is below float32 resolution); tol 1e-5, both noise spaces.
"""

import csv
import io
import tempfile
import unittest
import warnings
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_ONNX = True
except Exception:  # noqa: BLE001
    HAVE_ONNX = False

P2 = {"thrust_gain": True, "drag": True, "motor_lag": True}
TOL = 1e-5
U = 15


def _model(opts: dict, seed: int = 0):
    from latmpc.models import JEPAModel
    from latmpc.models.prober import PIProber
    torch.manual_seed(seed)
    m = JEPAModel(prober=PIProber(**opts))
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for p in m.prober.parameters():
            p.add_(0.05 * torch.randn(p.shape, generator=g))
    return m


def _rel(a, b) -> float:
    a, b = torch.as_tensor(a).double(), torch.as_tensor(b).double()
    return float(((a - b).abs() / b.abs().clamp_min(1.0)).max())


@unittest.skipUnless(HAVE_ONNX, "onnx / onnxruntime not installed")
class TestFusedCost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings("ignore")
        from latmpc.export.fused import OrtFusedCost, export_fused_cost
        from latmpc.export.onnx_export import OrtRollout, export_rollout
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.models = {"jepa": _model({}), "jepa_p2": _model(P2)}
        cls.fused = {k: export_fused_cost(m, U, cls.d) for k, m in cls.models.items()}
        cls.roll_p2 = export_rollout(cls.models["jepa_p2"], U, cls.d)
        # sessions are built once (about 1.3 s each for these unrolled graphs)
        cls.ort_roll = OrtRollout(cls.roll_p2, U)
        cls.ort_roll.action_bounds = cls.models["jepa_p2"].action_bounds
        cls.eng = {"jepa": OrtFusedCost(cls.fused["jepa"], U),
                   "jepa_p2": OrtFusedCost(cls.fused["jepa_p2"], U, rollout=cls.ort_roll,
                                           action_bounds=cls.models["jepa_p2"].action_bounds)}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_mixer_is_the_planners(self):
        from latmpc.export.fused import mixer_T
        from latmpc.plan.mppi import MPPI, MPPIConfig
        mp = MPPI(self.models["jepa"], MPPIConfig())
        self.assertTrue(torch.equal(mixer_T("wrench", torch.float64), mp._M.T))
        self.assertTrue(torch.equal(mixer_T("motor"), torch.eye(4)))

    def test_ort_fused_vs_mppi_torch_cost(self):
        # onnxruntime fused graph vs MPPI._rollout_cost (torch model.rollout + torch cost), both noise
        # spaces, both probers; S = 32 (export batch 4: dynamic axis)
        from latmpc.export.fused import check_fused_parity, sample_cost_inputs
        from latmpc.plan.mppi import MPPI, MPPIConfig
        for name, m in self.models.items():
            self.assertEqual(m.name, name)
            self.assertEqual(self.fused[name].name, f"{name}_cost_U{U}.onnx")
            eng = self.eng[name]
            for ns in ("wrench", "motor"):
                with self.subTest(model=name, noise_space=ns):
                    xh, ah, af, xr, ar, q, r, _ = sample_cost_inputs(32, U, torch.Generator().manual_seed(5), ns)
                    mp = MPPI(m, MPPIConfig(noise_space=ns))
                    mp._Q, mp._R = q, r                 # as plan() sets them
                    ref = mp._rollout_cost(xh, ah, af, xr, ar)
                    mpe = MPPI(eng, MPPIConfig(noise_space=ns))
                    mpe._Q, mpe._R = q, r
                    got = mpe._rollout_cost(xh, ah, af, xr, ar)
                    self.assertEqual(tuple(got.shape), (32,))
                    self.assertEqual(got.dtype, ref.dtype)
                    err = _rel(got, ref)
                    print(f"\n  fused vs torch cost {name} {ns}: max rel {err:.2e} "
                          f"(max |c| {float(ref.abs().max()):.3g})", end="")
                    self.assertLess(err, TOL)
                    if ns == "wrench":       # the export-time check (FusedCostWrapper in torch vs ORT)
                        self.assertLess(check_fused_parity(m, self.fused[name], S=8, U=U), TOL)

    def test_noise_space_changes_cost(self):
        from latmpc.export.fused import sample_cost_inputs
        eng = self.eng["jepa_p2"]
        ins = sample_cost_inputs(8, U, torch.Generator().manual_seed(2))
        cw = eng.rollout_cost(*ins)
        cm = eng.rollout_cost(*ins[:-1], None)
        self.assertGreater(float((cw - cm).abs().max()), 1e-3, "MT must reach the R term")

    def _plans(self, mod, ns, policy, lam, x, a, ref, n=3):
        from latmpc.plan.mppi import MPPI, MPPIConfig
        mp = MPPI(mod, MPPIConfig(S=96, U=U, noise_space=ns, chunk=32, seed=3, lam=lam))
        out, infos = [], []
        for _ in range(n):                      # warm-started calls: the engine path keeps state the same
            u, info = mp.plan(x, a, ref, policy=policy)
            out.append(u)
            infos.append(info)
        return torch.stack(out), infos

    def test_plan_fused_equals_torch_cost(self):
        # same seed/noise; Fixed and Anytime (3 chunks of 32); lam 1e-4 (Table II, near one-hot weights) and
        # 0.5 (spread weights, so cost differences reach the plan)
        from latmpc.export.fused import sample_cost_inputs
        from latmpc.plan.sched import Anytime, Fixed
        m = self.models["jepa_p2"]
        eng, ort_roll = self.eng["jepa_p2"], self.ort_roll      # both clamp to the model's action bounds
        self.assertEqual(eng.action_bounds, m.action_bounds)
        xh, ah, _, xr, ar, *_ = sample_cost_inputs(1, U, torch.Generator().manual_seed(9))
        ref = {"x_ref": xr, "a_ref": ar}
        for ns in ("wrench", "motor"):
            for pol in (Fixed(96, U), Anytime(U, 96)):
                for lam in (1e-4, 0.5):
                    with self.subTest(noise_space=ns, policy=type(pol).__name__, lam=lam):
                        uf, inf_f = self._plans(eng, ns, pol, lam, xh[0], ah[0], ref)
                        uo, inf_o = self._plans(ort_roll, ns, pol, lam, xh[0], ah[0], ref)
                        ut, _ = self._plans(m, ns, pol, lam, xh[0], ah[0], ref)
                        d_ort = float((uf - uo).abs().max())
                        d_torch = float((uf - ut).abs().max())
                        print(f"\n  plan fused vs ORT rollout+torch cost {ns} {type(pol).__name__} lam={lam:g}: "
                              f"{d_ort:.2e}; vs torch model: {d_torch:.2e}", end="")
                        self.assertLess(d_ort, TOL)
                        self.assertLess(d_torch, TOL)
                        self.assertEqual([i.S_used for i in inf_f], [i.S_used for i in inf_o])
                        self.assertEqual([i.chunks_done for i in inf_f], [i.chunks_done for i in inf_o])
                        self.assertLess(_rel(inf_f[-1].cost_min, inf_o[-1].cost_min), TOL)
        # the engine path really ran: the rollout_cost method was the one called
        calls = []
        orig = eng.rollout_cost
        eng.rollout_cost = lambda *t: (calls.append(1), orig(*t))[1]
        try:
            self._plans(eng, "wrench", Anytime(U, 96), 1e-4, xh[0], ah[0], ref, n=1)
        finally:
            del eng.rollout_cost
        self.assertEqual(len(calls), 3)
        self.assertEqual(eng.rollout(xh, ah, torch.full((1, U, 4), 6.4)).shape, (1, U, 18))

    def test_default_path_does_not_use_engine(self):
        # a model without rollout_cost takes model.rollout (unchanged reference path)
        from latmpc.plan.mppi import MPPI, MPPIConfig, trajectory_cost  # noqa: F401
        m = self.models["jepa"]
        self.assertFalse(hasattr(m, "rollout_cost"))
        mp = MPPI(m, MPPIConfig(S=16, U=U))
        calls = []
        orig = m.rollout
        m.rollout = lambda *t: (calls.append(1), orig(*t))[1]
        try:
            from latmpc.export.fused import sample_cost_inputs
            xh, ah, _, xr, ar, *_ = sample_cost_inputs(1, U, torch.Generator().manual_seed(1))
            mp.plan(xh[0], ah[0], {"x_ref": xr, "a_ref": ar})
        finally:
            del m.rollout
        self.assertEqual(len(calls), 1)

    def test_record_grid_model_and_fused(self):
        # timing card: model-only and fused cells, rollout and plan; model-only rows have no engine field
        from latmpc.timing import record_grid
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            man = d / "manifest.csv"
            kw = dict(n_warmup=1, n_reps=3, out_dir=d / "t", manifest_path=man, model_name="jepa_p2")
            eng = self.eng["jepa_p2"]
            for what in ("rollout", "plan"):
                record_grid("onnxruntime", lambda U: self.ort_roll, [16], [U], what=what, **kw)
                record_grid("onnxruntime", lambda U: eng, [16], [U], what=what, engine="fused", **kw)
            with self.assertRaises(ValueError):
                record_grid("onnxruntime", lambda U: self.ort_roll, [16], [U], engine="fused", **kw)
            got = list(csv.DictReader(man.open()))
            self.assertEqual(len(got), 4)
            for r, (what, fused) in zip(got, [("rollout", 0), ("rollout", 1), ("plan", 0), ("plan", 1)]):
                self.assertEqual(r["policy"], f"fixed-{what}")
                self.assertEqual("engine=fused" in r["notes"], bool(fused))
                self.assertEqual("_fused_" in Path(r["trace_path"]).name, bool(fused))
                self.assertTrue(Path(r["trace_path"]).is_file())
                self.assertGreater(float(r["p50"]), 0.0)
            self.assertNotIn("engine", got[0]["notes"])


class _CostStub:
    """rollout_cost returns preset costs and records the samples (to feed the weighting graph)."""
    name = "stub"

    def __init__(self, costs):
        self.costs, self.seen = costs, []

    def rollout(self, *a):
        raise AssertionError("engine path expected")

    def rollout_cost(self, x_hist, a_hist, a_fut, *rest):
        self.seen.append(a_fut.clone())
        i = sum(t.shape[0] for t in self.seen[:-1])
        return self.costs[i:i + a_fut.shape[0]]

    def cost_per_rollout_step(self):
        return {}


@unittest.skipUnless(HAVE_ONNX, "onnx / onnxruntime not installed")
class TestWeightingGraph(unittest.TestCase):
    def test_weighting_parity_with_plan(self):
        # the weighting graph vs MPPI.plan's own weighting (the stub's costs), cost_norm on/off, finite and
        # partly non-finite costs, lam spread and near one-hot
        warnings.filterwarnings("ignore")
        from latmpc.export.fused import OrtWeighting, export_weighting, sample_cost_inputs
        from latmpc.plan.mppi import MPPI, MPPIConfig
        from latmpc.plan.sched import Anytime
        S = 64
        xh, ah, _, xr, ar, *_ = sample_cost_inputs(1, U, torch.Generator().manual_seed(4))
        with tempfile.TemporaryDirectory() as d:
            for cn in (True, False):
                w = OrtWeighting(export_weighting(d, cn))
                for lam in (1e-4, 0.3, 50.0):
                    for bad in (False, True):
                        with self.subTest(cost_norm=cn, lam=lam, nonfinite=bad):
                            g = torch.Generator().manual_seed(int(lam * 10) + bad)
                            costs = (100.0 + 3.0 * torch.randn(S, generator=g)).float()
                            if bad:
                                costs[[3, 17]] = float("inf")
                                costs[40] = float("nan")
                            stub = _CostStub(costs)
                            mp = MPPI(stub, MPPIConfig(S=S, U=U, lam=lam, cost_norm=cn, chunk=16))
                            u, info = mp.plan(xh[0], ah[0], {"x_ref": xr, "a_ref": ar}, policy=Anytime(U, S))
                            a_done = torch.cat(stub.seen)
                            ug, st = w.weigh(costs, a_done, lam)
                            err = float((ug - u).abs().max())
                            self.assertLess(err, TOL, f"u err {err:.2e}")
                            self.assertLess(_rel(st[0], info.cost_min), TOL)
                            self.assertLess(_rel(st[1], info.cost_mean), TOL)
                            self.assertEqual(int(st[2]), S - 3 * bad)
            # all non-finite: c_min = inf (the caller raises, as plan() does)
            ug, st = w.weigh(torch.full((4,), float("inf")), torch.zeros(4, U, 4), 1e-4)
            self.assertFalse(np.isfinite(float(st[0])))


@unittest.skipUnless(HAVE_ONNX, "onnx / onnxruntime not installed")
class TestTimingFused(unittest.TestCase):
    def test_cli_engine_fused(self):
        warnings.filterwarnings("ignore")
        from latmpc.timing import cli
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            man = d / "manifest.csv"
            with redirect_stdout(io.StringIO()):
                rc = cli.main(["--backend", "onnxruntime", "--model", "jepa_p2", "--engine", "fused",
                               "--S", "8", "--U", "10", "--what", "plan", "--n-warmup", "1", "--n-reps", "3",
                               "--manifest", str(man), "--out-dir", str(d / "timing"),
                               "--work-dir", str(d / "export")])
            self.assertEqual(rc, 0)
            rows = list(csv.DictReader(man.open()))
            self.assertEqual(len(rows), 1)
            self.assertIn("engine=fused", rows[0]["notes"])
            self.assertTrue((d / "export" / "jepa_p2_cost_U10.onnx").is_file())
            self.assertFalse((d / "export" / "jepa_p2_U10.onnx").exists())
        with self.assertRaises(SystemExit):
            cli.main(["--backend", "torch-cpu", "--engine", "fused", "--manifest", "/nonexistent/m.csv"])


if __name__ == "__main__":
    unittest.main()
