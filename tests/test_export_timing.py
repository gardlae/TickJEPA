"""L-10a: ONNX export parity, CPU timing smoke, tegrastats parsing, trt import guard."""

import csv
import tempfile
import unittest
from pathlib import Path

import torch

from latmpc.manifest import COLUMNS, read_manifest
from latmpc.timing.recorder import TRACE_COLUMNS, record_grid
from latmpc.timing.tegrastats import PowerSampler, integrate_energy, parse_line

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_ONNX = True
except Exception:  # noqa: BLE001
    HAVE_ONNX = False

# [assume, verify on device] realistic JetPack 6 / older formats, written from memory.
LINE_ORIN = ("11-07-2026 12:00:01 RAM 2400/7620MB (lfb 1x4MB) SWAP 0/3810MB (cached 0MB) "
             "CPU [12%@1510,8%@1510,5%@1510,3%@1510,off,off] EMC_FREQ 0%@2133 "
             "GR3D_FREQ 45%@[624] NVDEC off NVJPG off VIC off OFA off APE 200 "
             "cpu@45.2C soc2@44C gpu@46.1C tj@46.1C VDD_IN 5120mW/5200mW "
             "VDD_CPU_GPU_CV 1200mW/1250mW VDD_SOC 1500mW/1520mW")
LINE_OLD = ("RAM 1500/3956MB (lfb 2x4MB) SWAP 0/1978MB (cached 0MB) CPU [30%@1479,20%@1479,"
            "10%@1479,5%@1479] EMC_FREQ 4%@1600 GR3D_FREQ 9%@921 PLL@40C CPU@42.5C "
            "VIN_SYS_5V0 3010mW/2980mW VDDQ_VDD2_1V8AO 300mW/290mW")


class TestTegrastats(unittest.TestCase):
    def test_orin_line(self):
        d = parse_line(LINE_ORIN)
        self.assertEqual(d["power_mw"], 5120.0)
        self.assertEqual(d["rails"]["VDD_SOC"], 1500.0)
        self.assertEqual(d["gpu_mhz"], 624.0)
        self.assertEqual(d["gpu_util"], 45.0)
        self.assertEqual(d["cpu_mhz"], [1510.0] * 4 + [None, None])
        self.assertEqual(d["temps"]["tj"], 46.1)
        self.assertEqual(d["temps"]["cpu"], 45.2)

    def test_old_line(self):
        d = parse_line(LINE_OLD)
        self.assertEqual(d["power_mw"], 3010.0)
        self.assertEqual(d["gpu_mhz"], 921.0)
        self.assertEqual(d["temps"]["CPU"], 42.5)

    def test_missing_fields(self):
        d = parse_line("garbage")
        self.assertIsNone(d["power_mw"])
        self.assertIsNone(d["gpu_mhz"])
        self.assertIsNone(d["cpu_mhz"])

    def test_energy_integration(self):
        # 2000 mW for [0,1), then 4000 mW from t=1: over [0,3] -> 2 + 8 = 10 J
        self.assertAlmostEqual(integrate_energy([(0.0, 2000.0), (1.0, 4000.0)], 0.0, 3.0), 10.0)
        self.assertAlmostEqual(integrate_energy([(0.0, 2000.0), (1.0, 4000.0)], 0.5, 1.5), 3.0)
        self.assertIsNone(integrate_energy([], 0.0, 1.0))

    def test_sampler_feed_and_noop(self):
        s = PowerSampler(exe=None)       # off-Jetson: no-op
        with s:
            self.assertFalse(s.active)
        s.feed(LINE_ORIN, t=0.0)
        s.feed(LINE_ORIN, t=1.0)
        self.assertAlmostEqual(s.energy_j(0.0, 1.0), 5.12)
        self.assertAlmostEqual(s.mean_power_w(0.0, 1.0), 5.12)


@unittest.skipUnless(HAVE_ONNX, "onnx/onnxruntime not installed")
class TestOnnx(unittest.TestCase):
    def test_parity_dynamic_batch(self):
        from latmpc.export.onnx_export import check_parity, export_rollout
        from latmpc.models import JEPAModel
        torch.manual_seed(0)
        m = JEPAModel()
        for p in list(m.jepa.parameters()) + list(m.prober.parameters()):
            if p.dim() > 1:                     # non-trivial weights (prober head starts at 0)
                torch.nn.init.normal_(p, 0, 0.05)
        with tempfile.TemporaryDirectory() as d:
            path = export_rollout(m, 12, d)
            self.assertTrue(path.name.endswith("_U12.onnx"))
            for S in (1, 7, 64):                # batch is dynamic
                err = check_parity(m, path, S=S, tol=1e-4)
                self.assertLess(err, 1e-4)
            from latmpc.export.onnx_export import OrtRollout
            from latmpc.timing.recorder import make_inputs
            out = OrtRollout(path, 12).rollout(*make_inputs(5, 12))
            self.assertEqual(tuple(out.shape), (5, 12, 18))
            # no silent provider fallback: a "GPU" cell must never be CPU timing (critic fix 1)
            import onnxruntime as ort
            if "CUDAExecutionProvider" not in ort.get_available_providers():
                with self.assertRaises(RuntimeError):
                    OrtRollout(path, 12, providers=("CUDAExecutionProvider", "CPUExecutionProvider"))
            self.assertEqual(OrtRollout(path, 12).providers[0], "CPUExecutionProvider")

    def test_intra_op_threads_follow_omp(self):
        """onnxruntime's default ignores the process CPU mask (Orin, 2026-11-19), so sessions take
        OMP_NUM_THREADS; timing rows record it in notes and in the config hash (onnxruntime only)."""
        import os
        from unittest import mock
        from latmpc.export.onnx_export import OrtRollout, export_rollout
        from latmpc.export.onnx_export import ort_threads
        from latmpc.models import JEPAModel
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "2"}):
            self.assertEqual(ort_threads(), 2)
            self.assertEqual(ort_threads(3), 3)
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": ""}):
            self.assertEqual(ort_threads(), 0)                  # onnxruntime's default
        with tempfile.TemporaryDirectory() as d:
            path = export_rollout(JEPAModel(), 3, d)
            hashes = {}
            for n in ("1", "2"):
                with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": n}):
                    self.assertEqual(OrtRollout(path, 3).threads, int(n))
                    rows = record_grid("onnxruntime", path, [4], [3], 1, 2, what="rollout",
                                       device="test", device_mode="t", out_dir=d,
                                       manifest_path=Path(d) / f"m{n}.csv")
                self.assertIn(f"ort_threads={n}", rows[0]["notes"])
                hashes[n] = rows[0]["config_hash"]
            self.assertNotEqual(hashes["1"], hashes["2"])
            # pinned after construction (the LIVE loop's order): one rebuild, then none
            if hasattr(os, "sched_setaffinity") and len(os.sched_getaffinity(0)) > 1:
                from latmpc.timing.recorder import make_inputs
                r, old = OrtRollout(path, 3), os.sched_getaffinity(0)
                first = r.sess
                try:
                    os.sched_setaffinity(0, {min(old)})
                    r.rollout(*make_inputs(4, 3))
                    r.rollout(*make_inputs(4, 3))
                finally:
                    os.sched_setaffinity(0, old)
                self.assertIsNot(r.sess, first)
                self.assertEqual(r.rebuilds, 1)


class TestTimingSmoke(unittest.TestCase):
    def test_grid_cpu(self):
        from latmpc.models import JEPAModel
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "manifest.csv"
            rows = record_grid("torch-cpu", JEPAModel(), [8, 16], [3, 5], 1, 3, what="rollout",
                               device="testcpu", device_mode="none", precision="fp32",
                               out_dir=d, manifest_path=man)
            self.assertEqual(len(rows), 4)
            mrows = read_manifest(man)
            self.assertEqual(len(mrows), 4)
            for r in mrows:
                self.assertEqual(r["kind"], "timing")
                self.assertEqual(r["device"], "testcpu")
                self.assertEqual(r["device_mode"], "none")
                self.assertTrue(0 < float(r["p50"]) <= float(r["p95"]) <= float(r["p99"]))
                self.assertIn("backend=torch-cpu", r["notes"])
                with open(r["trace_path"], newline="") as fh:
                    tr = list(csv.DictReader(fh))
                self.assertEqual(tuple(tr[0].keys()), TRACE_COLUMNS)
                self.assertEqual(len(tr), 3)            # warm-up excluded
                self.assertEqual(int(tr[0]["S"]), int(r["S"]))
                self.assertEqual(int(tr[0]["U"]), int(r["U"]))
                self.assertGreater(float(tr[0]["latency_s"]), 0)
                self.assertEqual(tr[0]["precision"], "fp32")
            self.assertEqual({(r["S"], r["U"]) for r in mrows},
                             {("8", "3"), ("16", "3"), ("8", "5"), ("16", "5")})
            self.assertEqual(set(mrows[0]), set(COLUMNS))

    def test_plan_cpu(self):
        from latmpc.models import JEPAModel
        with tempfile.TemporaryDirectory() as d:
            rows = record_grid("torch-cpu", JEPAModel(), [8], [3], 1, 2, what="plan",
                               device="testcpu", device_mode="", precision="fp32", out_dir=d,
                               manifest_path=Path(d) / "m.csv")
            self.assertEqual(rows[0]["policy"], "fixed-plan")

    def test_bad_backend(self):
        with self.assertRaises(ValueError):
            record_grid("nope", None, [1], [1], 0, 1)


class TestTrtGuard(unittest.TestCase):
    def test_import_and_skip(self):
        from latmpc.export import trt
        if not trt.HAVE_TRT:
            with self.assertRaises(RuntimeError):
                trt.TRTRollout("missing.plan", 10)
        cmd = trt.trtexec_command("m_U10.onnx", "int8", "m.plan", U=10, calib_cache="c.cache")
        self.assertIn("--int8", cmd)
        self.assertIn("--minShapes=x_hist:64x10x18,a_hist:64x10x4,a_fut:64x10x4", cmd)
        self.assertIn("--maxShapes=x_hist:1024x10x18,a_hist:1024x10x4,a_fut:1024x10x4", cmd)
        with self.assertRaises(ValueError):
            trt.build_engine("m.onnx", "int8", U=10)    # int8 without calibration data
        # trtexec INT8 without a calibration cache is refused, never built uncalibrated (fix 2)
        with self.assertRaises(RuntimeError):
            trt.build_with_trtexec("m.onnx", "int8", "m.plan", U=10)
        # cached engine names carry precision, S profile and calibration set (stale-engine guard)
        a = trt.engine_path("m_U10.onnx", "int8", (64, 512, 1024), calib="runs/calibA")
        b = trt.engine_path("m_U10.onnx", "int8", (64, 256, 1024), calib="runs/calibA")
        c = trt.engine_path("m_U10.onnx", "int8", (64, 512, 1024), calib="runs/calibB")
        self.assertEqual(len({a, b, c}), 3)


if __name__ == "__main__":
    unittest.main()
