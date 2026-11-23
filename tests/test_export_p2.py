"""L-39: ONNX export of the L-23 probers P2 (jepa_p2) and P4 (jepa_p4), and ``--model jepa_p2`` in
the timing CLI.

The probers get small random weights (an untrained prober has zero last layers, so the gain would be
exactly 1 and the residual 0, and parity would not test them). Parity is torch float32 vs onnxruntime
CPU, max abs error < 1e-4, at U = 15 (and U in {10, 20} too with LATMPC_SLOW=1, about 9 s more).
"""

import csv
import hashlib
import io
import os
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
P4 = {**P2, "zero_latent_residual": True}
TOL = 1e-4
US = (10, 15, 20) if os.environ.get("LATMPC_SLOW") == "1" else (15,)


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


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@unittest.skipUnless(HAVE_ONNX, "onnx / onnxruntime not installed")
class TestExportP2P4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        warnings.filterwarnings("ignore")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_parity_p2_p4(self):
        from latmpc.export.onnx_export import check_parity, export_rollout
        for opts, name in ((P2, "jepa_p2"), (P4, "jepa_p4")):
            m = _model(opts)
            self.assertEqual(m.name, name)
            for U in US:
                with self.subTest(model=name, U=U):
                    path = export_rollout(m, U, self.d)
                    self.assertEqual(path.name, f"{name}_U{U}.onnx")
                    err = check_parity(m, path, S=8, U=U, tol=TOL)   # raises if >= TOL
                    self.assertLess(err, TOL)

    def test_parity_with_saturated_history_and_dynamic_batch(self):
        # thrust commands outside [a_min, a_max] exercise the motor-lag clamp in the graph; S = 3
        # (export example batch is 4) checks the dynamic batch axis; output must depend on a_hist
        from latmpc.export.onnx_export import ExportWrapper, export_rollout, make_session, sample_inputs
        m = _model(P2, seed=3)
        U = 15
        path = export_rollout(m, U, self.d, name="sat_p2")
        g = torch.Generator().manual_seed(7)
        xh, ah, af = sample_inputs(3, U, g)
        ah[:, ::2] = 20.0
        ah[:, 1::3] = -2.0
        af[:, 0] = 15.0
        wrap = ExportWrapper(m).float()
        sess = make_session(path)
        with torch.no_grad():
            ref = wrap(xh, ah, af).numpy()
            ref_hover = wrap(xh, torch.full_like(ah, 6.4), af).numpy()
        got = sess.run(None, {"x_hist": xh.numpy(), "a_hist": ah.numpy(), "a_fut": af.numpy()})[0]
        self.assertLess(float(np.max(np.abs(ref - got))), TOL)
        self.assertGreater(float(np.max(np.abs(ref - ref_hover))), 1e-3, "a_hist must reach the prober")

    def test_default_prober_export_unchanged(self):
        # the default prober ignores a_hist in integrate(): same file bytes as the pre-L-39 wrapper,
        # which called integrate without a_hist
        from latmpc.export import onnx_export as oe
        from latmpc.models import JEPAModel
        torch.manual_seed(0)
        m = JEPAModel()
        self.assertEqual(m.name, "jepa")
        new = oe.export_rollout(m, 10, self.d / "new")

        class OldWrapper(oe.ExportWrapper):
            def forward(self, x_hist, a_hist, a_fut):
                s = self.jepa.latents(x_hist, a_hist, a_fut)[:, :-1]
                return self.prober.integrate(x_hist[:, -1], a_fut, s)

        orig = oe.ExportWrapper
        oe.ExportWrapper = OldWrapper
        try:
            old = oe.export_rollout(m, 10, self.d / "old")
        finally:
            oe.ExportWrapper = orig
        self.assertEqual(_sha(new), _sha(old))
        self.assertLess(oe.check_parity(m, new, U=10), TOL)


@unittest.skipUnless(HAVE_ONNX, "onnx / onnxruntime not installed")
class TestTimingCliModel(unittest.TestCase):
    def test_prober_opts_for(self):
        from latmpc.timing.cli import prober_opts_for
        self.assertEqual(prober_opts_for("jepa"), {})
        self.assertEqual(prober_opts_for("jepa_p2"), P2)
        self.assertEqual(prober_opts_for("jepa_p4"), P4)

    def test_cli_onnxruntime_jepa_p2_manifest_row(self):
        warnings.filterwarnings("ignore")
        from latmpc.timing import cli
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            man = d / "manifest.csv"
            with redirect_stdout(io.StringIO()):
                rc = cli.main(["--backend", "onnxruntime", "--model", "jepa_p2", "--S", "8", "--U", "15",
                               "--n-warmup", "2", "--n-reps", "5", "--manifest", str(man),
                               "--out-dir", str(d / "timing"), "--work-dir", str(d / "export")])
            self.assertEqual(rc, 0)
            rows = list(csv.DictReader(man.open()))
            self.assertEqual(len(rows), 1)
            r = rows[0]
            self.assertEqual((r["model"], r["kind"], r["device"], r["S"], r["U"]),
                             ("jepa_p2", "timing", "cpu", "8", "15"))
            self.assertIn("backend=onnxruntime", r["notes"])
            self.assertIn("providers=CPUExecutionProvider", r["notes"])
            self.assertTrue(Path(r["trace_path"]).is_file())
            self.assertTrue((d / "export" / "jepa_p2_U15.onnx").is_file())
            self.assertFalse((d / "export" / "jepa_U15.onnx").exists())

    def test_cli_rejects_exact_on_onnx(self):
        from latmpc.timing import cli
        with self.assertRaises(SystemExit):
            cli.main(["--backend", "onnxruntime", "--model", "exact", "--S", "8", "--U", "5",
                      "--manifest", "/nonexistent/m.csv"])


if __name__ == "__main__":
    unittest.main()
