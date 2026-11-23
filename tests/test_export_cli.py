"""L-20b: ONNX export CLI from a checkpoint, calibration CLI from an HDF5 file, committed artefacts.

Uses the committed g1cpu-jepa-s0 checkpoint (100 kB) for one small U and a tiny synthetic HDF5
written here (no data generation), so the suite gains only a few seconds.
"""

import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_ONNX = True
except Exception:  # noqa: BLE001
    HAVE_ONNX = False

ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / "weights" / "ckpt" / "g1cpu-jepa-s0.pt"
CKPT_P2 = ROOT / "weights" / "ckpt" / "g1cpu-jepa_p2-s0.pt"
MB = 1e6
ONNX_DIR, CALIB_DIR = ROOT / "weights" / "onnx", ROOT / "weights" / "calib"
# Inside the research repository these weights are tracked, so a missing file must fail, not skip. AGENTS.md is never
# exported (collaboration/tools/release/allowlist.txt), so it marks the research repo.
IN_REPO = (ROOT.parents[1] / "AGENTS.md").is_file()


def _absent(*paths: Path) -> str:
    """Skip reason naming the missing paths (weights/ is not part of every checkout, e.g. a release)."""
    return "absent: " + ", ".join(str(p.relative_to(ROOT)) for p in paths if not p.exists())


def synth_h5(path: Path, n_ep: int = 6, T: int = 40, seed: int = 0) -> Path:
    """Minimal file in the gen.py layout that ``windows`` reads: /episodes/<k>/{x,a}, /splits."""
    rng = np.random.default_rng(seed)
    with h5py.File(path, "w") as f:
        for e in range(n_ep):
            g = f.create_group(f"episodes/{e:05d}")
            g["x"] = rng.standard_normal((T, 18))
            g["a"] = 6.4 + rng.standard_normal((T, 4))
        f["splits/train"] = np.arange(0, n_ep - 2)
        f["splits/val"] = np.array([n_ep - 2])
        f["splits/test"] = np.array([n_ep - 1])
    return path


@unittest.skipUnless(HAVE_ONNX, "onnx/onnxruntime not installed")
class TestExportCli(unittest.TestCase):
    @unittest.skipUnless(IN_REPO or CKPT.is_file(), _absent(CKPT))
    def test_export_parity_and_forced_failure(self):
        from latmpc.export import onnx_export
        with tempfile.TemporaryDirectory() as d:
            rc = onnx_export.main(["--ckpt", str(CKPT), "--U", "3", "--out-dir", d])
            self.assertEqual(rc, 0)
            p = Path(d) / "g1cpu-jepa-s0_U3.onnx"
            self.assertTrue(p.is_file())
            from latmpc.export import check_parity
            from latmpc.train import load_model
            self.assertLess(check_parity(load_model(CKPT), p, S=4, U=3), 1e-4)
            # tol 0 can never pass (err < 0 is false): nonzero exit, and the existing file
            # of the same name is left untouched (no bad file in out_dir)
            before = p.read_bytes()
            self.assertNotEqual(onnx_export.main(["--ckpt", str(CKPT), "--U", "3", "--out-dir", d,
                                                  "--tol", "0"]), 0)
            self.assertEqual(p.read_bytes(), before)
            self.assertNotEqual(onnx_export.main(["--ckpt", str(CKPT), "--U", "3", "--out-dir", d,
                                                  "--name", "t", "--tol", "0"]), 0)
            self.assertEqual(sorted(f.name for f in Path(d).iterdir()), ["g1cpu-jepa-s0_U3.onnx"])

    @unittest.skipUnless(IN_REPO or CKPT_P2.is_file(), _absent(CKPT_P2))
    def test_exports_a_hist_prober(self):
        # L-39 lifted L-20b's refusal: a P2 checkpoint (prober needs a_hist) now exports
        from latmpc.export import onnx_export
        with tempfile.TemporaryDirectory() as d:
            rows = onnx_export.export_checkpoint(CKPT_P2, [3], d)
            self.assertLess(rows[0]["max_abs_err"], 1e-4)
            self.assertEqual(rows[0]["prober_opts"], ["drag", "motor_lag", "thrust_gain"])


class TestCalibCli(unittest.TestCase):
    def test_shapes_dtype_and_size_limit(self):
        from latmpc.export import calib
        with tempfile.TemporaryDirectory() as d:
            h5 = synth_h5(Path(d) / "s.h5")
            out = Path(d) / "c"
            rc = calib.main(["--h5", str(h5), "--U", "5", "8", "--n", "16", "--seed", "0",
                             "--out-dir", str(out)])
            self.assertEqual(rc, 0)
            for U in (5, 8):
                a = {n: np.load(out / f"s_U{U}.{n}.npy") for n in calib.NAMES}
                self.assertEqual(a["x_hist"].shape, (16, 10, 18))
                self.assertEqual(a["a_hist"].shape, (16, 10, 4))
                self.assertEqual(a["a_fut"].shape, (16, U, 4))
                self.assertTrue(all(v.dtype == np.float32 for v in a.values()))
            rc = calib.main(["--h5", str(h5), "--U", "5", "--n", "16", "--out-dir", str(out),
                             "--prefix", "big", "--max-mb", "0.001"])
            self.assertEqual(rc, 1)
            self.assertEqual(list(out.glob("big*")), [])     # oversize files are not written
            # an over-limit call leaves pre-existing files of the same name untouched
            before = {f.name: f.read_bytes() for f in out.glob("s_U5.*.npy")}
            self.assertEqual(len(before), 3)
            rc = calib.main(["--h5", str(h5), "--U", "5", "--n", "8", "--seed", "1",
                             "--out-dir", str(out), "--max-mb", "0.001"])
            self.assertEqual(rc, 1)
            self.assertEqual({f.name: f.read_bytes() for f in out.glob("s_U5.*.npy")}, before)
            self.assertEqual([p for p in out.iterdir() if p.name.startswith(".")], [])


class TestCommittedArtefacts(unittest.TestCase):
    @unittest.skipUnless(IN_REPO or (ONNX_DIR.is_dir() and CALIB_DIR.is_dir()), _absent(ONNX_DIR, CALIB_DIR))
    def test_onnx_and_calib_present_within_limits(self):
        onnx_dir, calib_dir = ONNX_DIR, CALIB_DIR
        for U in (10, 15, 20):
            files = list(onnx_dir.glob(f"*_U{U}.onnx"))
            self.assertTrue(files, f"no committed *_U{U}.onnx")
            for f in files:
                self.assertLessEqual(f.stat().st_size, 5 * MB, f)
            for n in ("x_hist", "a_hist", "a_fut"):
                self.assertTrue(list(calib_dir.glob(f"*_U{U}.{n}.npy")), f"no calib U={U} {n}")
        npy = list(calib_dir.glob("*.npy"))
        self.assertLessEqual(sum(f.stat().st_size for f in npy), 5 * MB)


if __name__ == "__main__":
    unittest.main()
