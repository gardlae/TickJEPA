"""Draft A3: a sealed held-out prediction (latmpc.analysis.sealed) on synthetic confirmatory rows."""

import csv
import tempfile
import unittest
from pathlib import Path

from latmpc.analysis import prereg as P
from latmpc.analysis import sealed as SP
from tests.test_prereg_scoring import l1_rows


class TestSealed(unittest.TestCase):
    def test_seal_refuses_once_the_unit_has_flown(self):
        with self.assertRaises(ValueError):
            SP.seal(l1_rows(), "pi5")

    def test_seal_then_score_planted_envelope(self):
        rows = l1_rows(seed=2, difficulty=0.0)
        before = [r for r in rows if r["device"] != "pi5"]
        sealed = SP.seal(before, "pi5")
        self.assertEqual(sealed["units"], ["cloud-x86", "orin-nano", "orin-nano-cpu"])
        self.assertEqual(sealed["n_train"], 72)
        rep = SP.score(rows, sealed, n_boot=300)
        self.assertTrue(rep["coefficients_reproduced"])
        self.assertEqual(rep["n_test"], 24)
        self.assertEqual(rep["verdict"], "prediction holds", rep["test"])
        self.assertEqual(len(rep["cells"]), 4)
        for c in rep["cells"]:
            self.assertLessEqual(c["band_m"][0], c["observed_geo_mean_m"])
            self.assertLessEqual(c["observed_geo_mean_m"], c["band_m"][1])

    def test_offset_unit_fails(self):
        rows = l1_rows(seed=2, difficulty=0.0, offsets={"pi5": 0.7})
        sealed = SP.seal([r for r in rows if r["device"] != "pi5"], "pi5")
        self.assertEqual(SP.score(rows, sealed, n_boot=300)["verdict"], "prediction fails")

    def test_tampered_seal_is_refused(self):
        rows = l1_rows(seed=2, difficulty=0.0)
        sealed = SP.seal([r for r in rows if r["device"] != "pi5"], "pi5")
        sealed["fit"]["coef"][1] += 0.01
        with self.assertRaises(ValueError):
            SP.score(rows, sealed)

    def test_predict_from_trace(self):
        rows = l1_rows(seed=2, difficulty=0.0)
        sealed = SP.seal([r for r in rows if r["device"] != "pi5"], "pi5")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "timing_plan_torch-cpu_fp32_S256_U10_x.csv"
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["latency_s", "S", "U", "what"])
                for i in range(100):
                    w.writerow([0.008 if i < 80 else 0.02, 256, 10, "plan"])
            r = SP.predict_from_trace(sealed, p)
        self.assertEqual(r["B"], 2560.0)
        self.assertAlmostEqual(r["m"], 0.2)
        self.assertAlmostEqual(r["lambda"], 2.0)
        self.assertLess(r["band_m"][0], r["predicted_rmse_m"])
        self.assertLess(r["predicted_rmse_m"], r["band_m"][1])


if __name__ == "__main__":
    unittest.main()


class TestSealedA3Fixes(unittest.TestCase):
    """A3 critic fixes (2026-11-20): any prereg row of the unit blocks the seal, prospectiveness, range."""

    def _rows(self):
        return l1_rows(seed=2, difficulty=0.0)

    def test_any_prereg_row_of_the_unit_blocks_the_seal(self):
        rows = [r for r in self._rows() if r["device"] != "pi5"]
        extra = dict(rows[0], device="pi5", model="exact", run_id="20261121-000000-deadbeef")
        with self.assertRaises(ValueError):
            SP.seal(rows + [extra], "pi5")
        dirty = dict(rows[0], device="pi5", dirty="true", run_id="20261121-000000-deadbee1")
        with self.assertRaises(ValueError):
            SP.seal(rows + [dirty], "pi5")

    def test_rows_recorded_before_the_seal_are_flagged(self):
        rows = self._rows()
        sealed = SP.seal([r for r in rows if r["device"] != "pi5"], "pi5")
        sealed["sealed_utc"] = "2030-01-01T00:00:00+00:00"
        renamed = [dict(r, run_id=f"20261101-000000-{i:08x}") if r["device"] == "pi5" else r
                   for i, r in enumerate(rows)]
        rep = SP.score(renamed, sealed, n_boot=50)
        self.assertEqual(len(rep["rows_before_seal"]), rep["n_test"])
        self.assertTrue(rep["verdict"].startswith("not prospective"))

    def test_range_and_provenance_recorded(self):
        rows = self._rows()
        sealed = SP.seal([r for r in rows if r["device"] != "pi5"], "pi5", dirty="false", manifest_sha256="ab")
        self.assertEqual(sealed["amendment"], "A3")
        self.assertEqual(sealed["dirty"], "false")
        self.assertIn("log_lambda", sealed["train_range"])
        rep = SP.score(rows, sealed, n_boot=50)
        self.assertIsInstance(rep["n_outside_train_range"], int)
        self.assertIn("n_test_skipped", rep)

    def test_cli_refuses_to_overwrite_a_seal(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "seal.json"
            out.write_text("{}")
            with self.assertRaises(SystemExit):
                SP.main(["seal", "--manifest", str(Path(d) / "m.csv"), "--out", str(out)])

    def test_trace_mixing_S_is_refused(self):
        sealed = SP.seal([r for r in self._rows() if r["device"] != "pi5"], "pi5")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.csv"
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["latency_s", "S", "U", "what"])
                w.writerow([0.008, 256, 10, "plan"])
                w.writerow([0.008, 512, 10, "plan"])
            with self.assertRaises(ValueError):
                SP.predict_from_trace(sealed, p)
