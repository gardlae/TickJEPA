"""Tests of the examples (WP R-05). From the repository root:

  python3 -m unittest discover -s examples

The Orin timing card is looked for in ``$TIMING_CARD_DIR``, then ``examples/timing-card/orin-nano/MAXN_SUPER``
(release tree) and ``experiments/latent-mpc/traces/orin-nano/MAXN_SUPER/timing`` (source repository),
in this directory's parents; the test is skipped if none exists.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if (HERE.parent / "latmpc").is_dir():          # release tree: latmpc/ beside examples/
    sys.path.insert(0, str(HERE.parent))

import validate_timing_card as vtc  # noqa: E402

CARD_REL = ("examples/timing-card/orin-nano/MAXN_SUPER",
            "experiments/latent-mpc/traces/orin-nano/MAXN_SUPER/timing")
HEADER = "latency_s,S,U,t,device,device_mode,precision,backend,what,call"
GOOD_ROWS = ["0.0071,512,10,0.0,orin-nano,MAXN_SUPER,fp16,tensorrt,plan,0",
             "0.0069,512,10,0.0072,orin-nano,MAXN_SUPER,fp16,tensorrt,plan,1"]


def orin_card_dir() -> Path | None:
    env = os.environ.get("TIMING_CARD_DIR")
    if env:
        return Path(env) if Path(env).is_dir() else None
    for base in (HERE, *HERE.parents):
        for rel in CARD_REL:
            if (base / rel).is_dir():
                return base / rel
    return None


def _has_torch() -> bool:
    try:
        import torch  # noqa: F401
        import latmpc  # noqa: F401
        return True
    except ImportError:
        return False


class TestHarnessExample(unittest.TestCase):
    def _run(self, *args) -> tuple[dict, float]:
        env = dict(os.environ)
        root = HERE.parent
        if (root / "latmpc").is_dir():
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, str(HERE / "harness_without_our_model.py"), "--json", *args],
                           capture_output=True, text=True, env=env, timeout=300)
        wall = time.perf_counter() - t0
        self.assertEqual(r.returncode, 0, r.stderr[-3000:])
        return json.loads(r.stdout.strip().splitlines()[-1]), wall

    @unittest.skipUnless(_has_torch(), "latmpc or torch not importable")
    def test_nominal_runs_on_cpu_under_two_minutes(self):
        out, wall = self._run("--model", "nominal")
        self.assertLess(wall, 120.0)
        self.assertEqual(out["model"], "nominal")
        self.assertEqual(len(out["episodes"]), 3)
        for ep in out["episodes"]:
            for k in ("ideal", "quantile"):
                self.assertTrue(math.isfinite(ep[k]["rmse_pos"]))
                self.assertGreaterEqual(ep[k]["miss_rate"], 0.0)
            self.assertEqual(ep["ideal"]["miss_rate"], 0.0)       # zero latency: no call is late

    @unittest.skipUnless(_has_torch(), "latmpc or torch not importable")
    def test_user_model_and_constant_clock(self):
        out, wall = self._run("--model", "user", "--clock", "CONSTANT", "--episodes", "1")
        self.assertLess(wall, 120.0)
        self.assertEqual(out["model"], "user_rigid_body")
        self.assertTrue(math.isfinite(out["episodes"][0]["constant"]["rmse_pos"]))


class TestTimingCardSchema(unittest.TestCase):
    def setUp(self):
        self.schema = vtc.load_schema()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _write(self, name: str, lines) -> Path:
        p = Path(self.tmp.name) / name
        p.write_text("\n".join(lines) + "\n")
        return p

    def test_schema_header_matches_recorder(self):
        try:
            from latmpc.timing.recorder import BACKENDS, TRACE_COLUMNS
        except ImportError:
            self.skipTest("latmpc not importable")
        self.assertEqual(tuple(self.schema["x-csv"]["header"]), TRACE_COLUMNS)
        self.assertEqual(tuple(self.schema["properties"]["backend"]["enum"]), BACKENDS)

    def test_good_file_passes(self):
        p = self._write("timing_plan_tensorrt_fp16_S512_U10_20261114-144409.csv", [HEADER, *GOOD_ROWS])
        self.assertEqual(vtc.validate_file(p, self.schema), [])
        self.assertEqual(vtc.main([str(p), "--quiet"]), 0)

    def test_cpp_and_fused_names_pass(self):
        for name in ("timing_plan_cpp_tensorrt_fp16_S512_U10_20261114-105749.csv",
                     "timing_plan_fused_tensorrt_fp16_S512_U10_20261114-105749.csv"):
            with self.subTest(name):
                self.assertEqual(vtc.validate_file(self._write(name, [HEADER, *GOOD_ROWS]), self.schema), [])

    def test_leading_cadence_line_passes(self):
        p = self._write("timing_plan_tensorrt_fp16_S512_U10_20261114-144409.csv",
                        ["# cadence_s: 0.05", HEADER, *GOOD_ROWS])
        self.assertEqual(vtc.validate_file(p, self.schema), [])
        p.write_text("\n".join([HEADER, "# cadence_s: 0.05", *GOOD_ROWS]) + "\n")
        self.assertTrue(vtc.validate_file(p, self.schema), "only a leading cadence line is allowed")

    def test_malformed_files_fail(self):
        bad = {
            "bad_header": ["latency,S,U,t,device,device_mode,precision,backend,what,call", *GOOD_ROWS],
            "negative_latency": [HEADER, GOOD_ROWS[0], GOOD_ROWS[1].replace("0.0069", "-0.0069", 1)],
            "wrong_what": [HEADER, GOOD_ROWS[0], GOOD_ROWS[1].replace(",plan,", ",inference,")],
            "wrong_backend": [HEADER, GOOD_ROWS[0].replace("tensorrt", "tflite"), GOOD_ROWS[1]],
            "wrong_precision": [HEADER, GOOD_ROWS[0].replace("fp16", "bf16"), GOOD_ROWS[1]],
            "non_int_S": [HEADER, GOOD_ROWS[0].replace(",512,", ",512.5,"), GOOD_ROWS[1]],
            "nan_latency": [HEADER, "nan" + GOOD_ROWS[0][6:], GOOD_ROWS[1]],
            "call_gap": [HEADER, GOOD_ROWS[0], GOOD_ROWS[1][:-1] + "5"],
            "mixed_what": [HEADER, GOOD_ROWS[0], GOOD_ROWS[1].replace(",plan,", ",rollout,")],
            "short_row": [HEADER, GOOD_ROWS[0], "0.007,512,10"],
            "no_rows": [HEADER],
            "comment": ["# device: orin", HEADER, *GOOD_ROWS],
        }
        for name, lines in bad.items():
            with self.subTest(name):
                errs = vtc.validate_file(self._write(f"{name}.csv", lines), self.schema)
                self.assertTrue(errs, f"{name} should be rejected")
        p = self._write("timing_plan_tensorrt_fp16_S256_U10_20261114-144409.csv", [HEADER, *GOOD_ROWS])
        self.assertTrue(any("file name" in e for e in vtc.validate_file(p, self.schema)))
        self.assertEqual(vtc.main([str(Path(self.tmp.name) / "negative_latency.csv"), "--quiet"]), 1)

    def test_orin_card_validates(self):
        d = orin_card_dir()
        if d is None:
            self.skipTest("Orin MAXN_SUPER timing card not found (set TIMING_CARD_DIR)")
        files = vtc.collect([d])
        self.assertGreater(len(files), 0, f"no CSV under {d}")
        bad = {str(f): e for f in files if (e := vtc.validate_file(f, self.schema))}
        self.assertEqual(bad, {})


if __name__ == "__main__":
    unittest.main()
