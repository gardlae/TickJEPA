"""V2 device point (devpoint-v0): the fixes its first review asked for.

* a torch-cuda timing cell must run the model on the GPU (the model used to stay on the CPU);
* a CUDA planner's plan must reach the CPU plant (``plan.numpy()`` on a CUDA tensor raises);
* the exact model's timing substep is an option, so a plan trace can match the closed loop;
* a config's ``notes`` string is copied into the episode row.

The CUDA classes are skipped without a GPU. They run in the unit-test step of
``run_device_point.sh`` on the GPU devices, which is the first place a GPU sees this code.
"""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch

from latmpc.manifest import read_manifest
from latmpc.models import JEPAModel
from latmpc.plan.mppi import ExactQuadModel
from latmpc.sim import load_nominal
from latmpc.timing import cli
from latmpc.timing.recorder import _to_device

ROOT = Path(__file__).resolve().parents[1]
CUDA = torch.cuda.is_available()


class TestToDevice(unittest.TestCase):
    def test_cpu_is_the_same_object(self):
        for m in (JEPAModel(), ExactQuadModel(load_nominal())):
            self.assertIs(_to_device(m, "cpu"), m)

    def test_jepa_parts_move_and_the_original_stays(self):
        m = JEPAModel()
        c = _to_device(m, "meta")           # "meta" holds no data: it tests the move without a GPU
        self.assertIsNot(c, m)
        self.assertEqual(next(c.jepa.parameters()).device.type, "meta")
        self.assertEqual(next(c.prober.buffers()).device.type, "meta")
        self.assertEqual(next(m.jepa.parameters()).device.type, "cpu")
        self.assertEqual(c.name, m.name)

    def test_exact_is_rebuilt_with_its_substep(self):
        m = ExactQuadModel(load_nominal(), dt_sim=0.025)
        c = _to_device(m, "meta")
        self.assertEqual(c.sim.device.type, "meta")
        self.assertEqual(c.sim.dt_sim, 0.025)
        self.assertEqual(c.dt, m.dt)
        self.assertEqual(m.sim.device.type, "cpu")


class TestExactSubstepOption(unittest.TestCase):
    def _run(self, d, *extra):
        with redirect_stdout(io.StringIO()):
            cli.main(["--backend", "torch-cpu", "--model", "exact", "--what", "plan", "--S", "8", "--U", "10",
                      "--n-warmup", "1", "--n-reps", "3", "--device", "t", "--device-mode", "m",
                      "--out-dir", str(Path(d) / "tr"), "--manifest", str(Path(d) / "m.csv"), *extra])
        return read_manifest(Path(d) / "m.csv")

    def test_substep_is_recorded_and_changes_the_cell(self):
        with tempfile.TemporaryDirectory() as d:
            self._run(d)
            rows = self._run(d, "--exact-dt-sim", "0.025")
            self.assertEqual(len(rows), 2)
            self.assertNotIn("exact_dt_sim", rows[0]["notes"])
            self.assertIn("exact_dt_sim=0.025", rows[1]["notes"])
            self.assertNotEqual(rows[0]["config_hash"], rows[1]["config_hash"])
            self.assertEqual(rows[1]["model"], "exact")

    def test_refused_for_another_model(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            cli.main(["--backend", "torch-cpu", "--model", "jepa", "--exact-dt-sim", "0.025",
                      "--out-dir", str(Path(d) / "tr"), "--manifest", str(Path(d) / "m.csv")])


class TestConfigNotes(unittest.TestCase):
    def test_notes_reach_the_row(self):
        from latmpc.runtime.loop import run_from_config
        with tempfile.TemporaryDirectory() as d:
            run_from_config(ROOT / "configs" / "episode_smoke.yaml", Path(d) / "m.csv", None,
                            overrides=["T_s=0.5", 'notes="protocol=devpoint-v0; torch_device=cpu"'])
            run_from_config(ROOT / "configs" / "episode_smoke.yaml", Path(d) / "m.csv", None,
                            overrides=["T_s=0.5"])
            rows = read_manifest(Path(d) / "m.csv")
        self.assertIn("config=episode_smoke.yaml; protocol=devpoint-v0; torch_device=cpu", rows[0]["notes"])
        self.assertNotIn("protocol=", rows[1]["notes"])
        self.assertEqual(rows[0]["config_hash"], rows[1]["config_hash"])   # a label, not a new cell

    def test_the_loop_notes_follow_a_separator(self):
        """The REPLAY queue's notes (no trailing ';') and run_device_point.sh's (a trailing ';') both parse
        cleanly: the loop's own notes start after '; ', never glued to the caller's last value."""
        from latmpc.analysis.timing_card import parse_notes
        from latmpc.runtime.loop import run_from_config
        with tempfile.TemporaryDirectory() as d:
            for extra in ('notes="protocol_replayed=devpoint-v0"', 'notes="protocol=devpoint-v0; ckpt=none;"'):
                run_from_config(ROOT / "configs" / "episode_smoke.yaml", Path(d) / "m.csv", None,
                                overrides=["T_s=0.5", extra])
            rows = read_manifest(Path(d) / "m.csv")
        for r in rows:
            self.assertNotIn(";;", r["notes"].replace(" ", ""))
            self.assertIn("; rmse_att in deg; ", r["notes"])
            self.assertTrue(all("rmse_att" not in v for v in parse_notes(r["notes"]).values()), r["notes"])
        self.assertEqual(parse_notes(rows[0]["notes"])["protocol_replayed"], "devpoint-v0")
        self.assertEqual(parse_notes(rows[1]["notes"])["protocol"], "devpoint-v0")


@unittest.skipUnless(CUDA, "needs a CUDA device")
class TestCudaTiming(unittest.TestCase):
    def test_cells_run_on_the_gpu(self):
        for model, what, prec in (("jepa_p2", "rollout", "fp32"), ("jepa_p2", "plan", "fp16"),
                                  ("exact", "plan", "fp32")):
            with self.subTest(model=model, what=what, prec=prec), tempfile.TemporaryDirectory() as d:
                extra = ["--exact-dt-sim", "0.025"] if model == "exact" else []
                with redirect_stdout(io.StringIO()):
                    cli.main(["--backend", "torch-cuda", "--precision", prec, "--model", model, "--what", what,
                              "--S", "64", "--U", "10", "--n-warmup", "2", "--n-reps", "5", "--device", "t",
                              "--device-mode", "m", "--out-dir", str(Path(d) / "tr"),
                              "--manifest", str(Path(d) / "m.csv"), *extra])
                rows = read_manifest(Path(d) / "m.csv")
                self.assertEqual(len(rows), 1)
                self.assertGreater(float(rows[0]["p50"]), 0.0)


@unittest.skipUnless(CUDA, "needs a CUDA device")
class TestCudaLoop(unittest.TestCase):
    def _episode(self, d, *sets):
        from latmpc.runtime.loop import run_from_config
        return run_from_config(ROOT / "configs" / "episode_smoke.yaml", Path(d) / "m.csv", d,
                               overrides=["device=cuda", "T_s=0.5", *sets])

    def test_simulated_clock_with_a_cuda_planner(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._episode(d)
            self.assertTrue(r.metrics["finite"])

    def test_live_clock_with_a_cuda_planner(self):
        with tempfile.TemporaryDirectory() as d:
            r = self._episode(d, "clock.mode=LIVE", "sim_cpus=null", "ctrl_cpus=null")
            self.assertTrue(r.metrics["finite"])
            log = next(p for p in Path(d).glob("*.csv") if p.name != "m.csv")   # the manifest m.csv is in d too
            with open(log) as f:
                self.assertGreater(len(list(csv.reader(f))), 10)

    def test_trained_jepa_on_cuda(self):
        ckpt = ROOT / "weights" / "ckpt" / "g1long-jepa_p2-s0.pt"
        if not ckpt.exists():
            self.skipTest("no checkpoint")
        with tempfile.TemporaryDirectory() as d:
            r = self._episode(d, "model.kind=jepa", f"model.ckpt={ckpt}")
            self.assertTrue(r.metrics["finite"])


if __name__ == "__main__":
    unittest.main()
