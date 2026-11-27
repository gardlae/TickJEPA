"""run_device_point.sh: OMP_NUM_THREADS defaults to the controller CPU count (the Pi 5's omp3 re-run, 2026-11-14);
the clock state is recorded and checked (D-053, 2026-11-15)."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_device_point.sh"


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class TestDevicePointThreads(unittest.TestCase):
    def _run(self, *extra, omp=None):
        """Run the script with every step skipped, so it only resolves its settings and writes run_info.txt."""
        env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
        if omp is not None:
            env["OMP_NUM_THREADS"] = omp
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(
                ["bash", str(SCRIPT), "--device-label", "unit-test", "--torch-device", "cpu", "--mode-label", "m",
                 "--skip-tests", "--skip-timing", "--skip-live", "--traces-dir", d,
                 "--manifest", str(Path(d) / "manifest.csv"), *extra],
                env=env, capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr)
            info = (Path(d) / "unit-test" / "m" / "run_info.txt").read_text()
        return p.stdout, dict(line.split("=", 1) for line in info.splitlines() if "=" in line)

    def test_default_is_one_thread_per_controller_cpu(self):
        out, info = self._run("--sim-cpus", "3", "--ctrl-cpus", "0,1,2")
        self.assertIn("threads: 3 (controller CPUs)", out)
        self.assertEqual(info["omp_num_threads"], "3")
        self.assertEqual(info["omp_num_threads_source"], "controller CPUs")

    def test_the_environment_wins(self):
        out, info = self._run("--sim-cpus", "3", "--ctrl-cpus", "0,1,2", omp="2")
        self.assertIn("threads: 2 (environment)", out)
        self.assertEqual(info["omp_num_threads"], "2")
        self.assertEqual(info["omp_num_threads_source"], "environment")

    def test_no_pinning_leaves_it_unset(self):
        out, info = self._run("--sim-cpus", "null", "--ctrl-cpus", "null")
        self.assertIn("threads: library default (unset, no controller pinning)", out)
        self.assertEqual(info["omp_num_threads"], "")


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class TestDevicePointClocks(unittest.TestCase):
    """A fake sysfs (LATMPC_SYSFS_ROOT) stands in for the board; every step is skipped."""

    def _run(self, *extra, fixed: bool, mode=None):
        from tests.test_clocks import GPU_DEFAULT, GPU_JC, ORIN_CPU_DEFAULT, ORIN_CPU_JC, _fake
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as sysfs:
            _fake(Path(sysfs), ORIN_CPU_JC if fixed else ORIN_CPU_DEFAULT, GPU_JC if fixed else GPU_DEFAULT)
            env = dict(os.environ, LATMPC_SYSFS_ROOT=sysfs, PY=sys.executable)
            env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep)
                                          if not (Path(p) / "nvpmodel").exists())   # mode label "default"
            args = ["bash", str(SCRIPT), "--device-label", "unit-test", "--torch-device", "cpu",
                    "--skip-tests", "--skip-timing", "--skip-live", "--traces-dir", d,
                    "--manifest", str(Path(d) / "manifest.csv"), *extra]
            if mode:
                args += ["--mode-label", mode]
            p = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120)
            infos = list(Path(d).glob("unit-test/*/run_info.txt"))
            info = {}
            if infos:
                info = dict(line.split("=", 1) for line in infos[0].read_text().splitlines() if "=" in line)
                info["_dir"] = infos[0].parent.name
        return p, info

    def test_fixed_jetson_clocks_suffix_the_default_mode(self):
        p, info = self._run(fixed=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(info["_dir"], "default-jc")
        self.assertEqual(info["clocks"], "fixed")
        self.assertIn("clocks: fixed", p.stdout)
        self.assertNotIn("WARNING: clocks", p.stderr)

    def test_scaling_clocks_warn_and_are_recorded(self):
        p, info = self._run(fixed=False)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("WARNING: clocks=scaling", p.stderr)
        self.assertEqual((info["_dir"], info["clocks"], info["cpu_governors"]), ("default", "scaling", "schedutil"))

    def test_require_fixed_clocks_stops_before_any_step(self):
        p, info = self._run("--require-fixed-clocks", fixed=False)
        self.assertEqual(p.returncode, 2)
        self.assertIn("--require-fixed-clocks: stopping", p.stderr)
        self.assertEqual(info, {})

    def test_a_given_mode_label_is_kept(self):
        p, info = self._run(fixed=True, mode="MAXN_SUPER-jc")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(info["_dir"], "MAXN_SUPER-jc")


if __name__ == "__main__":
    unittest.main()
