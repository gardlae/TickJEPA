"""tools/night.sh (final week, 2026-11-23): the shared evening runner of the night plans in nights/.

Off the devices only: `bash -n`, the dry run's plan (every job printed, nothing written, no sudo), the decision
gate, and the refusal of a plan with no jobs. A fake `sudo` and a fake `ssh` first on PATH record any call: the
fake ssh fails at once, so the Pi checks fail fast instead of waiting on a network timeout.
"""

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from tests._release import needs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "night.sh"
NIGHTS = ROOT / "nights"


@needs("tools/night.sh", "nights/2026-11-23-pi5.yaml", "configs/PREREG.md")
@unittest.skipUnless(shutil.which("bash"), "needs bash")
class TestNightSh(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.calls = self.tmp / "calls"
        for name, rc in (("sudo", 1), ("ssh", 255)):
            fake = self.bin / name
            fake.write_text(f"#!/bin/sh\necho \"{name} $*\" >> '{self.calls}'\nexit {rc}\n")
            fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.logs = self.tmp / "runs-nights"

    def _run(self, *args, decisions=None, timeout=300):
        env = dict(os.environ, PY=sys.executable)
        env["PATH"] = os.pathsep.join([str(self.bin), env.get("PATH", "")])
        if decisions is not None:
            env["NIGHT_DECISIONS"] = str(decisions)
        return subprocess.run(["bash", str(SCRIPT), *args, "--log-root", str(self.logs)], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=timeout)

    def _decisions(self, status, answer):
        p = self.tmp / "DECISIONS.md"
        p.write_text("| ID | Opened | Question | Options | Default if unanswered | Default tier | Deadline | Status | Answer |\n"
                     "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
                     f"| D-068 | 2026-11-23 | re-fly? | (a) yes / (b) no | (b) | red | 2026-11-24 | {status} | {answer} |\n")
        return p

    def test_syntax(self):
        p = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_dry_run_pi5_prints_the_plan_and_runs_nothing(self):
        p = self._run(str(NIGHTS / "2026-11-23-pi5.yaml"), "--dry-run")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = p.stdout
        self.assertIn("night 2026-11-23, device pi5, runs on laptop", out)
        self.assertIn("esc2_pilot_pi5 (hash a9e21d5e6d3a)", out)
        self.assertIn("bash runner/jobs/pi5_episodes.sh --grid configs/sweep/esc2_pilot_pi5.yaml --threads 3", out)
        self.assertIn("the Pi is not reachable", out)          # the fake ssh fails: a FAIL, listed, dry run still exits 0
        self.assertIn("== dry run:", out)
        self.assertFalse(self.logs.exists(), "a dry run writes nothing")
        calls = self.calls.read_text() if self.calls.exists() else ""
        self.assertNotIn("sudo", calls)

    def test_decision_gate(self):
        plan = NIGHTS / "2026-11-27-orin-maxn.yaml"          # the D-068 night 3 (was 2026-11-25-orin.yaml, then -26; flown Fri Nov 27)
        p = self._run(str(plan), "--dry-run", decisions=self._decisions("open", ""), timeout=1200)   # 7 sweep dry-runs
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("decision D-068 is 'open'", p.stdout)
        self.assertIn("would refuse", p.stdout)
        p = self._run(str(plan), "--dry-run", decisions=self._decisions("answered", "(a) yes, as a sensitivity"), timeout=1200)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("decision D-068 answered: (a)", p.stdout)
        self.assertIn("--plant-rt-min 0.95", p.stdout)
        self.assertIn("cap 240 min over 2 h, covered by decision D-068", p.stdout)

    def test_plan_without_jobs_is_refused(self):
        plan = NIGHTS / "2026-11-25-5080.yaml"
        p = self._run(str(plan), "--dry-run")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("the plan has no jobs", p.stdout)
        p = self._run(str(plan))                                   # a real run of a refused plan runs nothing
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("== refused:", p.stdout)
        self.assertFalse(self.logs.exists())

    def test_laptop_plan_needs_its_grids_and_seals(self):
        p = self._run(str(NIGHTS / "2026-11-24-laptop.yaml"), "--dry-run")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("bash tools/laptop_pilot.sh --track esc2", p.stdout)
        self.assertIn("report-only", p.stdout)
        if not (ROOT / "configs/sweep/esc2_pilot_laptop_gpu.yaml").exists():
            self.assertIn("configs/sweep/esc2_pilot_laptop_gpu.yaml missing", p.stdout)
        if not (ROOT / "results/prereg/a6_esc2_rtx5070_hurdle_sealed.json").exists():
            self.assertIn("seal results/prereg/a6_esc2_rtx5070_hurdle_sealed.json is not committed", p.stdout)

    def test_every_plan_file_is_readable(self):
        for plan in sorted(NIGHTS.glob("*.yaml")):
            # a sweep job's preflight runs `latmpc.sweep --dry-run` (about a minute per grid on this laptop under load):
            # the 7-job re-fly plan needs more than the default 300 s
            p = self._run(str(plan), "--dry-run", timeout=1200)
            self.assertEqual(p.returncode, 0, f"{plan.name}: {p.stdout}\n{p.stderr}")
            self.assertIn("== dry run:", p.stdout, plan.name)


if __name__ == "__main__":
    unittest.main()
