"""tools/orin_esc_session.sh (L-27, PREREG A4 draft): the Orin's by-hand escalation session.

Off the Orin only: `bash -n`, the dry run's plan (every command printed, no sudo, nothing written) and the refusals.
A fake `sudo` first on PATH records any call, so a test fails if the script ever reaches sudo here.
"""

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from tests._release import needs, needs_run_log  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "orin_esc_session.sh"


@needs("tools/orin_esc_session.sh")
@unittest.skipUnless(shutil.which("bash"), "needs bash")
class TestOrinEscSession(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.calls = self.tmp / "sudo_calls"
        fake = self.bin / "sudo"
        fake.write_text(f"#!/bin/sh\necho \"$*\" >> '{self.calls}'\nexit 1\n")   # records, never escalates
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        self.logs = self.tmp / "esc-logs"

    def _run(self, *args):
        env = dict(os.environ, PY=sys.executable, HOME=str(self.tmp))
        env["PATH"] = os.pathsep.join([str(self.bin), env.get("PATH", "")])
        return subprocess.run(["bash", str(SCRIPT), *args, "--log-root", str(self.logs)], cwd=ROOT, env=env,
                              capture_output=True, text=True, timeout=180)

    def assertNoSudo(self):
        self.assertFalse(self.calls.exists(), self.calls.read_text() if self.calls.exists() else "")

    def test_syntax(self):
        p = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_dry_run_part1_prints_the_plan_and_runs_no_sudo(self):
        p = self._run("--dry-run", "--part", "1", "--fast")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = p.stdout
        self.assertNoSudo()
        self.assertFalse(self.logs.exists(), "a dry run writes nothing")
        for s in ("== step 1: preflight", "== estimate", "+ sudo -v (dry run: not run)",
                  "+ sudo -n nvpmodel -m 0 (dry run: not run)", "== step 5: restore the board", "== step 6",
                  "git fetch", "orin/esc-a4-pilot"):
            self.assertIn(s, out)
        for g in ("esc_pilot_orin_gpu", "esc_pilot_orin_cpu"):
            self.assertIn(f"bash runner/jobs/episodes.sh --grid configs/sweep/{g}.yaml --threads 4 --mode 0", out)
        self.assertNotIn("--grid configs/sweep/esc_pilot_l3_orin_gpu.yaml", out)
        self.assertNotIn("latmpc.timing.cli", out)          # the traces are part 2's
        self.assertIn("part 1  esc_pilot_orin_gpu (hash bcc5ed7a7f68): 120 jobs", out)
        self.assertIn("part 1  esc_pilot_orin_cpu (hash 94743bd8e34c): 72 jobs", out)
        self.assertIn("part 2  esc_pilot_l3_orin_gpu (hash 2254fd89c1ca): 180 jobs", out)

    def test_dry_run_part2_has_the_timing_traces_and_the_l3_grid(self):
        p = self._run("--dry-run", "--part", "2", "--fast")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = p.stdout
        self.assertNoSudo()
        self.assertIn("+ sudo -n jetson_clocks --store /var/lib/youonai-runner/jc.conf (dry run: not run)", out)
        self.assertIn("+ sudo -n jetson_clocks --restore /var/lib/youonai-runner/jc.conf (dry run: not run)", out)
        timing = [line for line in out.splitlines() if "latmpc.timing.cli" in line]
        missing = [line for line in timing if "--S 64 128 256 512" in line]
        if missing:   # traces not yet on this tree: all four groups are planned, with these folders and labels
            want = {("jepa_p2", "15W-jc+cudagraphs", False), ("jepa_p2", "15W-jc+cudagraphs+vit30", True),
                    ("exact", "15W-jc", False), ("exact", "15W-jc+vit30", True)}
            got = set()
            for line in timing:
                model = "jepa_p2" if "--model jepa_p2" in line else "exact"
                label = line.split("--device-mode ")[1].split()[0]
                self.assertIn(f"--out-dir traces/orin-nano/{label}/timing/{model}", line)
                self.assertIn("taskset -c 0-3", line)
                self.assertIn("--backend torch-cuda --precision fp32 --what plan", line)
                self.assertIn("--cuda-graphs" if model == "jepa_p2" else "--exact-dt-sim 0.025", line)
                nb = "--neighbour vit30 --neighbour-cpus 0,1,2,3" in line
                got.add((model, label, nb))
            self.assertEqual(got, want)
        self.assertIn("--grid configs/sweep/esc_pilot_l3_orin_gpu.yaml --threads 4 --mode 0", out)
        self.assertNotIn("--grid configs/sweep/esc_pilot_orin_gpu.yaml", out)

    def test_bad_arguments_are_refused(self):
        for args in ((), ("--part", "3"), ("--part", "1", "--cap-min", "180"), ("--part", "1", "--bogus")):
            p = self._run("--dry-run", *args)
            self.assertEqual(p.returncode, 2, (args, p.stdout, p.stderr))
        self.assertNoSudo()

    @unittest.skipIf(shutil.which("nvpmodel"), "a Jetson: a real run here would start the session")
    def test_a_real_run_off_the_orin_stops_at_preflight_before_sudo(self):
        p = self._run("--part", "1")
        self.assertEqual(p.returncode, 2, p.stdout + p.stderr)
        self.assertIn("preflight", p.stderr)
        self.assertIn("nothing changed on the board", p.stderr)
        self.assertNoSudo()
        self.assertFalse(self.logs.exists())


if __name__ == "__main__":
    unittest.main()
