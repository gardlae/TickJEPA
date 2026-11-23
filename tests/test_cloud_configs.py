"""L-41: the cloud x86 configs reproduce the --set chains of Q-017..Q-019, and the x86 traces they use.

Run: cd experiments/latent-mpc && python3 -m unittest tests.test_cloud_configs -v

The chains are copied verbatim from collaboration/QUEUE.md (Q-018, Q-019; done 2026-11-10) so the test
does not depend on where the build moves those rows. Configs load the way the episode CLI loads them
(``yaml.safe_load`` + :func:`latmpc.runtime.loop.apply_overrides`, as in ``run_from_config``).
"""

from __future__ import annotations

import copy
import csv
import shlex
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latmpc.runtime.loop import apply_overrides  # noqa: E402
from tests._release import needs, needs_run_log  # noqa: E402

CLOUD = ROOT / "configs" / "cloud"
MAX_TRACE_BYTES = 5_000_000

# Q-018 (QUEUE.md, verbatim chain shared by its 8 commands; the per-cell keys are mppi.S, policy.S, seed)
Q018_BASE = "configs/orin/live_exact.yaml"
Q018_SETS = ["device=cpu", "device_name=cloud-x86", "device_mode=omp1", "sim_cpus=null", "ctrl_cpus=null",
             "model_dt_sim=0.025", "T_s=5.0", "mppi.chunk=64"]
Q018_CELLS = [(S, s) for S in (16, 32, 64, 128) for s in (0, 1)]

# Q-019 (QUEUE.md): 4 (Lambda, m) points x 3 clocks; shared sets, then per-command sets
Q019_BASE = "configs/episode_smoke.yaml"
Q019_SETS = ["device_name=synthetic-injector", "T_s=5.0"]
Q019_POINTS = [(1, 0.5, 0.0), (2, 1.0, 0.05), (3, 2.0, 0.2), (4, 3.0, 0.4)]
MODES = ("REPLAY", "CONSTANT", "QUANTILE")

# Q-017 (QUEUE.md): latmpc.timing.cli, no config input; its traces and the devpoint-v0 traces (Q-027)
Q017_DIR = ROOT / "results" / "timing" / "cloud-x86"
DEVPOINT_EXACT = ROOT / "results" / "devpoint" / "cloud-x86" / "omp1" / "timing" / "exact"


def load(path, sets=()):
    return apply_overrides(yaml.safe_load(Path(path).read_text()), list(sets))


def without_name(d):
    d = copy.deepcopy(d)
    d.pop("name", None)
    return d


def manifest_rows_for(prefix: str):
    with open(ROOT / "manifest.csv", newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["trace_path"].startswith(prefix)]


class TestLiveExact(unittest.TestCase):
    def test_equals_q018_chain(self):
        for S, seed in Q018_CELLS:
            cell = [f"mppi.S={S}", f"policy.S={S}", f"seed={seed}"]
            want = load(ROOT / Q018_BASE, Q018_SETS + cell)
            got = load(CLOUD / "live_exact.yaml", cell)
            self.assertEqual(without_name(got), without_name(want), (S, seed))

    def test_labels(self):
        c = load(CLOUD / "live_exact.yaml")
        self.assertEqual((c["device_name"], c["device_mode"], c["device"]), ("cloud-x86", "omp1", "cpu"))
        self.assertEqual(c["clock"], {"mode": "LIVE"})
        self.assertIsNone(c["sim_cpus"])
        self.assertIsNone(c["ctrl_cpus"])
        self.assertNotIn("kernels", c)        # L-47: calibrated references unless a row says otherwise
        self.assertNotEqual(c["name"], "orin_live_exact")


class TestSynthClocks(unittest.TestCase):
    def test_equals_q019_chain(self):
        for k, lam, m in Q019_POINTS:
            for mode in MODES:
                cmd = [f"seed={k}", f"clock.mode={mode}", f"clock.synth.lam={lam}", f"clock.synth.m={m}",
                       f"clock.synth.seed={k}"]
                want = load(ROOT / Q019_BASE, Q019_SETS + cmd)
                got = load(CLOUD / "synth_clocks.yaml", cmd)
                self.assertEqual(without_name(got), without_name(want), (k, mode))

    def test_labels_and_synth(self):
        c = load(CLOUD / "synth_clocks.yaml")
        self.assertEqual(c["device_name"], "synthetic-injector")
        self.assertEqual(c["T_s"], 5.0)
        self.assertEqual(c["clock"]["synth"], {"n": 200, "lam": 2.0, "m": 0.2, "mean_run": 4.0, "seed": 1})

    def test_q019_quantile_charges_recorded_values(self):
        """The QUANTILE rows charged the p95 of the 200-call synthetic trace (manifest p50 = p95 = p99)."""
        import numpy as np
        from latmpc.runtime import inject
        recorded = {1: 0.004662319572549456, 2: 0.019578582848633775, 3: 0.01988266115740317,
                    4: 0.030091133807699413}   # runs 20261110-173900-3529fd80, -173859-349eabe4, -173900-58778a66, -173900-34e5bdf6
        for k, lam, m in Q019_POINTS:
            c = load(CLOUD / "synth_clocks.yaml", [f"clock.synth.lam={lam}", f"clock.synth.m={m}",
                                                   f"clock.synth.seed={k}"])
            tr = inject.from_envelope(**c["clock"]["synth"])
            self.assertEqual(float(np.quantile(tr.latency_s, 0.95)), recorded[k], k)


@needs("results/devpoint")
class TestReplayX86(unittest.TestCase):
    def test_same_controller_as_live(self):
        live, rep = load(CLOUD / "live_exact.yaml"), load(CLOUD / "replay_x86.yaml")
        for key in ("T_s", "ref_seed", "miss_policy", "replan_ticks", "deadline_s", "H", "dt_sim",
                    "model_dt_sim", "device", "model", "device_mode"):
            self.assertEqual(rep[key], live[key], key)
        for key in ("U", "lam", "sigma", "Q", "R", "chunk", "use_cuda_graphs", "cost_norm"):
            self.assertEqual(rep["mppi"][key], live["mppi"][key], key)
        self.assertEqual(rep["device_name"], "replay-of-cloud-x86")
        self.assertEqual(rep["clock"]["mode"], "REPLAY")
        self.assertEqual(rep["mppi"]["S"], rep["policy"]["S"])

    def test_default_trace_is_a_matching_plan_trace(self):
        from latmpc.runtime.clock import make_clock, read_trace
        rep = load(CLOUD / "replay_x86.yaml")
        path = ROOT / rep["clock"]["trace"]
        self.assertTrue(path.is_file(), path)
        tr = read_trace(path)
        self.assertEqual(set(tr.S.tolist()), {rep["mppi"]["S"]})
        self.assertEqual(set(tr.U.tolist()), {rep["mppi"]["U"]})
        self.assertEqual(tr.meta["device"], "cloud-x86")
        with open(path, newline="") as fh:
            self.assertEqual({r["what"] for r in csv.DictReader(fh)}, {"plan"})
        row = [r for r in manifest_rows_for(rep["clock"]["trace"])]
        self.assertEqual(len(row), 1)
        self.assertIn(f"exact_dt_sim={rep['model_dt_sim']:g}", row[0]["notes"])   # same substep as the cells
        for mode in MODES:
            self.assertEqual(make_clock(mode, tr).mode, mode)


@needs("results/devpoint")
class TestX86Traces(unittest.TestCase):
    def test_plan_traces_small_and_in_manifest(self):
        files = sorted(Q017_DIR.glob("timing_plan_*.csv")) + sorted(DEVPOINT_EXACT.glob("timing_plan_*.csv"))
        self.assertGreaterEqual(len(files), 18 + 12)
        listed = {r["trace_path"] for r in manifest_rows_for("results/")}
        for f in files:
            self.assertLessEqual(f.stat().st_size, MAX_TRACE_BYTES, f)
            self.assertIn(f.relative_to(ROOT).as_posix(), listed, f)

    def test_q017_exact_traces_are_not_at_the_live_substep(self):
        """Why replay_x86 does not use Q-017's exact traces: no exact_dt_sim, i.e. the 0.005 s default."""
        rows = [r for r in manifest_rows_for("results/timing/cloud-x86/timing_plan_") if r["model"] == "exact"]
        self.assertGreaterEqual(len(rows), 9)
        for r in rows:
            self.assertNotIn("exact_dt_sim", r["notes"])


@needs("runner")
class TestRunnerCommitsResults(unittest.TestCase):
    def test_timing_and_episode_files_are_listed_for_commit(self):
        from runner.cloud import DataExtensions
        with tempfile.TemporaryDirectory() as td:
            wd = Path(td)
            for rel in ("results/timing/cloud-x86/timing_plan_x.csv", "results/episodes/cloud-x86/S16/seed0/e_0.csv",
                        "results/replay/q018/REPLAY/S16/seed0/r_0.csv"):
                (wd / rel).parent.mkdir(parents=True, exist_ok=True)
                (wd / rel).write_text("latency_s\n0.01\n")
            ext = DataExtensions(repo=wd, sdir=wd, manifest=wd / "manifest.csv")
            ext.t_start = time.time() - 5
            st: dict = {}
            ext.persist_outputs(types.SimpleNamespace(id="Q-TEST"), wd, st)
            self.assertEqual(sorted(st["outputs"]["commit"]),
                             ["results/episodes/cloud-x86/S16/seed0/e_0.csv",
                              "results/replay/q018/REPLAY/S16/seed0/r_0.csv",
                              "results/timing/cloud-x86/timing_plan_x.csv"])


@needs("runner", "results/devpoint")
class TestProposedRow(unittest.TestCase):
    """The REPLAY/CONSTANT/QUANTILE row for Q-018's cells parses as a runner row and names real traces."""

    @staticmethod
    def worker(S):
        trace_S = max(S, 64)
        trace = (f"results/devpoint/cloud-x86/omp1/timing/exact/"
                 f"timing_plan_torch-cpu_fp32_S{trace_S}_U10_20261114-091805.csv")
        steps = []
        for mode in MODES:
            for seed in (0, 1):
                steps.append(f"python3 -m latmpc.runtime.loop --config configs/cloud/replay_x86.yaml "
                             f"--manifest manifest.csv --log-dir results/replay/q018/{mode}/S{S}/seed{seed} "
                             f"--set clock.mode={mode} --set clock.trace={trace} --set mppi.S={S} "
                             f"--set policy.S={S} --set seed={seed} --set kernels=default "
                             f"--set notes=trace_S={trace_S}")
        return " && ".join(steps)

    def test_row_shape(self):
        workers = [self.worker(S) for S in (16, 32, 64, 128)]
        self.assertEqual(len(workers), 4)
        for w in workers:
            steps = w.split(" && ")
            self.assertEqual(len(steps), 6)
            for st in steps:
                argv = shlex.split(st)
                sets = [argv[i + 1] for i, a in enumerate(argv) if a == "--set"]
                c = load(CLOUD / "replay_x86.yaml", sets)
                self.assertTrue((ROOT / c["clock"]["trace"]).is_file())
                self.assertEqual(c["kernels"], "default")
                self.assertEqual(c["notes"], f"trace_S={max(c['mppi']['S'], 64)}")

    def test_row_passes_the_runner_checks(self):
        from runner import queue as q
        cmd = " ;; ".join(self.worker(S) for S in (16, 32, 64, 128))
        table = ("| ID | Added | Host | Working dir | Command | Cap | Approved by | Status |\n"
                 "| --- | --- | --- | --- | --- | --- | --- | --- |\n"
                 f"| Q-999 | 2026-11-17 | cloud | `experiments/latent-mpc` | `{cmd}` | 15 min | L-41 | queued |\n")
        row = q.parse_queue(table)[0]
        self.assertEqual([len(w) for w in q._split_command(row.command)], [6, 6, 6, 6])
        self.assertIsNone(q.validate(row, ROOT.parents[1]))


if __name__ == "__main__":
    unittest.main()
