"""L-21a sweep runner: run keys, skipping, cost-model chunks, worker split, REPLAY bit-identity, smoke grid.

Every manifest and log here is a temp file; the tracked manifest.csv is never written.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from latmpc import manifest as M
from latmpc import sweep

LM = Path(__file__).resolve().parents[1]
SMOKE = LM / "configs" / "sweep" / "smoke.yaml"
METRIC_COLS = ("kind", "config_hash", "seed", "device", "device_mode", "model", "policy", "clock",
               "contention", "ref_id", "S", "U", "B", "lambda", "miss_rate", "rmse_pos", "rmse_att",
               "j_per_s", "p50", "p95", "p99")


def _smoke_dict():
    return yaml.safe_load(SMOKE.read_text())


def _job(key="k", model="exact", S=512, U=15, T_s=5.0, device="cpu", live=False):
    return sweep.Job(key=key, ids=(), overrides=(), T_s=T_s, S=S, U=U, seed=0, device=device,
                     model=model, live=live)


class TestKeys(unittest.TestCase):
    def test_smoke_grid_expands_to_8_distinct_keys(self):
        g = sweep.load_grid(SMOKE)
        self.assertEqual(len(g.jobs), 8)
        self.assertEqual(len({j.key for j in g.jobs}), 8)
        self.assertEqual([j.key for j in g.jobs], sorted(j.key for j in g.jobs))
        self.assertTrue(all(len(j.key) == sweep.KEY_LEN for j in g.jobs))

    def test_keys_independent_of_order_and_grid_growth(self):
        base = {j.ids: j.key for j in sweep.load_grid(SMOKE).jobs}
        d = _smoke_dict()
        for a in d["axes"]:
            d["axes"][a] = list(reversed(d["axes"][a]))
        d["axes"] = dict(reversed(list(d["axes"].items())))
        rev = sweep.load_grid(d)
        self.assertEqual({j.ids: j.key for j in rev.jobs}, base)
        d2 = _smoke_dict()
        d2["axes"]["seed"] = [0, 1, 2]
        grown = {j.ids: j.key for j in sweep.load_grid(d2).jobs}
        self.assertEqual(len(grown), 12)
        for ids, k in base.items():
            self.assertEqual(grown[ids], k)
        self.assertNotEqual(sweep.load_grid(d2).hash, sweep.load_grid(SMOKE).hash)

    def test_keys_stable_across_processes(self):
        code = "import json; from latmpc import sweep; print(json.dumps([j.key for j in sweep.load_grid(%r).jobs]))" % str(SMOKE)
        out = subprocess.run([sys.executable, "-c", code], cwd=LM, capture_output=True, text=True, check=True,
                             env={**os.environ, "PYTHONHASHSEED": "123"})
        self.assertEqual(json.loads(out.stdout), [j.key for j in sweep.load_grid(SMOKE).jobs])

    def test_key_changes_with_the_episode_not_labels(self):
        d = _smoke_dict()
        k0 = {j.key for j in sweep.load_grid(d).jobs}
        d["axes"]["model"][0]["id"] = "renamed"      # a label only
        self.assertEqual({j.key for j in sweep.load_grid(d).jobs}, k0)
        d["set"]["T_s"] = 0.3                         # the episode itself
        self.assertFalse({j.key for j in sweep.load_grid(d).jobs} & k0)

    def test_duplicate_points_and_bad_axes_rejected(self):
        d = _smoke_dict()
        d["axes"]["policy"] = [{"id": "a", "set": {}}, {"id": "b", "set": {}}]
        with self.assertRaises(ValueError):
            sweep.load_grid(d)
        d = _smoke_dict()
        d["axes"]["speed"] = [{"id": "x", "set": {}}]
        with self.assertRaises(ValueError):
            sweep.load_grid(d)


class TestCostAndChunks(unittest.TestCase):
    def test_planning_numbers(self):
        c = sweep.CostModel([])
        self.assertAlmostEqual(c.predict(_job(model="jepa_p2")), 6.0)
        self.assertAlmostEqual(c.predict(_job(model="exact")), 10.0)
        # linear in S*U and in episode length
        self.assertAlmostEqual(c.predict(_job(model="exact", S=1024, T_s=10.0)), 40.0)
        self.assertEqual(c.coeffs("cpu", "exact", False)[2], "planning")

    def test_fit_from_rows(self):
        rows = []
        for S, w in ((256, 2.5), (512, 4.5), (1024, 8.5)):     # wall = T * (0.2 + 1.6 * S*U/7680), T = 2.5
            rows.append({"kind": "episode", "device": "cpu", "model": "jepa_p2", "clock": "REPLAY",
                         "S": str(float(S)), "U": "15.0", "wall_s": str(w),
                         "notes": "config=x.yaml; sweep_T_s=2.5; rmse_att in deg"})
        rows.append({"kind": "episode", "device": "cpu", "model": "jepa_p2", "clock": "REPLAY", "S": "512",
                     "U": "15", "wall_s": "99", "notes": "sweep_grid=abc; sweep_T_s=2.5"})    # own grid: excluded
        rows.append({"kind": "timing", "device": "cpu", "model": "jepa_p2", "S": "512", "U": "15",
                     "wall_s": "99", "notes": "sweep_T_s=2.5"})                                # not an episode
        c = sweep.CostModel(rows, exclude_grid="abc")
        a, b, src = c.coeffs("cpu", "jepa", False)
        self.assertAlmostEqual(a, 0.2)
        self.assertAlmostEqual(b, 1.6)
        self.assertTrue(src.startswith("device+model+clock(n=3)"))
        self.assertAlmostEqual(c.predict(_job(model="jepa", S=512, T_s=5.0)), 9.0)
        # other device, or LIVE on the same device: planning numbers, never these rows
        self.assertEqual(c.coeffs("orin", "jepa", False), (0.0, 1.2, "planning"))
        self.assertEqual(c.coeffs("cpu", "jepa", True), (0.0, 1.2, "planning"))

    def test_live_and_other_devices_never_mixed(self):
        rows = []
        for dev, clock in (("rtx5080", "LIVE"), ("orin-nano", "REPLAY"), ("cpu", "LIVE")):
            for S in (128, 512, 4096):
                rows.append({"kind": "episode", "device": dev, "model": "exact", "clock": clock,
                             "S": str(S), "U": "15", "wall_s": "6.5", "notes": "sweep_T_s=5"})
        c = sweep.CostModel(rows)
        self.assertEqual(c.coeffs("cpu", "exact", False), (0.0, 2.0, "planning"))   # CPU REPLAY job
        self.assertAlmostEqual(c.predict(_job(model="exact", device="cpu")), 10.0)
        a, b, src = c.coeffs("cpu", "exact", True)                                  # its own LIVE rows only
        self.assertEqual(src, "device+model+clock(n=3)")
        self.assertAlmostEqual(a, 1.3)
        self.assertAlmostEqual(b, 0.0)

    def test_contention_empty_equals_missing_and_missing_trace_raises(self):
        d = _smoke_dict()
        k0 = [j.key for j in sweep.load_grid(d).jobs]
        d["axes"]["contention"] = [{"id": "none", "set": {}}]     # base config has no contention key
        self.assertEqual([j.key for j in sweep.load_grid(d).jobs], k0)
        d["axes"]["clock"] = [{"id": "gone", "set": {"clock": {"mode": "REPLAY", "trace": "no/such/trace.csv"}}}]
        with self.assertRaises(FileNotFoundError):
            sweep.load_grid(d)

    def test_t_s_from_per_tick_log(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "ep.csv"
            log.write_text("tick,t\n" + "".join(f"{k},{k / 100}\n" for k in range(300)))
            row = {"kind": "episode", "device": "d", "model": "exact", "clock": "LIVE", "S": "512", "U": "15",
                   "wall_s": "6.0", "trace_path": str(log), "notes": "config=x.yaml"}
            self.assertAlmostEqual(sweep.CostModel([row]).coeffs("d", "exact", True)[1], 2.0)

    def test_chunks_respect_cap_and_cover_all(self):
        jobs = [_job(key=f"{i:02d}", S=512 * (1 + i % 3)) for i in range(20)]   # 10, 20, 30 s each
        c = sweep.CostModel([])
        chunks = sweep.plan_chunks(jobs, c, cap_min=1.0)
        self.assertGreater(len(chunks), 1)
        self.assertEqual([j.key for ch in chunks for j in ch["jobs"]], [j.key for j in jobs])
        for ch in chunks:
            self.assertLessEqual(ch["pred_s"], 60.0 + 1e-9)
            self.assertFalse(ch["over_cap"])
        big = sweep.plan_chunks([_job(key="a", S=4096), _job(key="b")], c, cap_min=1.0)   # 80 s > cap
        self.assertTrue(big[0]["over_cap"])
        self.assertEqual(len(big[0]["jobs"]), 1)
        self.assertEqual(len(sweep.plan_chunks(jobs, c, None)), 1)

    def test_worker_split_disjoint_union(self):
        jobs = [_job(key=f"{i:02d}") for i in range(11)]
        for n in (1, 2, 3, 5, 13):
            shares = [sweep.worker_share(jobs, i, n) for i in range(n)]
            keys = [j.key for s in shares for j in s]
            self.assertEqual(len(keys), len(set(keys)))
            self.assertEqual(sorted(keys), [j.key for j in jobs])
            self.assertEqual(shares, [sweep.worker_share(jobs, i, n) for i in range(n)])
        for bad in ("2/2", "0/0", "x", "1-2"):
            with self.assertRaises(ValueError):
                sweep.parse_worker(bad)
        self.assertEqual(sweep.parse_worker("1/4"), (1, 4))


class TestRun(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)

    def tearDown(self):
        self.td.cleanup()

    def _main(self, *args):
        out = io.StringIO()
        rc = sweep.main(["--grid", str(SMOKE), *args], out=out)
        return rc, [json.loads(l) for l in out.getvalue().splitlines() if l.startswith("{") and l.endswith("}")]

    def test_replay_bit_identical_and_skip(self):
        g = sweep.load_grid(SMOKE)
        job = g.jobs[0]
        rows, logs = [], []
        for r in ("a", "b"):
            man, logd = self.dir / f"{r}.csv", self.dir / f"logs_{r}"
            res = sweep.run_job(g, job, man, logd)
            rows.append(res.manifest_row)
            logs.append(Path(res.manifest_row["trace_path"]).read_bytes())
            self.assertEqual(sweep.done_keys(man), {job.key})
        self.assertEqual(logs[0], logs[1])
        self.assertGreater(len(logs[0]), 100)
        for col in METRIC_COLS:
            self.assertEqual(rows[0][col], rows[1][col], col)
        self.assertEqual(rows[0]["notes"], rows[1]["notes"])      # REPLAY rows carry no wall-clock notes
        self.assertIn(f"sweep_key={job.key}; sweep_grid={g.hash}; sweep_T_s=0.2", rows[0]["notes"])
        self.assertTrue(rows[0]["notes"].startswith("config=episode_smoke.yaml; sweep_key="))
        self.assertEqual(rows[0]["j_per_s"], "")                  # missing, never zero
        # (2) the same key is skipped when it is already in the manifest
        out = io.StringIO()
        counts = sweep.run_share(g, [job], self.dir / "a.csv", self.dir / "logs_a", out=out)
        self.assertEqual(counts, {"ran": 0, "skipped": 1, "failed": 0, "would_run": 0})
        self.assertEqual(len(M.read_manifest(self.dir / "a.csv")), 1)

    def test_smoke_grid_two_workers(self):
        man, logd, planf = self.dir / "m.csv", self.dir / "logs", self.dir / "plan.json"
        rc, _ = self._main("--manifest", str(man), "--plan", "--plan-file", str(planf), "--cap-min", "60")
        self.assertEqual(rc, 0)
        cmd = [sys.executable, "-m", "latmpc.sweep", "--grid", str(SMOKE), "--manifest", str(man),
               "--log-dir", str(logd), "--plan-file", str(planf), "--chunk", "0"]
        procs = [subprocess.Popen(cmd + ["--worker", f"{i}/2"], cwd=LM, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True) for i in range(2)]
        outs = [p.communicate(timeout=120) for p in procs]
        for p, (so, se) in zip(procs, outs):
            self.assertEqual(p.returncode, 0, se[-2000:])
        summaries = [json.loads(so.strip().splitlines()[-1]) for so, _ in outs]
        self.assertEqual([s["ran"] for s in summaries], [4, 4])
        keys = [j.key for j in sweep.load_grid(SMOKE).jobs]
        rows = M.read_manifest(man)
        self.assertEqual(len(rows), 8)
        self.assertEqual(sorted(sweep.done_keys(man)), keys)
        self.assertEqual(len(list(logd.glob("*.csv"))), 8)
        self.assertTrue(all(r["kind"] == "episode" and r["clock"] == "REPLAY" for r in rows))
        # a second pass over the whole grid runs nothing; dry-run and plan agree
        rc, lines = self._main("--manifest", str(man), "--log-dir", str(logd))
        self.assertEqual(rc, 0)
        self.assertEqual(lines[-1]["skipped"], 8)
        self.assertEqual(lines[-1]["ran"], 0)
        self.assertEqual(len(M.read_manifest(man)), 8)
        out = io.StringIO()
        self.assertEqual(sweep.main(["--grid", str(SMOKE), "--manifest", str(man), "--plan", "--cap-min", "60",
                                     "--plan-file", str(self.dir / "plan2.json")], out=out), 0)
        plan = json.loads(out.getvalue())
        self.assertEqual(plan["n_jobs"], 8)
        self.assertEqual(plan["n_done"], 8)
        # the grid's own rows are excluded from the fit, so the plan still uses the planning numbers
        self.assertTrue(all(c["source"] == "planning" for c in plan["cost"]))

    def test_frozen_plan_survives_new_rows(self):
        man, planf = self.dir / "m.csv", self.dir / "plan.json"
        g = sweep.load_grid(SMOKE)
        cap = 0.0001       # 6 ms; planning numbers give 0.2 s * 2.0 * 80/7680 = 4.2 ms per job: one job per chunk
        rc, _ = self._main("--manifest", str(man), "--plan", "--plan-file", str(planf), "--cap-min", str(cap))
        self.assertEqual(rc, 0)
        rec = json.loads(planf.read_text())
        self.assertEqual(rec["grid_hash"], g.hash)
        self.assertEqual(len(rec["chunks"]), 8)
        chunk3 = rec["chunks"][3]["keys"]
        # rows of ANOTHER grid land: very fast cpu/exact REPLAY episodes, so a fresh plan packs exact jobs together
        for S in (16, 64, 256):
            M.append_row({"kind": "episode", "device": "cpu", "model": "exact", "clock": "REPLAY", "S": S,
                          "U": 5, "wall_s": 0.0001, "notes": "sweep_key=0000000000000000; sweep_grid=other; sweep_T_s=0.2"},
                         man)
        out = io.StringIO()
        sweep.main(["--grid", str(SMOKE), "--manifest", str(man), "--plan", "--cap-min", str(cap),
                    "--plan-file", str(self.dir / "fresh.json")], out=out)
        self.assertNotEqual(json.loads((self.dir / "fresh.json").read_text())["chunks"],
                            rec["chunks"])
        rc, lines = self._main("--manifest", str(man), "--plan-file", str(planf), "--chunk", "3", "--dry-run")
        self.assertEqual(rc, 0)
        self.assertEqual([l["key"] for l in lines[:-1]], chunk3)
        # errors: missing plan file, edited plan, another grid's plan, --chunk without a plan file
        with self.assertRaises(FileNotFoundError):
            self._main("--manifest", str(man), "--plan-file", str(self.dir / "nope.json"), "--chunk", "0")
        bad = dict(rec, cap_min=99)
        (self.dir / "edited.json").write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            self._main("--manifest", str(man), "--plan-file", str(self.dir / "edited.json"), "--chunk", "0")
        d = _smoke_dict()
        d["axes"]["seed"] = [0, 1, 2]
        with self.assertRaises(ValueError):
            sweep.load_plan_chunk(planf, sweep.load_grid(d), 0)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self._main("--manifest", str(man), "--chunk", "0")

    def test_dry_run_writes_nothing(self):
        man = self.dir / "m.csv"
        rc, lines = self._main("--manifest", str(man), "--dry-run", "--worker", "1/2")
        self.assertEqual(rc, 0)
        self.assertEqual(lines[-1]["would_run"], 4)
        self.assertFalse(man.exists())

    def test_failed_episode_reported_not_fatal(self):
        d = _smoke_dict()
        d["axes"]["model"].append({"id": "bad", "set": {"model": {"kind": "no-such-model"}}})
        g = sweep.load_grid(d)
        bad = [j for j in g.jobs if dict(j.ids)["model"] == "bad"][:1]
        out = io.StringIO()
        counts = sweep.run_share(g, bad + [j for j in g.jobs if dict(j.ids)["model"] != "bad"][:1],
                                 self.dir / "m.csv", None, out=out)
        self.assertEqual((counts["failed"], counts["ran"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
