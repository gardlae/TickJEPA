"""A5 draft (2026-11-22): the LIVE plant's realised real-time factor, in rows, scoring and the sweep.

Covers: ``plant_rt_of`` from the note and from the loop stamps; plant-time correction of a slow row; the A5
exclusion and the first-row-per-key rule (D-068) in ``prereg.confirmatory``; ``sweep.done_keys`` with ``plant_rt_min``; ``Anytime(deadline_s=...)``;
and a LIVE episode end to end on the numpy plant (QuadSimNP), whose notes carry ``plant_rt`` beside ``plant_impl``.
"""

import csv
import dataclasses
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from latmpc import manifest as mf
from latmpc.analysis import plant_rt as prt
from latmpc.analysis import prereg as P
from latmpc.plan import ExactQuadModel, Fixed, MPPIConfig
from latmpc.plan.sched import Anytime
from latmpc.runtime import clock as ck
from latmpc.runtime.loop import run_episode
from latmpc.sim import load_nominal
from latmpc.sim.refgen import gp_reference

NOM = load_nominal()
GRID_HASH = next(iter(P.GRIDS))                 # any frozen v1 grid hash
GRID_NAME = P.GRIDS[GRID_HASH]


def row(run_id, clock="LIVE", notes="", **kw):
    r = {c: "" for c in mf.COLUMNS}
    r.update(run_id=run_id, kind="episode", clock=clock, device="orin-nano", device_mode="15W-jc", model="jepa_p2",
             policy="fixed/shift", seed="0", ref_id="gp0", B="2560.0", lam="", **{"lambda": "4.0"}, miss_rate="1.0",
             rmse_pos="0.5", p50="0.035", p95="0.04", p99="0.041", dirty="false",
             notes=f"prereg=v1; sweep_key={run_id}; sweep_grid={GRID_HASH}; sweep_T_s=10; " + notes)
    r.pop("lam")
    r.update(kw)
    return r


class TestPlantRtOf(unittest.TestCase):
    def test_note_then_stamps_then_none(self):
        self.assertAlmostEqual(prt.plant_rt_of(row("a", notes="plant_rt=0.987")), 0.987)
        self.assertAlmostEqual(prt.plant_rt_of(row("b", notes="loop_unix0=100.0; loop_unix1=120.0")), 0.5)
        # A2 blow-up: the controller's window ended at tick 500 (5 s), not at sweep_T_s
        self.assertAlmostEqual(prt.plant_rt_of(row("b2", notes="loop_unix0=100.0; loop_unix1=110.0; planner_nonfinite_tick=500")), 0.5)
        self.assertEqual(prt.plant_time_corrected([row("nan", notes="plant_rt=nan")])[0]["lambda"], "4.0")
        self.assertEqual(prt.plant_rt_source(row("b", notes="loop_unix0=100.0; loop_unix1=120.0")), "loop_unix")
        self.assertIsNone(prt.plant_rt_of(row("c")))                                   # no stamps
        self.assertIsNone(prt.plant_rt_of(row("d", clock="REPLAY", notes="plant_rt=0.5")))   # not LIVE
        self.assertEqual(prt.plant_rt_source(row("c")), "none")

    def test_plant_time_correction(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "log.csv"
            with open(log, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["tick", "call", "latency_s"])
                for k, lat in ((0, 0.013), (5, 0.025), (10, 0.030), (15, 0.019)):   # plant-time deadline 20 ms
                    w.writerow([k, 1, lat])
                w.writerow([1, 0, ""])
            slow = row("s", notes="loop_unix0=0.0; loop_unix1=20.0", trace_path="log.csv")
            fast = row("f", notes="plant_rt=1.001")
            nolog = row("n", notes="loop_unix0=0.0; loop_unix1=20.0")
            out = prt.plant_time_corrected([slow, fast, nolog], trace_base=d)
        s, f, n = out
        self.assertAlmostEqual(float(s["lambda"]), 2.0)
        self.assertAlmostEqual(float(s["p95"]), 0.02)
        self.assertAlmostEqual(float(s["miss_rate"]), 0.5)               # 25 and 30 ms exceed 20 ms; 13 and 19 do not
        self.assertIn("plant_time_corrected=1; plant_rt_used=0.500; plant_time_m=log", s["notes"])
        self.assertEqual(f["lambda"], "4.0")
        self.assertNotIn("plant_time_corrected", f["notes"])
        self.assertAlmostEqual(float(n["lambda"]), 2.0)
        self.assertEqual(n["miss_rate"], "1.0")
        self.assertIn("plant_time_m=kept", n["notes"])

    def test_confirmatory_a5_rule(self):
        rows = [row("slow", notes="loop_unix0=0.0; loop_unix1=20.0"), row("ok", notes="plant_rt=0.998"),
                row("unknown"), row("replay", clock="REPLAY")]
        keep, excl = P.confirmatory(rows, [GRID_NAME])                      # frozen rule: no plant check
        self.assertEqual([r["run_id"] for r in keep], ["slow", "ok", "unknown", "replay"])
        self.assertEqual(excl, [])
        keep, excl = P.confirmatory(rows, [GRID_NAME], plant_rt_min=0.95)
        self.assertEqual([r["run_id"] for r in keep], ["ok", "replay"])
        self.assertEqual([e["run_id"] for e in excl], ["slow", "unknown"])
        self.assertIn("plant_rt=0.500 < 0.95", excl[0]["reason"])
        self.assertIn("unknown", excl[1]["reason"])
        self.assertIsNone(P.PLANT_RT_RULE)                                  # the module default is untouched

    def test_rate_table_and_exclusions(self):
        rows = [row("slow", notes="loop_unix0=0.0; loop_unix1=20.0"), row("ok", notes="plant_rt=0.998"),
                row("pi", device="pi5", device_mode="default-perf", notes="plant_rt=1.002")]
        t = {(x["unit"], x["mode"]): x for x in prt.rate_table(rows)}
        self.assertEqual(t[("orin-nano", "15W-jc")]["n_below"], 1)
        self.assertEqual(t[("orin-nano", "15W-jc")]["sources"], {"loop_unix": 1, "note": 1})
        self.assertEqual(t[("pi5", "default-perf")]["n_below"], 0)
        ex = prt.a5_exclusions(rows)[GRID_NAME]
        self.assertEqual((ex["rows"], ex["live"], ex["excluded"], ex["unknown"]), (3, 3, 1, 0))


class TestFirstRowPerKey(unittest.TestCase):
    """D-068: a re-fly of a key (``--plant-rt-min``) never enters the pre-registered verdict; it enters only the
    plant-rate sensitivity, where the first *real-time* row of the key is the one kept."""

    def test_refly_rows_never_enter_the_frozen_verdict(self):
        first = row("first", notes="loop_unix0=0.0; loop_unix1=20.0")          # the recorded slow-plant row
        refly = row("refly", notes="plant_rt=0.999")
        refly["notes"] = refly["notes"].replace("sweep_key=refly", "sweep_key=first")
        refly2 = row("refly2", notes="plant_rt=1.001")
        refly2["notes"] = refly2["notes"].replace("sweep_key=refly2", "sweep_key=first")
        other = row("other", notes="plant_rt=0.999")
        rows = [first, refly, other, refly2]
        keep, excl = P.confirmatory(rows, [GRID_NAME])                          # frozen rule: first row per key
        self.assertEqual([r["run_id"] for r in keep], ["first", "other"])
        self.assertEqual([e["run_id"] for e in excl], ["refly", "refly2"])
        self.assertTrue(excl[0]["reason"].startswith("re-fly of sweep_key=first"))
        self.assertEqual(P._excluded_md(excl), "2 re-fly (first row per key kept, D-068)")
        keep, excl = P.confirmatory(rows, [GRID_NAME], plant_rt_min=0.95)     # sensitivity: first real-time row
        self.assertEqual([r["run_id"] for r in keep], ["refly", "other"])
        self.assertEqual([e["run_id"] for e in excl], ["first", "refly2"])
        self.assertIn("plant_rt=0.500 < 0.95", excl[0]["reason"])
        self.assertTrue(excl[1]["reason"].startswith("re-fly"))

    def test_same_key_under_another_grid_is_not_a_refly(self):
        a = row("a", notes="plant_rt=1.0")
        b = row("b", notes="plant_rt=1.0")
        other_hash = [h for h in P.GRIDS if h != GRID_HASH][0]
        b["notes"] = b["notes"].replace(f"sweep_key=b; sweep_grid={GRID_HASH}", f"sweep_key=a; sweep_grid={other_hash}")
        keep, excl = P.confirmatory([a, b], [GRID_NAME, P.GRIDS[other_hash]])
        self.assertEqual([r["run_id"] for r in keep], ["a", "b"])
        self.assertEqual(excl, [])


class TestSweepDoneKeys(unittest.TestCase):
    def test_slow_plant_rows_do_not_count_as_done(self):
        from latmpc.sweep import done_keys
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.csv"
            with open(p, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=mf.COLUMNS)
                w.writeheader()
                for r in (row("aaaa", notes="loop_unix0=0.0; loop_unix1=20.0"), row("bbbb", notes="plant_rt=1.000"),
                          row("cccc", clock="REPLAY"), row("dddd")):
                    w.writerow(r)
            self.assertEqual(done_keys(p), {"aaaa", "bbbb", "cccc", "dddd"})
            self.assertEqual(done_keys(p, 0.95), {"bbbb", "cccc"})


class TestAnytimeDeadline(unittest.TestCase):
    def test_default_is_unchanged(self):
        a = Anytime(10, 1024)
        self.assertEqual((a.name, repr(a), a.plan_deadline(0.01)), ("anytime", "Anytime(U=10, S_max=1024)", 0.01))
        self.assertEqual(Fixed(256, 10).plan_deadline(0.01), 0.01)

    def test_own_deadline(self):
        a = Anytime(10, 1024, deadline_s=0.045)
        self.assertEqual(a.name, "anytime45ms")
        self.assertEqual(repr(a), "Anytime(U=10, S_max=1024, deadline_s=0.045)")
        self.assertEqual(a.plan_deadline(0.01), 0.045)
        with self.assertRaises(ValueError):
            Anytime(10, 1024, deadline_s=0.0)

    def test_run_from_config_reads_it(self):
        """The policy block's deadline_s reaches the row (policy name) and the config hash; without it nothing changes."""
        import yaml
        from latmpc.runtime import loop as L
        with tempfile.TemporaryDirectory() as d:
            rows = {}
            for tag, extra in (("d45", {"deadline_s": 0.045}), ("plain", {})):
                cfg = {"name": "t", "seed": 0, "T_s": 0.3, "mppi": {"S": 16, "U": 4, "lam": 100.0, "chunk": 8,
                                                                    "use_cuda_graphs": False, "cost_norm": False},
                       "policy": {"kind": "anytime", "U": 4, "S_max": 16, **extra}, "clock": {"mode": "LIVE"},
                       "model_dt_sim": 0.025, "dt_sim": 0.005}
                cp = Path(d) / f"{tag}.yaml"
                cp.write_text(yaml.safe_dump(cfg))
                rows[tag] = L.run_from_config(cp, manifest_path=Path(d) / "m.csv").manifest_row
            self.assertEqual(rows["d45"]["policy"], "anytime45ms/shift")
            self.assertEqual(rows["plain"]["policy"], "anytime/shift")
            self.assertNotEqual(rows["d45"]["config_hash"], rows["plain"]["config_hash"])
            self.assertIn("plant_rt=", rows["d45"]["notes"])


U_H = 4
CFG = MPPIConfig(S=8, U=U_H, lam=100.0, chunk=8, use_cuda_graphs=False, cost_norm=False)
REF = gp_reference(1, 100 + 5 * U_H + 20, params=NOM, dt=0.01)


class SleepModel:
    name = "sleepy"

    def __init__(self, sleep_s):
        self.inner = ExactQuadModel(NOM, dt_sim=0.025)
        self.action_bounds = self.inner.action_bounds
        self.sleep_s = sleep_s

    def rollout(self, x_hist, a_hist, a_fut):
        if self.sleep_s:
            time.sleep(self.sleep_s)
        return self.inner.rollout(x_hist, a_hist, a_fut)

    def cost_per_rollout_step(self):
        return self.inner.cost_per_rollout_step()


class TestLivePlantNotes(unittest.TestCase):
    def test_notes_and_rate(self):
        with tempfile.TemporaryDirectory() as d:
            res = run_episode(SleepModel(0.012), CFG, Fixed(8, U_H), ck.LiveClock(), REF, NOM, T_s=0.8, dt_sim=5e-3,
                              manifest_path=Path(d) / "m.csv")
            notes = res.manifest_row["notes"]
            self.assertIn("plant_impl=numpy; sim_overruns=", notes)
            self.assertEqual(notes.count("sim_overruns="), 1)
            self.assertIn("plant_rt=", notes)
            self.assertIn("plant_step_p95_s=", notes)
            rt = prt.plant_rt_of(res.manifest_row)
            self.assertAlmostEqual(rt, res.info["plant_rt"], places=3)
            self.assertGreater(rt, 0.8, f"the plant fell behind on this host ({rt:.3f})")
            self.assertLess(rt, 1.05)
            self.assertGreater(res.info["plant_step_p50_s"], 0.0)
            self.assertTrue(res.metrics["finite"])
            self.assertEqual(len(res.log["tick"]), 80)

    def test_offline_rows_have_no_plant_notes(self):
        res = run_episode(SleepModel(0.0), CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), REF, NOM, T_s=0.3,
                          dt_sim=5e-3)
        from latmpc.runtime.loop import plant_notes
        self.assertEqual(plant_notes(res.info), "")


if __name__ == "__main__":
    unittest.main()
