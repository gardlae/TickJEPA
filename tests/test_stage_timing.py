"""Per-stage timers of planner calls, their LIVE manifest notes and the timing-card breakdown.

Default suite: CPU only, < 10 s (one short LIVE episode against a sleeping model).
``LATMPC_SLOW=1`` adds the overhead check: p50 plan latency with the timers on vs off (criterion 2, < 2 %).
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import io
import os
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from latmpc import manifest as mf
from latmpc.analysis import timing_card as tc
from latmpc.plan import Anytime, ExactQuadModel, Fixed, MPPIConfig
from latmpc.plan.mppi import MPPI
from latmpc.runtime import clock as ck
from latmpc.runtime.loop import STAGES_IN, run_episode
from latmpc.sim import load_nominal
from latmpc.sim.refgen import gp_reference

NOM = load_nominal()
U_H = 4
CFG = MPPIConfig(S=8, U=U_H, lam=100.0, chunk=8, use_cuda_graphs=False, cost_norm=False)
REF = gp_reference(1, 80 + 5 * U_H + 20, params=NOM, dt=0.01)
SLEEP_S = 0.02


class SleepModel:
    """Exact model whose rollout also sleeps ``sleep_s`` (as tests/test_runtime.py's)."""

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


def _hist():
    x = np.tile(REF.x_ref[0], (10, 1))
    a = np.full((10, 4), NOM.hover_thrust())
    ref = {"x_ref": REF.x_ref[5:5 + 5 * U_H:5], "a_ref": REF.a_ref[5:5 + 5 * U_H:5]}
    return x, a, ref


class TestPlannerStages(unittest.TestCase):
    def test_fixed_stages_sum_to_call(self):
        planner = MPPI(SleepModel(0.005), CFG)
        x, a, ref = _hist()
        _, info = planner.plan(x, a, ref, None, Fixed(8, U_H))
        st = planner.last_stages
        self.assertEqual(set(st), {"prep", "rollout", "cost"})
        self.assertTrue(all(v >= 0 for v in st.values()))
        self.assertGreaterEqual(st["rollout"], 0.005)
        total = info.t_end - info.t_start
        self.assertLess(abs(total - sum(st.values())), 0.05 * total)    # criterion (1): within 5 %

    def test_anytime_sums_over_chunks(self):
        planner = MPPI(SleepModel(0.002), dataclasses.replace(CFG, S=32, chunk=8))
        x, a, ref = _hist()
        _, info = planner.plan(x, a, ref, None, Anytime(U_H, 32))
        self.assertEqual(info.chunks_done, 4)
        self.assertGreaterEqual(planner.last_stages["rollout"], 4 * 0.002)
        total = info.t_end - info.t_start
        self.assertLess(abs(total - sum(planner.last_stages.values())), 0.05 * total)

    def test_durations_read_after_plan_returns(self):
        # critic fix (PR review): on CUDA the loop measures latency after plan()'s device-to-host copy,
        # so the event reads (durations()) must not run inside plan().
        from latmpc.plan import mppi as _m
        calls = []
        orig = _m._StageTimer.durations

        def spy(self):
            calls.append(1)
            return orig(self)
        planner = MPPI(SleepModel(0.0), CFG)
        x, a, ref = _hist()
        _m._StageTimer.durations = spy
        try:
            planner.plan(x, a, ref, None, Fixed(8, U_H))
            self.assertEqual(calls, [])                 # nothing read inside plan()
            st = planner.last_stages
            self.assertEqual(calls, [1])
            self.assertIs(planner.last_stages, st)     # cached, read once
        finally:
            _m._StageTimer.durations = orig

    def test_timers_off_same_plan(self):
        x, a, ref = _hist()
        on = MPPI(ExactQuadModel(NOM, dt_sim=0.025), CFG)
        off = MPPI(ExactQuadModel(NOM, dt_sim=0.025), CFG)
        off.stage_timers = False
        u_on, i_on = on.plan(x, a, ref, None, Fixed(8, U_H))
        u_off, i_off = off.plan(x, a, ref, None, Fixed(8, U_H))
        self.assertIsNone(off.last_stages)
        self.assertEqual(set(on.last_stages), {"prep", "rollout", "cost"})
        self.assertTrue(np.array_equal(u_on.numpy(), u_off.numpy()))   # timers change no number

    def test_env_disables(self):
        old = os.environ.get("LATMPC_STAGE_TIMERS")
        os.environ["LATMPC_STAGE_TIMERS"] = "0"
        try:
            self.assertFalse(MPPI(ExactQuadModel(NOM, dt_sim=0.025), CFG).stage_timers)
        finally:
            if old is None:
                os.environ.pop("LATMPC_STAGE_TIMERS")
            else:
                os.environ["LATMPC_STAGE_TIMERS"] = old


class TestLiveStageNotes(unittest.TestCase):
    def test_live_episode_records_stages(self):
        with tempfile.TemporaryDirectory() as d:
            mp = Path(d) / "manifest.csv"
            r = run_episode(SleepModel(SLEEP_S), CFG, Fixed(8, U_H), ck.LiveClock(), REF, NOM,
                            T_s=0.5, dt_sim=0.005, manifest_path=mp, notes="config=x.yaml; k=v")
            rows = mf.read_manifest(mp)
        recs = r.info["stages"]
        self.assertEqual(len(recs), r.metrics["n_calls"])
        for rec, lat in zip(recs, r.calls["latency_s"]):
            self.assertEqual(rec["call"], lat)
            inside = sum(rec[k] for k in STAGES_IN if k in rec)
            self.assertAlmostEqual(inside + rec["other"], lat, places=12)   # other is the rest, exactly
            self.assertLess(abs(rec["other"]), 0.05 * lat)                  # and small on the CPU
            self.assertGreaterEqual(rec["rollout"], SLEEP_S)
            self.assertNotIn("d2h", rec)                                    # CPU: no copy
            self.assertGreaterEqual(rec["state_in"], 0.0)
            self.assertGreaterEqual(rec["action_out"], 0.0)
        n = tc.parse_notes(rows[0]["notes"])
        notes = rows[0]["notes"]
        self.assertTrue(notes.startswith("config=x.yaml; k=v; rmse_att in deg; run_hist="))   # existing keys first
        self.assertLess(notes.index("stale_frac="), notes.index("st_n="))
        self.assertEqual(int(n["st_n"]), len(recs))
        self.assertEqual(n["st_timer"], "perf_counter")
        self.assertEqual(n["st_fused"], "0")
        self.assertEqual(n["st_encode"], "in_rollout")
        for k in ("prep", "rollout", "cost", "other", "call", "state_in", "action_out"):
            for s in ("p50", "p95", "mean"):
                self.assertIn(f"st_{k}_{s}_s", n)
        self.assertNotIn("st_d2h_p50_s", n)
        self.assertAlmostEqual(float(n["st_call_p50_s"]), r.metrics["p50"], delta=1e-3 * r.metrics["p50"])
        self.assertGreaterEqual(float(n["st_rollout_p50_s"]), SLEEP_S)

    def test_non_live_rows_get_no_stage_keys(self):
        with tempfile.TemporaryDirectory() as d:
            mp = Path(d) / "manifest.csv"
            clock = ck.ConstantClock(ck.Trace(np.array([0.004, 0.006])))
            run_episode(ExactQuadModel(NOM, dt_sim=0.025), CFG, Fixed(8, U_H), clock, REF, NOM,
                        T_s=0.2, dt_sim=0.005, manifest_path=mp)
            notes = mf.read_manifest(mp)[0]["notes"]
        self.assertNotIn("st_", notes)


def _row(run_id, device, contention, model="jepa_p2", S=256, U=10, rollout=4e-3, d2h=None, keys=True):
    st = {"prep": 0.5e-3, "rollout": rollout, "cost": 1e-3}
    if d2h is not None:
        st["d2h"] = d2h
    st["other"] = 0.2e-3
    st["call"] = sum(st.values())
    st["state_in"], st["action_out"] = 0.05e-3, 0.02e-3
    notes = "config=a.yaml; rmse_att in deg; run_hist={}; stale_frac=0.000"
    if keys:
        notes += f"; st_n=50; st_timer=perf_counter; st_fused=0; st_encode=in_rollout"
        for k, v in st.items():
            notes += f"; st_{k}_p50_s={v:.4g}; st_{k}_p95_s={1.5 * v:.4g}; st_{k}_mean_s={v:.4g}"
    return {"run_id": run_id, "kind": "episode", "clock": "LIVE", "device": device, "device_mode": "MAXN",
            "model": model, "S": str(S), "U": str(U), "contention": contention, "p50": str(st["call"]),
            "notes": notes}


ROWS = [
    _row("20261115T000001Z-a", "orin-nano", "", d2h=0.3e-3),
    _row("20261115T000002Z-b", "orin-nano", "", d2h=0.3e-3, rollout=6e-3),
    _row("20261115T000003Z-c", "orin-nano", "gpu-vit30", d2h=0.3e-3, rollout=9e-3),
    _row("20261115T000004Z-d", "orin-nano", "cpu12", d2h=0.3e-3, rollout=5e-3),
    _row("20261115T000005Z-e", "pi5", "", model="exact", S=64),
    _row("20261115T000006Z-f", "pi5", "", keys=False),                     # before the stage timers: skipped
    {"run_id": "20261115T000007Z-g", "kind": "timing", "device": "pi5", "notes": "st_n=3"},   # not episode
]


class TestBreakdown(unittest.TestCase):
    def test_build(self):
        bd = tc.build_breakdown(ROWS)
        keys = [(t["device"], t["model"], t["neighbour"]) for t in bd]
        self.assertEqual(keys, [("orin-nano", "jepa_p2", "none"), ("orin-nano", "jepa_p2", "cpu12"),
                                ("orin-nano", "jepa_p2", "gpu-vit30"), ("pi5", "exact", "none")])
        o = bd[0]
        self.assertEqual(o["n_eps"], 2)
        self.assertEqual(o["n_calls"], 100)
        self.assertAlmostEqual(o["rollout_ms"], 5.0)     # median of 4 and 6 ms
        self.assertAlmostEqual(o["d2h_ms"], 0.3)
        total = sum(o[f"{k}_ms"] for k in tc.BD_STAGES)
        self.assertAlmostEqual(total, o["call_ms"], places=6)   # mean stages add up to the call
        p = bd[3]
        self.assertIsNone(p["d2h_ms"])                          # absent, not zero-filled
        self.assertEqual(p["n_eps"], 1)                         # the pi5 row from before the stage timers is skipped
        self.assertEqual(tc.build_breakdown(ROWS, stat="p95")[0]["rollout_ms"], 7.5)

    def test_key_cells_filter(self):
        bd = tc.build_breakdown(ROWS, cells=[("exact", 64, 10)])
        self.assertEqual([t["device"] for t in bd], ["pi5"])
        self.assertEqual(tc._parse_cells("jepa_p2:256:10, exact:64:10"), [("jepa_p2", 256, 10), ("exact", 64, 10)])

    def test_render(self):
        bd = tc.build_breakdown(ROWS)
        md = tc.breakdown_markdown(bd)
        self.assertIn("### orin-nano", md)
        self.assertIn("### pi5", md)
        self.assertIn("gpu-vit30", md)
        self.assertIn("20261115T000003Z-c", md)
        self.assertNotIn("20261115T000006Z-f", md)
        bar = tc.stacked_bar(bd[2])          # gpu-vit30: 0.5 + 9 + 1 + 0.3 + 0.2 = 11 ms > the deadline
        self.assertEqual(bar.count("R"), 36)
        self.assertIn("|", bar)
        self.assertNotIn("|", tc.stacked_bar(bd[3]))
        got = list(csv.DictReader(io.StringIO(tc.breakdown_csv(bd))))
        self.assertEqual(tuple(got[0]), tc.BD_COLUMNS)
        self.assertEqual(len(got), 4)
        self.assertEqual(got[3]["d2h_ms"], "")
        with tempfile.TemporaryDirectory() as d:
            paths = tc.write_breakdown(bd, d)
            self.assertTrue(all(Path(v).exists() for v in paths.values()))
            mp = Path(d) / "m.csv"
            cols = sorted({k for r in ROWS for k in r})
            with open(mp, "w", newline="") as fh:
                w = csv.DictWriter(fh, cols)
                w.writeheader()
                w.writerows(ROWS)
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(tc.main(["--manifest", str(mp), "--device", "orin-nano", "--out", d,
                                          "--breakdown"]), 0)
                self.assertEqual(tc.main(["--manifest", str(mp), "--device", "lenovo-cpu", "--out", d,
                                          "--breakdown"]), 1)
            self.assertIn("### orin-nano", out.getvalue())


@unittest.skipUnless(os.environ.get("LATMPC_SLOW") == "1", "LATMPC_SLOW=1 for the timer overhead check")
class TestOverhead(unittest.TestCase):
    """Criterion (2): p50 plan latency with the timers on vs off, interleaved, on this host's CPU."""

    def test_overhead_under_2pct(self):
        import torch
        torch.set_num_threads(1)
        cfg = MPPIConfig(S=256, U=10, use_cuda_graphs=False)
        x, a, _ = _hist()
        ref = {"x_ref": REF.x_ref[5:55:5], "a_ref": REF.a_ref[5:55:5]}
        pl = {on: MPPI(ExactQuadModel(NOM, dt_sim=0.025), cfg) for on in (True, False)}
        pl[False].stage_timers = False
        lat = {True: [], False: []}
        for i in range(600):
            for on in ((True, False) if i % 2 else (False, True)):
                _, info = pl[on].plan(x, a, ref, None, Fixed(256, 10))
                if i >= 50:                      # warm-up excluded
                    lat[on].append(info.t_end - info.t_start)
        p50 = {k: float(np.median(v)) for k, v in lat.items()}
        ovh = p50[True] / p50[False] - 1.0
        print(f"\nL-46 overhead: p50 on {p50[True] * 1e3:.4f} ms, off {p50[False] * 1e3:.4f} ms, "
              f"overhead {ovh * 100:+.2f} % (n={len(lat[True])} each)")
        self.assertLess(ovh, 0.02)


if __name__ == "__main__":
    unittest.main()
