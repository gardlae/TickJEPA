"""latmpc.timing.from_live: in-loop latency traces from the per-tick logs of LIVE episodes (A7).

Temp manifest + temp per-tick logs built here; nothing under traces/ or manifest.csv is touched."""

import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc import manifest as _manifest
from latmpc.runtime import clock as ck
from latmpc.timing import from_live as fl

LOG_COLS = "tick,t,deadline_met,latency_s,S_used,U_used,pos_err,att_err,call,plan_tick,stale,tilt_deg".split(",")


def _write_log(path: Path, latencies, S=768, U=10, every=5):
    """A per-tick log with one planner call every ``every`` ticks (100 Hz ticks), like the loop writes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_ticks = len(latencies) * every
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=LOG_COLS, lineterminator="\n")
        w.writeheader()
        k = 0
        for i in range(n_ticks):
            row = {"tick": i, "t": round(i * 0.01, 2), "pos_err": 0.1, "att_err": 0.2, "call": 0,
                   "plan_tick": -1, "stale": 0, "tilt_deg": 0.0, "deadline_met": "", "latency_s": "",
                   "S_used": "", "U_used": ""}
            if i % every == 0:
                row.update({"call": 1, "latency_s": repr(float(latencies[k])), "S_used": f"{S}.0",
                            "U_used": f"{U}.0", "deadline_met": 0.0})
                k += 1
            w.writerow(row)


def _row(run_id, *, device="orin-nano", mode="15W-jc", model="jepa_p2", S=768, U=10, contention="vit30",
         clock="LIVE", dirty="false", grid="88dc109fe33e", kind="episode", trace_path=""):
    r = {c: "" for c in _manifest.COLUMNS}
    r.update(run_id=run_id, kind=kind, git_commit="abc", dirty=dirty, seed="1", device=device,
             device_mode=mode, model=model, policy="fixed/shift", clock=clock, contention=contention,
             S=f"{S}.0", U=f"{U}.0", trace_path=trace_path,
             notes=f"config=base_episode.yaml; sweep_key=k{run_id}; sweep_grid={grid}; crashed=0")
    return r


def _write_manifest(path: Path, rows):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=_manifest.COLUMNS, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


class _Fixture:
    """Three LIVE vit30 episodes at S 768 (written out of run_id order), one at S 1024, one without the
    neighbour, one on another device, one dirty, one REPLAY, one timing row."""

    def __init__(self, d: Path):
        self.d = d
        rng = np.random.default_rng(0)
        self.lat = {rid: rng.uniform(0.012, 0.02, n) for rid, n in (("b", 4), ("a", 3), ("c", 5))}
        rows = []
        for rid in ("b", "a", "c"):                                      # deliberately unsorted
            _write_log(d / "logs" / f"{rid}.csv", self.lat[rid])
            rows.append(_row(rid, trace_path=f"logs/{rid}.csv"))        # relative to the manifest folder
        _write_log(d / "logs" / "s1024.csv", [0.05, 0.06], S=1024)
        rows.append(_row("d", S=1024, trace_path="logs/s1024.csv"))
        _write_log(d / "logs" / "none.csv", [0.015, 0.016])
        rows.append(_row("e", contention="", trace_path="logs/none.csv"))
        rows.append(_row("f", device="rtx5080", contention="", trace_path="logs/none.csv"))
        rows.append(_row("g", dirty="true", trace_path="logs/b.csv"))
        rows.append(_row("h", clock="REPLAY", trace_path="logs/b.csv"))
        rows.append(_row("i", kind="timing"))
        self.manifest = d / "manifest.csv"
        _write_manifest(self.manifest, rows)
        self.rows = _manifest.read_manifest(self.manifest)


class TestSelect(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = _Fixture(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_filters_pick_the_uniform_live_set_sorted_by_run_id(self):
        sel = fl.select_rows(self.fx.rows, grid_hash="88dc109fe33e", contention="vit30", S=768)
        self.assertEqual([r["run_id"] for r in sel], ["a", "b", "c"])
        sel = fl.select_rows(self.fx.rows, contention="", device="orin-nano")
        self.assertEqual([r["run_id"] for r in sel], ["e"])
        sel = fl.select_rows(self.fx.rows, run_ids=["c", "a"])
        self.assertEqual([r["run_id"] for r in sel], ["a", "c"])

    def test_dirty_non_live_and_non_episode_rows_are_never_selected(self):
        sel = fl.select_rows(self.fx.rows, S=768, contention="vit30", device="orin-nano")
        self.assertEqual({r["run_id"] for r in sel}, {"a", "b", "c"})     # not g (dirty), h (REPLAY), i (timing)

    def test_refuses_mixed_rows_and_empty_matches(self):
        with self.assertRaisesRegex(ValueError, "mix.*S="):
            fl.select_rows(self.fx.rows, contention="vit30", device="orin-nano")   # S 768 + 1024
        with self.assertRaisesRegex(ValueError, "mix.*contention="):
            fl.select_rows(self.fx.rows, S=768, device="orin-nano")               # vit30 + none
        with self.assertRaisesRegex(ValueError, "mix.*device="):
            fl.select_rows(self.fx.rows, S=768, contention="")                    # orin + rtx
        with self.assertRaisesRegex(ValueError, "no LIVE episode rows"):
            fl.select_rows(self.fx.rows, grid_hash="deadbeef0000")
        with self.assertRaisesRegex(ValueError, "not found"):
            fl.select_rows(self.fx.rows, run_ids=["a", "g"])                       # g is dirty


class TestTrace(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.fx = _Fixture(Path(self._tmp.name))
        self.sel = fl.select_rows(self.fx.rows, grid_hash="88dc109fe33e", contention="vit30", S=768)

    def tearDown(self):
        self._tmp.cleanup()

    def test_concatenation_order_counts_and_monotone_t(self):
        tr = fl.trace_from_rows(self.sel, self.fx.d)
        expect = np.concatenate([self.fx.lat["a"], self.fx.lat["b"], self.fx.lat["c"]])
        self.assertEqual(len(tr), 12)
        self.assertTrue(np.array_equal(tr.latency_s, expect))
        self.assertTrue((tr.S == 768).all() and (tr.U == 10).all())
        self.assertTrue((np.diff(tr.t) > 0).all())                        # offset per episode
        c = tr.meta["comments"]
        self.assertEqual((c["n_episodes"], c["n_calls"], c["calls_per_episode"]), (3, 12, "3,4,5"))
        self.assertEqual((c["source_run_ids"], c["grid_hash"], c["generator"]),
                         ("a,b,c", "88dc109fe33e", "from_live"))
        self.assertEqual(tr.meta["device"], "orin-nano")
        self.assertEqual(tr.meta["device_mode"], "15W-jc")

    def test_written_file_round_trips_with_S_U_and_matching_p95(self):
        tr = fl.trace_from_rows(self.sel, self.fx.d, deadline_s=0.015)
        out = fl.default_out(self.sel, tr, root=self.fx.d, stamp="20261125-120000")
        self.assertEqual(out, self.fx.d / "traces/orin-nano/15W-jc+inloop+vit30/timing/jepa_p2"
                         / "timing_plan_live_fp32_S768_U10_20261125-120000.csv")
        p = fl.write_live_trace(tr, out)
        back = ck.read_trace(p)
        self.assertTrue(np.array_equal(back.latency_s, tr.latency_s))
        self.assertTrue(np.array_equal(back.S, tr.S) and np.array_equal(back.U, tr.U))
        self.assertTrue(np.array_equal(back.t, tr.t))
        self.assertEqual(back.meta["precision"], "fp32")
        c = back.meta["comments"]
        self.assertEqual(float(c["p95_s"]), float(np.quantile(tr.latency_s, 0.95)))
        self.assertEqual(float(c["p50_s"]), float(np.quantile(tr.latency_s, 0.5)))
        self.assertEqual(float(c["miss_frac"]), float(np.mean(tr.latency_s > 0.015)))
        self.assertEqual(c["deadline_s"], "0.015")
        # REPLAY clock accepts it and walks the calls in order
        clk = ck.make_clock("REPLAY", p)
        self.assertEqual([clk.plan_latency(None, i) for i in range(12)], list(tr.latency_s))
        self.assertEqual(clk.plan_latency(None, 12), tr.latency_s[0])
        # a grid naming it as clock.trace gets a key (sha of this file)
        from latmpc.sweep import run_key
        k1 = run_key({"clock": {"mode": "REPLAY", "trace": str(p)}, "T_s": 10})
        k2 = run_key({"clock": {"mode": "REPLAY", "trace": str(p)}, "T_s": 10})
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 16)

    def test_refuses_to_overwrite(self):
        tr = fl.trace_from_rows(self.sel, self.fx.d)
        out = self.fx.d / "x.csv"
        fl.write_live_trace(tr, out)
        with self.assertRaises(FileExistsError):
            fl.write_live_trace(tr, out)

    def test_default_out_without_contention_has_no_suffix(self):
        sel = fl.select_rows(self.fx.rows, run_ids=["e"])
        tr = fl.trace_from_rows(sel, self.fx.d)
        out = fl.default_out(sel, tr, root=self.fx.d, stamp="s")
        self.assertEqual(out.parent, self.fx.d / "traces/orin-nano/15W-jc+inloop/timing/jepa_p2")

    def test_missing_log_and_log_without_calls_are_refused(self):
        rows = [dict(self.sel[0], trace_path="logs/nope.csv")]
        with self.assertRaises(FileNotFoundError):
            fl.trace_from_rows(rows, self.fx.d)
        _write_log(self.fx.d / "logs/empty.csv", [])
        with self.assertRaisesRegex(ValueError, "no planner calls"):
            fl.trace_from_rows([dict(self.sel[0], trace_path="logs/empty.csv")], self.fx.d)


class TestCli(unittest.TestCase):
    def test_main_writes_and_prints_summary(self):
        with tempfile.TemporaryDirectory() as d:
            fx = _Fixture(Path(d))
            out = Path(d) / "o" / "t.csv"
            buf = io.StringIO()
            rc = fl.main(["--manifest", str(fx.manifest), "--grid-hash", "88dc109fe33e", "--contention", "vit30",
                          "--S", "768", "--out", str(out)], out=buf)
            self.assertEqual(rc, 0)
            line = buf.getvalue().strip()
            self.assertTrue(line.startswith("from_live: 12 calls from 3 episodes; p50 "), line)
            self.assertIn("deadline 0.010 s, miss ", line)
            self.assertTrue(line.endswith(str(out)))
            self.assertEqual(len(ck.read_trace(out)), 12)
            # second run: refuses to overwrite, exit 2
            self.assertEqual(fl.main(["--manifest", str(fx.manifest), "--run-id", "a", "--out", str(out)],
                                     out=io.StringIO()), 2)
            # mixed rows: exit 2, nothing written
            self.assertEqual(fl.main(["--manifest", str(fx.manifest), "--device", "orin-nano",
                                      "--out", str(Path(d) / "o" / "m.csv")], out=io.StringIO()), 2)
            self.assertFalse((Path(d) / "o" / "m.csv").exists())


if __name__ == "__main__":
    unittest.main()
