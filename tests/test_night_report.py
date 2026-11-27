"""The morning report of a night plan (latmpc.analysis.night_report) on a synthetic manifest, a fake PREREG.md
with two hash rows, and a plan with one grid job and one shell job. Standard library and yaml only; nothing
here reads or writes the tracked manifest."""

import contextlib
import csv
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path

import yaml

from latmpc.analysis import night_report as nr
from latmpc.manifest import COLUMNS
from tests._release import needs  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
NIGHTS = EXP / "nights"

GRID = "0123456789ab"           # esc2_pilot_pi5 in the fake PREREG
OTHER = "fedcba987654"          # pilot_laptop_cpu
SHA = "0" * 64
PREREG = f"""# PREREG (fake)

## 7. Frozen configs and their hashes

| File | Config hash | File sha256 | Jobs | Role |
| --- | --- | --- | --- | --- |
| `configs/prereg/esc2_pilot_pi5.yaml` | `{GRID}` | `{SHA}` | 3 | fake Pi grid |
| `configs/prereg/pilot_laptop_cpu.yaml` | `{OTHER}` | `{SHA}` | 60 | fake laptop grid |

- a bullet mention that is not a row: `configs/prereg/esc2_pilot_pi5.yaml`: config hash `deadbeefcafe`.
"""
NOW = dt.datetime(2026, 11, 24, 7, 0, tzinfo=dt.timezone(dt.timedelta(hours=-8)))


def plan_dict(rows=3, **over):
    p = {"night": "2026-11-23", "device": "pi5", "runs_on": "laptop",
         "title": "A5 in-between pilot on the Pi 5: 3 flights", "purpose": "a test plan", "cap_min": 60,
         "decision": None, "seals": [], "expect": {"clocks": "fixed", "plant_rt": [0.95, 1.05]},
         "jobs": [{"kind": "pi5_episodes", "grid": "configs/sweep/esc2_pilot_pi5.yaml", "threads": 3,
                   "rows": rows, "mode": None},
                  {"kind": "shell", "name": "release-test", "command": "make test", "rows": 0}],
         "morning": ["3 of 3 rows, 0 failed"], "next": "score A5"}
    p.update(over)
    return p


def make_row(run_id, grid=GRID, *, model="jepa_p2", wall=9.96, dirty="false", crashed="0", overruns="0",
             commit="52023c10" + "0" * 32, lam="2.0", miss="1.0", clock="LIVE", extra=""):
    """One episode row of ``grid`` with the LIVE notes; ``wall`` is loop_unix1 - loop_unix0 of the 10 s episode."""
    notes = (f"config=base_episode.yaml; prereg=v1; sweep_key=ee97d1f5b1f9dbc9; sweep_grid={grid}; sweep_T_s=10; "
             f"rmse_att in deg; crashed={crashed}; crash_rule=L-37; loop_unix0=1795400000.000; "
             f"loop_unix1={1795400000.0 + wall:.3f}; plant_impl=numpy; sim_overruns={overruns}")
    if extra:
        notes += "; " + extra
    row = {c: "" for c in COLUMNS}
    row.update(run_id=run_id, kind="episode", git_commit=commit, dirty=dirty, config_hash="b7cdd0dbf596", seed="0",
               device="pi5", device_mode="default-perf", model=model, policy="fixed/shift", clock=clock, ref_id="lem0",
               S="256.0", U="10.0", miss_rate=miss, rmse_pos="0.5", wall_s="11.5", notes=notes)
    row["lambda"] = lam
    return row


def three_rows(**over):
    return [make_row("20261123-221501-aaaaaaaa", **over), make_row("20261123-221601-bbbbbbbb", model="exact", **over),
            make_row("20261124-001701-cccccccc", **over)]


class Fixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.prereg = self.dir / "PREREG.md"
        self.prereg.write_text(PREREG, encoding="utf-8")

    def tearDown(self):
        self._tmp.cleanup()

    def write_manifest(self, rows):
        p = self.dir / "manifest.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return p

    def write_plan(self, plan):
        p = self.dir / f"{plan['night']}-{plan['device']}.yaml"
        p.write_text(yaml.safe_dump(plan, sort_keys=False), encoding="utf-8")
        return p

    def run_main(self, rows, plan):
        """(exit code, stdout, report dict) of the CLI on ``rows`` and ``plan``, with --out and --json."""
        m, p = self.write_manifest(rows), self.write_plan(plan)
        out, js = self.dir / "results" / "nights" / "r.md", self.dir / "results" / "nights" / "r.json"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = nr.main(["--plan", str(p), "--manifest", str(m), "--prereg", str(self.prereg),
                            "--out", str(out), "--json", str(js)])
        self.assertTrue(out.exists() and js.exists())
        self.assertEqual(out.read_text(encoding="utf-8"), buf.getvalue().rstrip("\n") + "\n")
        return code, buf.getvalue(), json.loads(js.read_text(encoding="utf-8"))


class TestNightReport(Fixture):
    def test_complete_and_clean(self):
        code, md, rep = self.run_main(three_rows(), plan_dict())
        self.assertEqual(code, 0)
        self.assertEqual(rep["verdict"], "COMPLETE")
        grid = rep["jobs"][0]
        self.assertEqual((grid["hash"], grid["expected"], grid["total"], grid["new"], grid["missing"]), (GRID, 3, 3, 3, 0))
        self.assertEqual(grid["days"], {"20261123": 2, "20261124": 1})
        self.assertEqual(grid["rows_by_model"], {"jepa_p2": 2, "exact": 1})
        self.assertEqual(grid["crashed_by_model"], {})
        self.assertEqual(grid["commits"], ["52023c10" + "0" * 32])
        self.assertEqual(grid["plant_rt"]["n"], 3)
        self.assertAlmostEqual(grid["plant_rt"]["min"], 10 / 9.96, places=6)
        self.assertEqual(rep["anomalies"], [])
        self.assertEqual(rep["jobs"][1]["note"], "not checked by the manifest")
        self.assertIn("**COMPLETE** (exit 0)", md)
        self.assertIn("| pi5_episodes | `esc2_pilot_pi5` | 0123456789ab | 3 | 3 | 3 | 0 | 0 | 0 |", md)
        self.assertIn("`release-test`: `make test`: not checked by the manifest", md)
        self.assertIn("- [ ] 3 of 3 rows, 0 failed", md)
        self.assertIn("score A5", md)

    def test_missing_rows_incomplete(self):
        code, md, rep = self.run_main(three_rows()[:2], plan_dict())
        self.assertEqual((code, rep["verdict"], rep["missing"]), (1, "INCOMPLETE", 1))
        self.assertEqual((rep["jobs"][0]["total"], rep["jobs"][0]["missing"]), (2, 1))
        self.assertIn("Missing rows: 1 (INCOMPLETE)", md)

    def test_slow_and_dirty_rows_are_anomalies(self):
        rows = three_rows()
        rows[0] = make_row("20261123-221501-aaaaaaaa", wall=10 / 0.45)       # plant at 0.45 real time
        rows[1] = make_row("20261123-221601-bbbbbbbb", model="exact", dirty="true")
        code, md, rep = self.run_main(rows, plan_dict())
        self.assertEqual((code, rep["verdict"]), (2, "COMPLETE WITH ANOMALIES"))
        grid = rep["jobs"][0]
        self.assertEqual((grid["total"], grid["missing"], grid["dirty"], grid["plant_rt"]["flagged"]), (3, 0, 1, 1))
        self.assertAlmostEqual(grid["plant_rt"]["min"], 0.45, places=4)     # loop_unix1 is written to the ms
        self.assertEqual(len(rep["anomalies"]), 2)
        self.assertIn("esc2_pilot_pi5: 1 dirty rows (dirty=true)", rep["anomalies"])
        self.assertTrue(any("plant_rt (sim/wall) outside [0.95, 1.05] (min 0.45" in a for a in rep["anomalies"]))
        self.assertIn("## Anomalies\n\n- esc2_pilot_pi5:", md)

    def test_nonfinite_row_excluded_from_plant_rt_but_counted(self):
        rows = three_rows()
        rows[2] = make_row("20261124-001701-cccccccc", wall=2.0, crashed="1", extra="planner_nonfinite_tick=560")
        code, md, rep = self.run_main(rows, plan_dict())
        grid = rep["jobs"][0]
        self.assertEqual((grid["total"], grid["nonfinite"], grid["plant_rt"]["n"], grid["plant_rt"]["skipped_nonfinite"]),
                         (3, 1, 2, 1))
        self.assertLess(grid["plant_rt"]["max"], 1.05)          # the 5.0 ratio of the stopped row is not in the range
        self.assertEqual(grid["crashed_by_model"], {"jepa_p2": 1})
        self.assertEqual((code, rep["verdict"], rep["anomalies"]), (0, "COMPLETE", []))
        self.assertIn("planner_nonfinite_tick 1 (left out of plant_rt)", md)

    def test_overruns_crashes_and_reflies_are_descriptive(self):
        rows = three_rows(overruns="3", crashed="1") + [make_row("20261120-100000-dddddddd", commit="a" * 40)]
        code, md, rep = self.run_main(rows, plan_dict())
        grid = rep["jobs"][0]
        self.assertEqual((grid["total"], grid["new"], grid["extra"], grid["overruns"]), (4, 3, 1, 3))
        self.assertEqual(grid["crashed_by_model"], {"jepa_p2": 2, "exact": 1})   # the old re-fly row did not crash
        self.assertEqual(len(grid["commits"]), 2)
        self.assertEqual((code, rep["anomalies"]), (0, []))
        self.assertIn("1 rows beyond expected (re-flies)", md)

    def test_clocks_note_against_expect(self):
        rows = three_rows(extra="clocks=fixed")
        rows[1]["notes"] = rows[1]["notes"].replace("clocks=fixed", "clocks=scaling")
        code, _, rep = self.run_main(rows, plan_dict())
        self.assertEqual((code, rep["jobs"][0]["clocks"], rep["jobs"][0]["clocks_off"]), (2, {"fixed": 2, "scaling": 1}, 1))
        self.assertTrue(any("clocks != fixed" in a for a in rep["anomalies"]))

    def test_unfrozen_grid_counts_zero(self):
        plan = plan_dict()
        plan["jobs"][0]["grid"] = "configs/sweep/expl_ort_esc_pi5.yaml"
        code, md, rep = self.run_main(three_rows(), plan)
        grid = rep["jobs"][0]
        self.assertEqual((grid["hash"], grid["total"], grid["missing"], grid["note"]), (None, 0, 3, nr.NOT_FROZEN))
        self.assertEqual((code, rep["verdict"]), (1, "INCOMPLETE"))
        self.assertIn("expl_ort_esc_pi5: no hash row (not frozen)", rep["anomalies"])
        self.assertIn("no hash row (not frozen)", md)

    def test_report_only_grid_kind_counts_like_a_grid_job(self):
        plan = plan_dict()
        plan["jobs"] = [{"kind": "laptop_pilot", "grid": "configs/sweep/pilot_laptop_cpu.yaml", "rows": 1},
                        {"kind": "grid", "grid": "configs/sweep/esc2_pilot_pi5.yaml", "rows": 3}]
        rows = three_rows() + [make_row("20261123-230000-eeeeeeee", grid=OTHER)]
        code, md, rep = self.run_main(rows, plan)
        self.assertEqual([(j["kind"], j["hash"], j["total"], j["missing"]) for j in rep["jobs"]],
                         [("laptop_pilot", OTHER, 1, 0), ("grid", GRID, 3, 0)])
        self.assertEqual((code, rep["verdict"]), (0, "COMPLETE"))
        self.assertIn("| grid | `esc2_pilot_pi5` |", md)
        code, _, rep = self.run_main(rows[:2], plan)
        self.assertEqual((code, rep["verdict"], rep["jobs"][1]["missing"]), (1, "INCOMPLETE", 1))

    def test_count_new_judges_the_night_window_only(self):
        """A re-fly night: 3 old slow dirty rows plus 3 new clean rows; ``count: new`` judges the new ones."""
        old = [make_row(f"20261119-10000{i}-{'a' * 8}", wall=20.0, dirty="true", overruns="4") for i in range(3)]
        plan = plan_dict()
        plan["jobs"][0]["count"] = "new"
        code, md, rep = self.run_main(old + three_rows(), plan)
        grid = rep["jobs"][0]
        self.assertEqual((grid["count"], grid["total"], grid["new"], grid["earlier"], grid["missing"]), ("new", 6, 3, 3, 0))
        self.assertEqual((grid["dirty"], grid["overruns"], grid["plant_rt"]["n"], grid["plant_rt"]["flagged"]), (0, 0, 3, 0))
        self.assertEqual((code, rep["verdict"], rep["anomalies"]), (0, "COMPLETE", []))
        self.assertIn("earlier rows: 3 (not judged)", md)
        self.assertIn("| pi5_episodes (count: new) |", md)
        code, _, rep = self.run_main(old + three_rows()[:2], plan)     # one new row short: incomplete
        self.assertEqual((code, rep["jobs"][0]["missing"]), (1, 1))
        plan["jobs"][0]["count"] = "all"                                # default: the old rows count and are flagged
        code, _, rep = self.run_main(old + three_rows(), plan)
        self.assertEqual((code, rep["jobs"][0]["dirty"], rep["jobs"][0]["plant_rt"]["flagged"]), (2, 3, 3))
        with self.assertRaisesRegex(ValueError, "count must be one of"):
            nr.validate_plan(plan_dict(jobs=[{"kind": "sweep", "grid": "configs/sweep/x.yaml", "rows": 1, "count": "night"}]))

    def test_other_grid_rows_and_suffixed_run_ids(self):
        rows = three_rows() + [make_row("20261123-230000-eeeeeeee", grid=OTHER),
                               make_row("20261123-230100-ffffffff-s0d1", extra="plant_rt=0.99")]
        rows[-1]["notes"] = rows[-1]["notes"].replace("loop_unix1=1795400009.960", "loop_unix1=1795400022.000")
        rep = nr.report(nr.validate_plan(plan_dict(rows=4)), rows, nr.grid_hashes(self.prereg), now=NOW)
        grid = rep["jobs"][0]
        self.assertEqual((grid["total"], grid["new"], grid["days"]["20261123"]), (4, 4, 3))
        self.assertEqual(grid["plant_rt"]["n"], 4)
        self.assertAlmostEqual(grid["plant_rt"]["min"], 0.99)       # the plant_rt note wins over the 22 s wall
        self.assertEqual(rep["generated"], "2026-11-24T07:00:00-08:00")
        self.assertEqual(rep["verdict"], "COMPLETE")
        json.dumps(rep)

    def test_grid_hashes_and_helpers(self):
        self.assertEqual(nr.grid_hashes(self.prereg), {"esc2_pilot_pi5": GRID, "pilot_laptop_cpu": OTHER})
        self.assertEqual(nr.grid_stem("configs/sweep/esc2_pilot_pi5.yaml"), "esc2_pilot_pi5")
        self.assertEqual(nr.night_days("2026-11-30"), ("20261130", "20261201"))
        self.assertEqual(nr.run_day("20261123-014802-4118833c"), "20261123")
        self.assertEqual(nr.run_day("20261116-133538-c1f6ca1d-s0.03_l0.003-circle-s0d1"), "20261116")
        self.assertIsNone(nr.run_day("not-a-run-id"))
        self.assertAlmostEqual(nr.plant_rt({"sweep_T_s": "10", "loop_unix0": "100.0", "loop_unix1": "120.0"}), 0.5)
        self.assertIsNone(nr.plant_rt({"sweep_T_s": "10", "loop_unix0": "100.0"}))
        self.assertEqual(nr.parse_notes("a; k=v; k2 = v2 "), {"k": "v", "k2": "v2"})

    def test_read_rows_rejects_a_foreign_header(self):
        p = self.dir / "bad.csv"
        p.write_text("run_id,kind\n1,episode\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "manifest header lacks"):
            nr.read_rows(p)


class TestLoadPlan(Fixture):
    def test_rejects_missing_jobs_and_bad_kind(self):
        plan = plan_dict()
        del plan["jobs"]
        with self.assertRaisesRegex(ValueError, r"missing keys \['jobs'\]"):
            nr.load_plan(self.write_plan(plan))
        plan = plan_dict()
        plan["jobs"][0]["kind"] = "pi5_episode"
        with self.assertRaisesRegex(ValueError, r"jobs\[0\]: kind must be one of"):
            nr.load_plan(self.write_plan(plan))

    def test_rejects_other_mistakes(self):
        cases = [("unknown keys", dict(expects={"clocks": "fixed"})),
                 ("device must be one of", dict(device="pi4")),
                 ("night must be a YYYY-MM-DD date", dict(night="23 Nov")),
                 ("plant_rt must be", dict(expect={"plant_rt": [1.05, 0.95]})),
                 ("cap_min must be a positive number", dict(cap_min=0)),
                 ("morning must be a list of strings", dict(morning="60 rows"))]
        for pattern, over in cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                nr.validate_plan(plan_dict(**over))
        bad_jobs = [("rows .* is required", {"kind": "episodes", "grid": "configs/sweep/x.yaml"}),
                    ("rows must be a non-negative integer", {"kind": "sweep", "grid": "configs/sweep/x.yaml", "rows": -1}),
                    ("grid \\(a laptop_pilot job needs one\\)", {"kind": "laptop_pilot", "rows": 60}),
                    ("command \\(a shell job needs one\\)", {"kind": "shell", "name": "x"}),
                    ("unknown keys \\['row'\\]", {"kind": "episodes", "grid": "configs/sweep/x.yaml", "row": 60})]
        for pattern, job in bad_jobs:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                nr.validate_plan(plan_dict(jobs=[job]))

    def test_accepts_unquoted_date_and_numeric_device(self):
        text = yaml.safe_dump(plan_dict(night="2026-11-23", device="5080", runs_on="5080"), sort_keys=False)
        text = text.replace("night: '2026-11-23'", "night: 2026-11-23").replace("device: '5080'", "device: 5080") \
                   .replace("runs_on: '5080'", "runs_on: 5080")
        p = self.dir / "2026-11-23-5080.yaml"
        p.write_text(text, encoding="utf-8")
        plan = nr.load_plan(p)
        self.assertEqual((plan["night"], plan["device"], plan["runs_on"]), ("2026-11-23", "5080", "5080"))
        self.assertEqual(plan["jobs"][1]["grid"], None)

    def test_args_empty_jobs_and_unchecked_clocks(self):
        plan = nr.validate_plan(plan_dict(jobs=[{"kind": "sweep", "grid": "configs/sweep/pilot_orin_gpu.yaml",
                                                 "threads": 4, "rows": 60, "args": "--plant-rt-min 0.95"}]))
        self.assertEqual(plan["jobs"][0]["args"], "--plant-rt-min 0.95")
        empty = nr.validate_plan(plan_dict(jobs=[]))
        self.assertEqual(empty["jobs"], [])
        rep = nr.report(empty, [], {}, now=NOW)
        self.assertEqual((rep["verdict"], rep["anomalies"]), ("COMPLETE WITH ANOMALIES", ["plan lists no jobs: nothing to check"]))
        self.assertIn("## Grid jobs", nr.render(nr.report(plan, [], {"pilot_orin_gpu": OTHER}, now=NOW)))
        unchecked = nr.validate_plan(plan_dict(expect={"clocks": "unknown", "plant_rt": [0.95, 1.05]}))
        rows = three_rows(extra="clocks=scaling")
        grid = nr.report(unchecked, rows, {"esc2_pilot_pi5": GRID}, now=NOW)["jobs"][0]
        self.assertEqual((grid["clocks"], grid["clocks_off"]), ({"scaling": 3}, 0))

    @needs("nights")
    def test_real_night_plans_load(self):
        files = sorted(NIGHTS.glob("*.yaml"))
        self.assertTrue(files, f"no plan files under {NIGHTS}")
        for f in files:
            with self.subTest(plan=f.name):
                plan = nr.load_plan(f)
                self.assertTrue(f.stem.startswith(plan["night"]), f"{f.name}: name does not start with its night")
                nr.render(nr.report(plan, [], {}, now=NOW))        # renders on an empty manifest too


if __name__ == "__main__":
    unittest.main()
