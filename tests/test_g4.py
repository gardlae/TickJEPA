"""L-28: the G4 gate (latmpc.analysis.g4) on synthetic manifests (fast, no torch) plus one smoke on manifest.csv."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from latmpc.analysis import g4
from latmpc.analysis import prereg as P
from latmpc.manifest import COLUMNS

HASH = {name: h for h, name in P.GRIDS.items()}
REFS, SEEDS, POLS = ("gp0", "gp1"), ("0", "1", "2"), ("fixed64", "fixed256")


def key(pol, ref, seed):
    return f"k{pol}{ref}{seed}"


def spec(name="pilot_orin_gpu", stage="v1 pilot"):
    exp = {key(p, r, s): ((("device", "orin"), ("policy", p)), (r, s)) for p in POLS for r in REFS for s in SEEDS}
    return g4.GridSpec(name, stage, HASH[name], len(exp), expected=exp, file_hash=HASH[name])


def row(pol, ref, seed, *, grid="pilot_orin_gpu", run=None, dirty="false", rmse=0.5, crashed=0, **kw):
    r = {k: "" for k in COLUMNS}
    r.update(run_id=run or f"20261119-0000{pol}{ref}{seed}", kind="episode", dirty=dirty, seed=seed,
             device="orin-nano", model="jepa_p2", policy=pol, clock="LIVE", ref_id=ref, S="64.0", U="10.0",
             B="640.0", miss_rate="0.1", rmse_pos=str(rmse), rmse_att="3.0", wall_s="12.0", git_commit="a" * 40,
             notes=(f"prereg=v1; sweep_key={key(pol, ref, seed)}; sweep_grid={HASH[grid]}; sweep_T_s=10; "
                    f"crashed={crashed}"), **{"lambda": "0.8"})
    r.update(kw)
    return r


def full(grid="pilot_orin_gpu"):
    return [row(p, r, s, grid=grid, rmse=0.5 + 0.01 * i) for i, (p, r, s) in
            enumerate((p, r, s) for p in POLS for r in REFS for s in SEEDS)]


class TestGrid(unittest.TestCase):
    def test_complete_grid_passes(self):
        res = g4.evaluate(full(), [spec()])
        self.assertEqual(res["verdict"], "PASS", res["reasons"])
        c = res["gated"][0]
        self.assertEqual((c["expected_keys"], c["present_keys"], c["missing"], c["extra"]), (12, 12, [], []))
        self.assertEqual(c["missing_pairs"], [])
        self.assertEqual(c["rows"]["n"], 12)

    def test_missing_key_fails(self):
        raw = full()[1:]
        res = g4.evaluate(raw, [spec()])
        self.assertEqual(res["verdict"], "FAIL")
        c = res["gated"][0]
        self.assertEqual(c["missing"], [key("fixed64", "gp0", "0")])
        self.assertEqual(c["missing_pairs"], [{"cell": {"device": "orin", "policy": "fixed64"},
                                                "missing": [["gp0", "0"]]}])
        self.assertIn("1 of 12 keys missing", res["reasons"][0])

    def test_dirty_row_excluded_and_reported(self):
        raw = full()
        raw[0]["dirty"] = "true"                                       # its key now has no clean row
        res = g4.evaluate(raw, [spec()])
        c = res["gated"][0]
        self.assertEqual(c["dirty"], [raw[0]["run_id"]])
        self.assertEqual(c["dirty_unexplained"], [raw[0]["run_id"]])
        self.assertEqual(c["present_keys"], 11)
        self.assertEqual(res["verdict"], "FAIL")
        # re-flown on a clean tree: the dirty row is explained, the grid complete
        raw.append(row("fixed64", "gp0", "0", run="20261120-000000-reflown"))
        res = g4.evaluate(raw, [spec()])
        self.assertEqual(res["verdict"], "PASS", res["reasons"])
        self.assertEqual(res["gated"][0]["dirty_unexplained"], [])
        self.assertEqual(len(res["gated"][0]["dirty"]), 1)

    def test_impossible_metrics_flagged(self):
        for field, val, why in (("rmse_pos", "nan", "rmse_pos=nan"), ("wall_s", "-1", "wall_s<0"),
                                ("miss_rate", "1.5", "miss_rate outside [0,1]"), ("lambda", "-0.1", "lambda<0"),
                                ("rmse_pos", "inf", "rmse_pos=inf"), ("wall_s", "", "wall_s missing")):
            raw = full()
            raw[3][field] = val
            res = g4.evaluate(raw, [spec()])
            self.assertEqual(res["verdict"], "FAIL", field)
            self.assertEqual(res["gated"][0]["impossible"], {raw[3]["run_id"]: [why]})
        self.assertEqual(g4.impossible(full()[0]), [])

    def test_duplicate_key_reported_not_failed(self):
        raw = full() + [row("fixed256", "gp1", "2", run="20261121-000000-dup")]
        res = g4.evaluate(raw, [spec()])
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual(res["gated"][0]["duplicates"],
                         {key("fixed256", "gp1", "2"): ["20261119-0000fixed256gp12", "20261121-000000-dup"]})

    def test_set_aside_not_counted(self):
        raw = full() + [row("fixed64", "gp0", "0", run="aside-1")]
        res = g4.evaluate(raw, [spec()], set_aside={"aside-1"})
        c = res["gated"][0]
        self.assertEqual((c["set_aside"], c["duplicates"]), (["aside-1"], {}))

    def test_extra_key_and_untagged_rows(self):
        raw = full()
        x = row("fixed512", "gp0", "0")                              # a key the grid file does not have
        untagged = row("fixed64", "gp0", "0", run="untagged")
        untagged["notes"] = untagged["notes"].replace("prereg=v1; ", "")   # not confirmatory: ignored
        res = g4.evaluate(raw + [x, untagged], [spec()])
        c = res["gated"][0]
        self.assertEqual(c["extra"], [key("fixed512", "gp0", "0")])
        self.assertEqual((c["rows"]["n"], c["present_keys"]), (13, 12))
        self.assertEqual(res["verdict"], "PASS")

    def test_sweep_counts_pilot_keys(self):
        s = spec("sweep_orin_gpu", "v1 sweep")
        s.pilot, s.pilot_hash = "pilot_orin_gpu", HASH["pilot_orin_gpu"]
        raw = full("pilot_orin_gpu")[:6] + full("sweep_orin_gpu")[6:]
        res = g4.evaluate([], [], [s])
        self.assertEqual(res["sweep"][0]["status"], "not run")
        self.assertEqual(res["sweep"][0]["reason"], g4.NOT_TRIGGERED)
        res = g4.evaluate(raw, [], [s])
        c = res["sweep"][0]
        self.assertEqual((c["status"], c["present_keys"], c["pilot_rows_counted"]), ("complete", 12, 6))
        self.assertEqual(res["verdict"], "PASS")                     # the sweep stage is not in the rule
        res = g4.evaluate(full("pilot_orin_gpu")[:6], [], [s])
        self.assertEqual(res["sweep"][0]["status"], "partial (pilot keys only)")
        self.assertEqual(res["sweep"][0]["cut_rule"], g4.CUT_RULE["sweep_orin_gpu"])

    def test_gated_grid_without_expected_keys_fails(self):
        for note in ("expected keys unavailable (trace missing)",
                     "expected keys unavailable (file missing: pilot_orin_gpu.yaml)"):
            s = spec()
            s.expected, s.note = None, note
            res = g4.evaluate(full(), [s])                           # a full row count does not rescue it
            self.assertEqual(res["verdict"], "FAIL", note)
            self.assertIn(note, res["reasons"][0])
            self.assertIn("fallback: 12 keys vs 12 jobs", res["gated"][0]["note"])
        res = g4.evaluate(full()[1:], [s])
        self.assertTrue(res["gated"][0]["missing_pairs"])

    def test_load_spec_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            s = g4.load_spec("pilot_orin_gpu", "v1 pilot", HASH["pilot_orin_gpu"], 60, prereg_dir=Path(d),
                             loader=lambda p: (_ for _ in ()).throw(FileNotFoundError(str(p))))
        self.assertEqual(s.note, "expected keys unavailable (file missing: pilot_orin_gpu.yaml)")
        self.assertEqual(g4.evaluate(full(), [s])["verdict"], "FAIL")

    def test_slow_plant_reported_not_failed(self):
        raw = full()
        for r in raw:
            r["wall_s"] = "10.0"                                      # real time: not slow
        raw[0]["notes"] += "; loop_unix0=100.0; loop_unix1=122.5"   # 2.25 wall s per simulated s (T 10 s)
        raw[1]["wall_s"] = "30.0"                                     # no loop_unix: wall_s / sweep_T_s = 3.0
        res = g4.evaluate(raw, [spec()])
        self.assertEqual(res["verdict"], "PASS")
        self.assertEqual([(x["wall_per_sim"], x["source"]) for x in res["gated"][0]["slow_plant"]],
                         [(2.25, "loop"), (3.0, "wall_s")])

    def test_load_spec_missing_trace_and_hash_mismatch(self):
        def boom(_):
            raise FileNotFoundError("clock.trace 'x.csv' not found")
        s = g4.load_spec("pilot_orin_gpu", "v1 pilot", HASH["pilot_orin_gpu"], 60, loader=boom)
        self.assertEqual((s.expected, s.note), (None, "expected keys unavailable (trace missing)"))
        job = SimpleNamespace(key="k1", ids=(("device", "d"), ("ref", "gp0"), ("seed", "0")))
        s = g4.load_spec("pilot_orin_gpu", "v1 pilot", HASH["pilot_orin_gpu"], 1,
                         loader=lambda _: SimpleNamespace(hash="000000000000", jobs=[job]))
        self.assertTrue(s.note.startswith("hash mismatch"))
        self.assertEqual(s.expected, {"k1": ((("device", "d"),), ("gp0", "0"))})
        raw = [row("fixed64", "gp0", "0")]
        raw[0]["notes"] = raw[0]["notes"].replace(key("fixed64", "gp0", "0"), "k1")
        self.assertEqual(g4.evaluate(raw, [s])["verdict"], "FAIL")

    def test_variance_flag(self):
        raw = full()
        for i, r in enumerate(raw[:6]):                              # fixed64: rmse 0.1 .. 3.1, CV > 0.5
            r["rmse_pos"] = str(0.1 + 0.6 * i)
        raw[6]["notes"] = raw[6]["notes"].replace("crashed=0", "crashed=1")
        raw[6]["rmse_pos"] = "5.0"                                    # crashed rows are left out of the CV
        v = g4.evaluate(raw, [spec()])["gated"][0]["variance"]
        self.assertTrue(v[0]["flag"])
        self.assertEqual(v[0]["cell"]["policy"], "fixed64")
        self.assertEqual([x["n"] for x in v if x["cell"]["policy"] == "fixed256"], [5])
        self.assertFalse([x for x in v if x["cell"]["policy"] == "fixed256"][0]["flag"])

    def test_markdown_renders(self):
        res = g4.evaluate(full()[1:], [spec()])
        meta = {"generated": "t", "git_commit": "c", "git_dirty": "false", "manifest": "m.csv", "manifest_rows": 11,
                "manifest_sha256": "s", "manifest_commit": "x"}
        md = g4.to_markdown(res, meta)
        self.assertIn("G4 = FAIL", md)
        self.assertIn("| 11: 20261119-0000fixed256gp00 .. 20261119-0000fixed64gp12 |", md)
        self.assertIn("`s`", md)


MANIFEST = Path(__file__).resolve().parents[1] / "manifest.csv"


@unittest.skipUnless(MANIFEST.exists(), "no manifest.csv")
class TestSmoke(unittest.TestCase):
    def test_real_manifest(self):
        from latmpc.analysis import sealed_any as SA
        raw = P.read_manifest(MANIFEST)
        gated, sweep = g4.default_specs()
        names = [s.name for s in gated]
        self.assertEqual(len(names), 9 + 9 + 9 + 4)
        self.assertNotIn("esc2_pilot_rtx5080", names)
        res = g4.evaluate(raw, gated, sweep, g4.exploratory_specs(), SA.outside_protocol_ids())
        self.assertIn(res["verdict"], ("PASS", "FAIL"))
        # the selector agrees with prereg.coverage's row counts on the v1 pilot stage
        cov = P.coverage(raw, "pilot")["grids"]
        for c in res["gated"]:
            if c["name"] in cov:
                self.assertEqual(c["rows"]["n"], cov[c["name"]]["rows"], c["name"])
        with tempfile.TemporaryDirectory() as d:
            md = g4.to_markdown(res, {"generated": "t", "git_commit": "c", "git_dirty": "x", "manifest": "m",
                                      "manifest_rows": len(raw), "manifest_sha256": "s", "manifest_commit": "x"})
            (Path(d) / "g4.md").write_text(md)
            self.assertIn("## v1 sweep stage", md)
            self.assertIn("never-cut list", md)
            self.assertNotIn("L-15 not triggered", md)


if __name__ == "__main__":
    unittest.main()
