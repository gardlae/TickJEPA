"""L-07a: train --seed/--ckpt round trip, the generated open-loop report, paper generators.

Everything lives in a temp dir with a temp manifest; nothing touches manifest.csv or runs/.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

from latmpc import manifest as mf
from latmpc.analysis import openloop as ol
from latmpc.analysis import paper
from latmpc.config import config_hash, load_yaml
from latmpc.data.gen import DataGenConfig, generate
from latmpc.eval import main as eval_main
from latmpc.train import TrainConfig, apply_overrides
from latmpc.train import main as train_main

EXP = Path(__file__).resolve().parents[1]
SLOW = os.environ.get("LATMPC_SLOW") == "1"
PAPER_TOOLS = EXP.parents[1] / "paper" / "tools"


def _notes(row):
    return dict(kv.split("=", 1) for kv in row["notes"].split("; ") if "=" in kv)


class TestSeedCkptRoundTrip(unittest.TestCase):
    def test_round_trip_and_report(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            man = d / "manifest.csv"
            h5 = generate(DataGenConfig(name="t", n_episodes=10, episode_s=4.5, p_mppi=0.0),
                          d / "data.h5", manifest_path=man)
            cfg = d / "train.yaml"
            cfg.write_text("name: t\nbatch: 64\nsteps: 12\nwarmup: 2\ntotal: 12\n", encoding="utf-8")
            ck = d / "sub" / "pred-s3.pt"
            args = ["--config", str(cfg), "--data", str(h5), "--model", "pred", "--seed", "3",
                    "--ckpt", str(ck), "--manifest", str(man)]
            train_main(args)
            self.assertTrue(ck.exists())                      # exactly this path
            with self.assertRaises(FileExistsError):
                train_main(args)                              # refuses to overwrite
            trows = [r for r in mf.read_manifest(man) if r["kind"] == "train"]
            self.assertEqual({r["seed"] for r in trows[:1]}, {"3"})
            self.assertEqual(_notes(trows[0])["ckpt"], str(ck))
            base = load_yaml(cfg, TrainConfig)
            self.assertEqual(trows[0]["config_hash"], config_hash(apply_overrides(base, "pred", None, 3)))
            self.assertNotEqual(trows[0]["config_hash"], config_hash(apply_overrides(base, "pred", None, 0)))
            if SLOW:
                train_main(args + ["--force"])                # overwrite only when forced
                # no flags: old behaviour (seed from config, default name)
                train_main(["--config", str(cfg), "--data", str(h5), "--model", "pred",
                            "--manifest", str(man), "--out", str(d / "o")])
                self.assertEqual(mf.read_manifest(man)[-1]["seed"], "0")
            # eval row names the checkpoint; the report picks it up and takes the train row's seed
            eval_main(["--ckpt", str(ck), "--data", str(h5), "--K", "60", "--max-windows", "16",
                       "--seed", "3", "--manifest", str(man), "--out", str(d / "ev")])
            out = d / "res" / "openloop.md"
            self.assertEqual(ol.main(["--manifest", str(man), "--out", str(out)]), 0)
            txt = out.read_text()
            self.assertIn("## pred", txt)
            self.assertIn("Cannot compare: no eval rows for jepa", txt)
            erow = [r for r in mf.read_manifest(man) if r["kind"] == "eval"][0]
            self.assertIn(erow["run_id"], txt)


def _synth(d: Path, man: Path, model: str, seed: int, pos60: float, att60: float, ckpt: str = "x.pt",
           split: str = "test", n_windows: int = 100, data: str = "d.h5", rid: str = ""):
    """One synthetic eval JSON + manifest row; curves are linear in k so values are predictable.
    ``rid`` fixes the run ID (the latest-run rule orders by it; generated IDs within one second
    are ordered by their random suffix)."""
    rid = rid or mf.new_run_id()
    ks = range(1, 61)
    curves = {"pos_rmse": [pos60 * k / 60 for k in ks], "att_rms_deg": [att60 * k / 60 for k in ks],
              "CR": [1.0 + k / 60 for k in ks], "ER": [0.01 * k for k in ks]}
    p = d / f"{model}-{seed}-{rid}.json"
    p.write_text(json.dumps({"run_id": rid, "model": model, "train_run_id": "",
                             "n_windows": n_windows, "config": {"ckpt": ckpt, "data": data, "split": split},
                             "curves": curves}), encoding="utf-8")
    mf.append_row({"run_id": rid, "kind": "eval", "seed": seed, "model": model, "U": 60,
                   "rmse_pos": pos60, "rmse_att": att60,
                   "notes": f"K=60; results={p}; rmse_att in degrees"}, man)
    return rid


class TestReportAndPaper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.man = d / "m.csv"
        cls.ids = {}
        # jepa seeds 0,1,2; pred seeds 0,1 only (seed 2 missing). seed 1: jepa worse in attitude.
        for m, s, p, a in [("jepa", 0, 1.0, 2.0), ("jepa", 1, 1.2, 4.0), ("jepa", 2, 1.1, 3.0),
                           ("pred", 0, 2.0, 3.0), ("pred", 1, 1.5, 3.5)]:
            cls.ids[(m, s)] = _synth(d, cls.man, m, s, p, a)
        cls.ids[("jepa", "preview")] = _synth(d, cls.man, "jepa", 9, 99.0, 99.0, ckpt="runs/g1cpu-jepa-s9.pt")
        cls.rows = [r for r in mf.read_manifest(cls.man) if r["kind"] == "eval"]
        cls.d = d

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_aggregation_and_evidence(self):
        entries, warns = ol.load_entries(self.rows, exclude_preview=True)
        models = ol.by_model(entries)
        self.assertEqual(list(models), ["jepa", "pred"])
        m, s, n, runs = ol.stat_at(models["jepa"], "pos_rmse", 60)
        self.assertAlmostEqual(m, 1.1)
        self.assertAlmostEqual(s, 0.1)
        self.assertEqual(n, 3)
        self.assertEqual(set(runs), {self.ids[("jepa", i)] for i in range(3)})
        self.assertAlmostEqual(ol.stat_at(models["jepa"], "pos_rmse", 5)[0], 1.1 * 5 / 60)
        ev = ol.g1_evidence(models)
        per = {r["seed"]: r for r in ev["per_seed"]}
        self.assertTrue(per["0"]["both_lower"])
        self.assertTrue(per["1"]["pos_lower"] and not per["1"]["att_lower"] and not per["1"]["both_lower"])
        self.assertIn("missing", per["2"])                  # pred seed 2 absent: not invented
        self.assertFalse(ev["mean"]["same_seeds"])
        self.assertTrue(ev["mean"]["both_lower"])           # jepa 3.0 deg vs pred 3.25; 1.1 vs 1.75 m

    def test_report_text(self):
        entries, warns = ol.load_entries(self.rows, exclude_preview=True)
        txt = ol.render(entries, warns, manifest="m.csv", data_run=None, ckpt_contains=None)
        for k, rid in self.ids.items():
            self.assertEqual(rid in txt, k[1] != "preview")
        self.assertIn("not paired (missing pred)", txt)
        self.assertIn("seed sets differ", txt)
        self.assertIn("1.1 +- 0.1", txt)
        self.assertIn("pred_phys, nominal", txt)            # absent models named
        self.assertIn("no pass/fail is stated", txt)
        # ckpt filter separates the preview run
        e2, _ = ol.load_entries(self.rows, ckpt_contains="g1cpu")
        self.assertEqual([e.run_id for e in e2], [self.ids[("jepa", "preview")]])
        # no eval rows at all: explicit, no crash
        none = ol.render([], [], manifest="m.csv", data_run=None, ckpt_contains=None)
        self.assertIn("No usable", none)
        self.assertIn("Cannot compare", none)

    def test_g1_margin_terms(self):
        """L-22's margin: seed range = max - min at k = 60, gap = pred mean - jepa mean, and whether
        the gap exceeds the larger range; facts only, with the pointer to L-22 (not 'a session')."""
        entries, warns = ol.load_entries(self.rows, exclude_preview=True)
        ev = ol.g1_evidence(ol.by_model(entries))
        pos, att = ev["margin"]["pos"], ev["margin"]["att"]
        # pos: jepa 1.0/1.2/1.1 (range 0.2, mean 1.1); pred 2.0/1.5 (range 0.5, mean 1.75)
        for key, want in (("range_jepa", 0.2), ("range_pred", 0.5), ("gap", 0.65), ("larger_range", 0.5)):
            self.assertAlmostEqual(pos[key], want, msg=key)
        self.assertEqual((pos["n_jepa"], pos["n_pred"], pos["gap_exceeds"]), (3, 2, True))
        # att: jepa 2/4/3 (range 2, mean 3); pred 3.0/3.5 (range 0.5, mean 3.25): lower, but not by > 2
        for key, want in (("range_jepa", 2.0), ("range_pred", 0.5), ("gap", 0.25), ("larger_range", 2.0)):
            self.assertAlmostEqual(att[key], want, msg=key)
        self.assertFalse(att["gap_exceeds"])
        txt = ol.render(entries, warns, manifest="m.csv", data_run=None, ckpt_contains=None)
        self.assertIn("pos: seed range jepa 0.2 m (n=3), pred 0.5 m (n=2); gap 0.65 m; "
                      "gap exceeds the larger range (0.5 m): **yes**", txt)
        self.assertIn("att: seed range jepa 2 deg (n=3), pred 0.5 deg (n=2); gap 0.25 deg; "
                      "gap exceeds the larger range (2 deg): **no**", txt)
        self.assertIn("G1 is judged by L-22 (`latmpc/analysis/gates.py`, D-033)", txt)
        self.assertNotIn("judged in a session", txt)
        self.assertNotIn("judged in a session", ol.__doc__)
        for word in ("PASS", "FAIL", "passes", "fails", "verdict"):
            self.assertNotIn(word, txt)

    def test_g1_margin_edge_cases(self):
        def e(model, seed, pos, att, curves=None):
            c = {"pos_rmse": [pos], "att_rms_deg": [att]} if curves is None else curves
            return ol.Entry(model, str(seed), f"{model}-{seed}", "", "x.pt", "d.h5", 1, c, "test")
        # one seed each: ranges are 0; a negative gap (jepa worse) never exceeds
        g = ol.g1_margin([e("jepa", 0, 2.0, 1.0)], [e("pred", 0, 1.0, 1.5)], k=1)
        self.assertEqual((g["pos"]["range_jepa"], g["pos"]["range_pred"], g["pos"]["n_jepa"]), (0.0, 0.0, 1))
        self.assertAlmostEqual(g["pos"]["gap"], -1.0)
        self.assertFalse(g["pos"]["gap_exceeds"])
        self.assertTrue(g["att"]["gap_exceeds"])                    # 0.5 > max(0, 0)
        # a metric missing for one model: not computable (None), never filled
        g = ol.g1_margin([e("jepa", 0, 0, 0, curves={"pos_rmse": [1.0]})], [e("pred", 0, 2.0, 2.0)], k=1)
        self.assertIsNone(g["att"])
        self.assertTrue(g["pos"]["gap_exceeds"])
        txt = ol.render([e("jepa", 0, 0, 0, curves={"pos_rmse": [1.0] * 60}),
                         e("pred", 0, 0, 0, curves={"pos_rmse": [2.0] * 60})], [],
                        manifest="m.csv", data_run=None, ckpt_contains=None)
        self.assertIn("  - att: not computable", txt)
        # a gap exactly equal to the larger range does not exceed it: L-22 asks for lower "by more
        # than the larger seed range" (WORKPLAN). jepa 1.0/2.0 (range 1, mean 1.5), pred 2.5/2.5
        # (range 0, mean 2.5): gap 1.0 == larger range 1.0, exact in binary floating point.
        flat = lambda v: {"pos_rmse": [v] * 60, "att_rms_deg": [v] * 60}
        tie = [e("jepa", 0, 0, 0, flat(1.0)), e("jepa", 1, 0, 0, flat(2.0)),
               e("pred", 0, 0, 0, flat(2.5)), e("pred", 1, 0, 0, flat(2.5))]
        g = ol.g1_margin(tie[:2], tie[2:], k=60)
        self.assertEqual((g["pos"]["gap"], g["pos"]["larger_range"], g["pos"]["gap_exceeds"]), (1.0, 1.0, False))
        txt = ol.render(tie, [], manifest="m.csv", data_run=None, ckpt_contains=None)
        self.assertIn("pos: seed range jepa 1 m (n=2), pred 0 m (n=2); gap 1 m; "
                      "gap exceeds the larger range (1 m): **no**.", txt)

    def test_nominal_passes_ckpt_filter_and_coverage(self):
        """(a) the nominal eval passes --ckpt-contains when its split and data match a kept eval;
        (b) Coverage names every eval each filter dropped, per model, with run IDs; 'absent' only
        for models with no eval rows at all."""
        d = self.d
        man = d / "m4.csv"
        ids = {"cpu0": _synth(d, man, "pred", 0, 1.0, 1.0, ckpt="runs/train/g1cpu-pred-s0.pt"),
               "gpu1": _synth(d, man, "pred", 1, 1.0, 1.0, ckpt="runs/train/g1-pred-s1.pt"),
               "train": _synth(d, man, "pred", 2, 1.0, 1.0, ckpt="runs/train/g1cpu-pred-s2.pt", split="train"),
               "nom": _synth(d, man, "nominal", 0, 9.0, 9.0, ckpt="nominal"),
               "nom_other": _synth(d, man, "nominal", 0, 9.0, 9.0, ckpt="nominal", data="other.h5"),
               "nom_train": _synth(d, man, "nominal", 0, 9.0, 9.0, ckpt="nominal", split="train"),
               "pp_train": _synth(d, man, "pred_phys", 0, 1.0, 1.0, ckpt="runs/train/g1cpu-pred_phys-s0.pt",
                                  split="train")}
        gone = mf.new_run_id()                                       # results JSON never written
        mf.append_row({"run_id": gone, "kind": "eval", "seed": 0, "model": "jepa",
                       "notes": f"K=60; results={d / 'never.json'}"}, man)
        bad = mf.new_run_id()                                        # results JSON not parseable
        (d / "corrupt.json").write_text("{not json", encoding="utf-8")
        mf.append_row({"run_id": bad, "kind": "eval", "seed": 1, "model": "jepa",
                       "notes": f"K=60; results={d / 'corrupt.json'}"}, man)
        rows = mf.read_manifest(man)
        entries, warns, dropped = ol.select_entries(rows, manifest_rows=rows, ckpt_contains="g1cpu-")
        self.assertEqual(sorted(e.run_id for e in entries), sorted([ids["cpu0"], ids["nom"]]))
        why = {x.run_id: (x.model, x.by, x.detail) for x in dropped}
        self.assertEqual(why[ids["gpu1"]], ("pred", "--ckpt-contains g1cpu-", ""))
        self.assertEqual(why[ids["train"]], ("pred", "--split test", ""))
        self.assertEqual(why[ids["nom_other"]],
                         ("nominal", "--ckpt-contains g1cpu-", "its split and data match no kept eval"))
        self.assertEqual(why[ids["nom_train"]], ("nominal", "--split test", ""))
        self.assertEqual(why[ids["pp_train"]], ("pred_phys", "--split test", ""))
        self.assertEqual(why[gone], ("jepa", "a missing results JSON", ""))
        self.assertEqual(why[bad], ("jepa", "an unreadable results JSON", ""))
        self.assertEqual(len(dropped), 7)
        # the legacy two-value API still drops the same rows
        self.assertEqual([e.run_id for e in ol.load_entries(rows, ckpt_contains="g1cpu-")[0]],
                         [e.run_id for e in entries])
        # the nominal reference needs a kept eval to match: alone it is dropped, with the reason
        alone = [r for r in rows if r["run_id"] in (ids["nom"], ids["gpu1"])]
        e2, _, d2 = ol.select_entries(alone, ckpt_contains="g1cpu-")
        self.assertEqual(e2, [])
        self.assertIn(ol.Dropped("nominal", ids["nom"], "--ckpt-contains g1cpu-",
                                 "its split and data match no kept eval"), d2)
        # --data-run applies to the nominal eval like any other
        drows = rows + [{"run_id": "D1", "kind": "data", "trace_path": "d.h5"}]
        e3, _, d3 = ol.select_entries(rows, manifest_rows=drows, data_run="D1", ckpt_contains="g1cpu-")
        self.assertIn(ids["nom"], {e.run_id for e in e3})
        self.assertIn(ol.Dropped("nominal", ids["nom_other"], "--data-run D1"), d3)
        # the report text
        txt = ol.render(entries, warns, manifest="m4.csv", data_run=None, ckpt_contains="g1cpu-",
                        dropped=dropped)
        self.assertIn("## nominal", txt)
        cov = txt.split("## Coverage", 1)[1]
        self.assertIn("- models present: pred, nominal; models absent (no eval rows at all): none.", cov)
        self.assertIn(f"pred: 1 eval excluded by --ckpt-contains g1cpu- ({ids['gpu1']})", cov)
        self.assertIn(f"pred: 1 eval excluded by --split test ({ids['train']})", cov)
        self.assertIn(f"pred_phys: 1 eval excluded by --split test ({ids['pp_train']})", cov)
        self.assertIn(f"nominal: 1 eval excluded by --split test ({ids['nom_train']})", cov)
        self.assertIn(f"nominal: 1 eval excluded by --ckpt-contains g1cpu- ({ids['nom_other']}); "
                      "its split and data match no kept eval", cov)
        self.assertIn(f"jepa: 1 eval excluded by a missing results JSON ({gone})", cov)
        self.assertIn(f"jepa: 1 eval excluded by an unreadable results JSON ({bad})", cov)
        # two dropped by one filter: one line, plural, sorted run IDs
        two = [ol.Dropped("pred", "b", "--split test"), ol.Dropped("pred", "a", "--split test")]
        self.assertEqual(ol._dropped_lines(two), ["pred: 2 evals excluded by --split test (a, b)."])
        # the CLI passes the dropped list through
        out = d / "res" / "openloop_m4.md"
        self.assertEqual(ol.main(["--manifest", str(man), "--ckpt-contains", "g1cpu-", "--out", str(out)]), 0)
        cli = out.read_text()
        self.assertIn("## nominal", cli)
        self.assertIn(f"pred: 1 eval excluded by --ckpt-contains g1cpu- ({ids['gpu1']})", cli)
        # absent: only models without any eval row
        e4, w4, d4 = ol.select_entries([r for r in rows if r["run_id"] == ids["cpu0"]])
        txt4 = ol.render(e4, w4, manifest="x", data_run=None, ckpt_contains=None, dropped=d4)
        self.assertIn("models absent (no eval rows at all): jepa, pred_phys, nominal.", txt4)

    def test_nominal_match_rules(self):
        """The nominal match under --ckpt-contains: the split must be equal even with split=None;
        it is made against the evals left after the latest-run rule; a nominal eval matched by
        file name only, or on another window count, is kept with a warning that names it."""
        d = self.d
        man = d / "m5.csv"
        ck = "runs/train/g1cpu-pred-s0.pt"
        _synth(d, man, "pred", 0, 1.0, 1.0, ckpt=ck, data="old.h5", rid="20261101-000000-0000000a")
        new = _synth(d, man, "pred", 0, 1.0, 1.0, ckpt=ck, rid="20261101-000001-0000000b")   # latest
        ids = {"val": _synth(d, man, "nominal", 0, 9.0, 9.0, ckpt="nominal", split="val"),
               "old": _synth(d, man, "nominal", 1, 9.0, 9.0, ckpt="nominal", data="old.h5"),
               "far": _synth(d, man, "nominal", 2, 9.0, 9.0, ckpt="nominal", data="/elsewhere/dir/d.h5"),
               "w7": _synth(d, man, "nominal", 3, 9.0, 9.0, ckpt="nominal", n_windows=7),
               "same": _synth(d, man, "nominal", 4, 9.0, 9.0, ckpt="nominal")}
        rows = mf.read_manifest(man)
        entries, warns, dropped = ol.select_entries(rows, ckpt_contains="g1cpu-", split=None)
        self.assertEqual(sorted(e.run_id for e in entries), sorted([new, ids["far"], ids["w7"], ids["same"]]))
        no_match = ("--ckpt-contains g1cpu-", "its split and data match no kept eval")
        self.assertEqual({x.run_id: (x.by, x.detail) for x in dropped},
                         {ids["val"]: no_match, ids["old"]: no_match})    # val split; only a superseded eval
        nominal_warns = [w for w in warns if w.startswith("nominal reference")]
        self.assertEqual(len(nominal_warns), 2)
        for key in ("far", "w7"):
            self.assertTrue(any(f"eval {ids[key]} has (split, data, n_windows)" in w for w in nominal_warns), key)
        self.assertFalse(any(ids["same"] in w for w in warns))
        self.assertTrue(any("superseded by " + new in w for w in warns))

    def test_preview_filter_is_recorded(self):
        entries, _, dropped = ol.select_entries(self.rows, exclude_preview=True)
        rid = self.ids[("jepa", "preview")]
        self.assertNotIn(rid, {e.run_id for e in entries})
        self.assertEqual(dropped, [ol.Dropped("jepa", rid, "the preview filter")])
        self.assertEqual(ol._dropped_lines(dropped), [f"jepa: 1 eval excluded by the preview filter ({rid})."])

    def test_split_filter_and_mismatch_warning(self):
        d = self.d
        man = d / "m2.csv"
        rid_tr = _synth(d, man, "pred", 6, 0.1, 0.1, split="train")
        rid_te = _synth(d, man, "pred", 5, 0.2, 0.2)
        _synth(d, man, "jepa", 5, 0.3, 0.3, n_windows=50)
        rows = [r for r in mf.read_manifest(man) if r["kind"] == "eval"]
        entries, warns = ol.load_entries(rows)
        self.assertNotIn(rid_tr, {e.run_id for e in entries})
        self.assertIn(rid_te, {e.run_id for e in entries})
        self.assertTrue(any("differ in (split, data, n_windows)" in w for w in warns))
        txt = ol.render(entries, warns, manifest="m2.csv", data_run=None, ckpt_contains=None)
        self.assertIn("split `test`", txt)
        self.assertIn("data `d.h5`", txt)
        allr, _ = ol.load_entries(rows, split=None)
        self.assertIn(rid_tr, {e.run_id for e in allr})
        self.assertEqual(len(paper._openloop_models(rows, "x")[1]["pred"]), 1)   # train row dropped
        with self.assertRaises(ValueError):
            paper._openloop_models([r for r in rows if r["run_id"] == rid_tr], "x")

    @unittest.skipUnless((PAPER_TOOLS / "gen_results.py").is_file()
                         and (PAPER_TOOLS.parent / "results-registry.yaml").is_file(),
                         f"paper tools absent (outside the research repository): {PAPER_TOOLS}")
    def test_registry_entry_resolves(self):
        import sys
        import yaml
        tools = PAPER_TOOLS
        sys.path.insert(0, str(tools))
        try:
            import gen_results
        finally:
            sys.path.remove(str(tools))
        reg = yaml.safe_load((tools.parent / "results-registry.yaml").read_text())["results"]
        self.assertNotIn("openloop_gru_pos_k60", reg)
        e = reg["openloop_pred_pos_k60"]
        sel = gen_results.filter_rows(self.rows, e["query"])
        self.assertEqual({r["model"] for r in sel}, {"pred"})
        self.assertEqual(len(sel), 2)
        mod, fn = e["generator"].split(":")
        import importlib
        v, runs = getattr(importlib.import_module(mod), fn)(sel, "openloop_pred_pos_k60")
        self.assertIn("1.75", v)
        self.assertEqual(len(runs), 2)

    def test_openloop_table_no_data_raises(self):
        # curves too short for k = 60: every cell is empty
        d = self.d
        man = d / "m3.csv"
        rid = mf.new_run_id()
        p = d / f"short-{rid}.json"
        p.write_text(json.dumps({"run_id": rid, "model": "pred", "n_windows": 1,
                                 "config": {"ckpt": "x.pt", "data": "d.h5", "split": "test"},
                                 "curves": {"pos_rmse": [1.0]}}), encoding="utf-8")
        mf.append_row({"run_id": rid, "kind": "eval", "seed": 0, "model": "pred", "U": 60,
                       "notes": f"K=60; results={p}"}, man)
        short = [r for r in mf.read_manifest(man) if r["kind"] == "eval"]
        with self.assertRaises(ValueError):
            paper.openloop_table(short, "tab_openloop", d / "gen" / "empty.tex")

    def test_paper_generators(self):
        tex = self.d / "gen" / "tab_openloop.tex"
        runs = paper.openloop_table(self.rows, "tab_openloop", tex)
        self.assertNotIn(self.ids[("jepa", "preview")], runs)      # preview excluded
        self.assertEqual(set(runs), {v for k, v in self.ids.items() if k[1] != "preview"})
        s = tex.read_text()
        self.assertEqual(s.count("\\begin{tabular}"), s.count("\\end{tabular}"))
        for cmd in ("\\toprule", "\\midrule", "\\bottomrule"):
            self.assertIn(cmd, s)
        self.assertEqual(s.count("$") % 2, 0)
        self.assertIn("\\texttt{jepa}", s)
        v, runs = paper.openloop_pos_k60([r for r in self.rows if r["model"] == "pred"], "openloop_pred_pos_k60")
        self.assertEqual(set(runs), {self.ids[("pred", 0)], self.ids[("pred", 1)]})
        self.assertIn("1.75", v)
        with self.assertRaises(ValueError):                         # two models: wrong query
            paper.openloop_pos_k60(self.rows, "x")


class TestConfigs(unittest.TestCase):
    def test_g1_configs_load(self):
        g = load_yaml(EXP / "configs" / "train_g1_gpu.yaml", TrainConfig)
        c = load_yaml(EXP / "configs" / "train_g1_cpu.yaml", TrainConfig)
        for cfg in (g, c):
            cfg.validate()
        self.assertEqual((g.batch, g.steps, g.total, g.warmup, g.device), (2048, 20000, 20000, 4000, "cuda"))
        self.assertEqual((g.peak_lr, g.final_lr, g.weight_decay, g.clip), (5e-3, 1e-4, 1e-5, 0.5))
        self.assertEqual((c.batch, c.device), (512, "cpu"))
        self.assertAlmostEqual(c.lam_sig * c.batch, g.lam_sig * g.batch)   # DESIGN 3.3 lambda*B rule (D-035)
        self.assertLessEqual(c.steps * 0.5 + c.prober_steps * 0.5, 45 * 60)


if __name__ == "__main__":
    unittest.main()
