"""L-42b (D-056 a): the paper's open-loop numbers cite one training recipe.

* Synthetic eval rows of three recipes for the same (model, seed) keys -- the 5080 full recipe
  (``g1gpu-``, the paper's source), the CPU recipe (``g1long-``, later run IDs so the latest-run rule would
  prefer them) and the CPU preview (``g1cpu-``) -- plus the checkpoint-free ``nominal`` / ``nominal_mhat``:
  every open-loop generator's value and run IDs come from g1gpu (and checkpoint-free) rows only, and
  ``tab_openloop`` labels the excluded g1long evals. Planted values, not results.
* ``openloop --ckpt-contains g1long-`` keeps the ``nominal_mhat`` eval (NO_CKPT_MODELS), as it keeps nominal.
* Against the tracked manifest (and its tracked results JSONs), every ``openloop_*`` registry entry and
  ``tab_openloop`` cite g1gpu or checkpoint-free evals only; every tracked eval checkpoint names a G1 recipe
  or is checkpoint-free (paper.py's [assume] on unnamed checkpoints never applies to tracked rows).
"""

import json
import re
import tempfile
import unittest
from pathlib import Path

from latmpc import manifest as mf
from latmpc.analysis import openloop as ol
from latmpc.analysis import paper

EXP = Path(__file__).resolve().parents[1]
REGISTRY = EXP.parents[1] / "paper" / "results-registry.yaml"
TRACKED = EXP / "manifest.csv"

# (recipe, model, seed, pos RMSE at k = 60); recipe "" = checkpoint-free (config.ckpt = model)
PLANT = [("g1gpu", "jepa_p2", 0, 1.0), ("g1gpu", "jepa_p2", 1, 1.2), ("g1gpu", "jepa_p4", 0, 0.8),
         ("g1gpu", "pred", 0, 2.0),
         ("g1long", "jepa_p2", 0, 50.0), ("g1long", "jepa_p2", 1, 51.0), ("g1long", "jepa_p4", 0, 52.0),
         ("g1long", "jepa_p4", 1, 53.0), ("g1long", "pred", 0, 54.0),
         ("g1cpu", "jepa_p2", 0, 90.0), ("g1cpu", "pred", 0, 91.0),
         ("", "nominal", 0, 3.0), ("", "nominal_mhat", 0, 2.5)]


def _plant(d: Path) -> tuple[list[dict], dict]:
    man = d / "m.csv"
    ids = {}
    order = {"g1gpu": 1, "": 2, "g1long": 3, "g1cpu": 4}        # g1long after g1gpu: latest-run would pick it
    for i, (rec, m, s, pos) in enumerate(PLANT):
        rid = f"2026111{order[rec]}-0000{i:02d}-{rec or 'nockpt'}{m}{s}".replace("_", "")
        ks = range(1, 61)
        p = d / f"{rid}.json"
        ckpt = f"weights/ckpt/{rec}-{m}-s{s}.pt" if rec else m
        p.write_text(json.dumps({"run_id": rid, "model": m, "train_run_id": "", "n_windows": 100,
                                 "config": {"ckpt": ckpt, "data": "d.h5", "split": "test"},
                                 "curves": {"pos_rmse": [pos * k / 60 for k in ks],
                                            "att_rms_deg": [3.0 * k / 60 for k in ks],
                                            "CR": [1 + k / 60 for k in ks], "ER": [0.01 * k for k in ks]}}),
                     encoding="utf-8")
        mf.append_row({"run_id": rid, "kind": "eval", "seed": s, "model": m, "U": 60, "rmse_pos": pos,
                       "rmse_att": 3.0, "notes": f"K=60; results={p}; rmse_att in degrees"}, man)
        ids[(rec, m, s)] = rid
    return [r for r in mf.read_manifest(man) if r["kind"] == "eval"], ids


class TestRecipeFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.rows, cls.ids = _plant(cls.d)
        cls.allowed = {v for (rec, _m, _s), v in cls.ids.items() if rec in ("g1gpu", "")}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _model(self, m):
        return [r for r in self.rows if r["model"] == m]

    def test_constant(self):
        self.assertEqual(paper.OPENLOOP_RECIPE, "g1gpu-")
        self.assertEqual(ol.NO_CKPT_MODELS, ("nominal", "nominal_mhat"))

    def test_pos_k60_g1gpu_only(self):
        for m, want_v, want in (("jepa_p2", "$1.1 \\pm 0.14$", {("g1gpu", "jepa_p2", 0), ("g1gpu", "jepa_p2", 1)}),
                                ("jepa_p4", "0.8", {("g1gpu", "jepa_p4", 0)}),
                                ("pred", "2", {("g1gpu", "pred", 0)}),
                                ("nominal_mhat", "2.5", {("", "nominal_mhat", 0)})):
            v, runs = paper.openloop_pos_k60(self._model(m), f"openloop_{m}_pos_k60")
            self.assertEqual(v, want_v, m)
            self.assertEqual(set(runs), {self.ids[k] for k in want}, m)

    def test_other_recipe_alone_raises(self):
        only_long = [r for r in self._model("jepa_p4") if r["run_id"] == self.ids[("g1long", "jepa_p4", 1)]]
        with self.assertRaises(ValueError):
            paper.openloop_pos_k60(only_long, "openloop_jepa_p4_pos_k60")

    def test_table_g1gpu_only_and_labelled(self):
        tex = self.d / "gen" / "tab_openloop.tex"
        runs = paper.openloop_table(self.rows, "tab_openloop", tex)
        self.assertEqual(set(runs), self.allowed)
        s = tex.read_text()
        self.assertNotRegex(s, r"\$(5[0-4]|9[01])\b")         # no g1long / g1cpu value in a cell
        self.assertIn("\\texttt{jepa\\_p2} & 2 &", s)
        self.assertIn("\\texttt{nominal\\_mhat} & 1 &", s)
        self.assertIn("5080 full recipe (\\texttt{g1gpu})", s)
        self.assertIn("5 evals of other recipes (\\texttt{g1long}) excluded", s)   # g1cpu preview not counted
        self.assertIn("G1 evidence, not tabulated", s)
        self.assertEqual(s.count("$") % 2, 0)
        self.assertEqual(s.count("\\begin{tabular}"), s.count("\\end{tabular}"))

    def test_ckpt_contains_keeps_no_ckpt_models(self):
        entries, _w, dropped = ol.select_entries(self.rows, ckpt_contains="g1long-")
        got = {(e.model, e.run_id) for e in entries}
        self.assertIn(("nominal_mhat", self.ids[("", "nominal_mhat", 0)]), got)
        self.assertIn(("nominal", self.ids[("", "nominal", 0)]), got)
        self.assertFalse({self.ids[k] for k in self.ids if k[0] in ("g1gpu", "g1cpu")} & {r for _, r in got})
        # alone (no kept eval to match), nominal_mhat is dropped like nominal, with the reason
        alone = [r for r in self.rows if r["model"] == "nominal_mhat"]
        e2, _w, d2 = ol.select_entries(alone, ckpt_contains="g1long-")
        self.assertEqual(e2, [])
        self.assertEqual([x.by for x in d2], ["--ckpt-contains g1long-"])

    def test_cli_ckpt_contains_keeps_nominal_mhat(self):
        out = self.d / "rep" / "openloop.md"
        self.assertEqual(ol.main(["--manifest", str(self.d / "m.csv"), "--ckpt-contains", "g1long-",
                                  "--out", str(out)]), 0)
        txt = out.read_text()
        self.assertIn("nominal_mhat", txt)
        self.assertIn(self.ids[("", "nominal_mhat", 0)], txt)


def _select(rows, query):
    """gen_results.filter_rows: ';'-joined column=value conditions, '|' between alternative values."""
    conds = [(k.strip(), {a.strip() for a in v.split("|")})
             for k, v in (c.split("=", 1) for c in query.split(";") if c.strip())]
    return [r for r in rows if all(r.get(k) in vs for k, vs in conds)]


@unittest.skipUnless(REGISTRY.is_file() and TRACKED.is_file(), "needs paper/ and the tracked manifest")
class TestTrackedManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import yaml
        cls.reg = {k: v for k, v in yaml.safe_load(REGISTRY.read_text())["results"].items()
                   if k.startswith(("openloop_", "tab_openloop"))}
        cls.rows = mf.read_manifest(TRACKED)
        cls.ckpt = {r["run_id"]: paper._ckpt_of(r) for r in cls.rows if r.get("kind") == "eval"}

    def _ok(self, rid):
        ck = self.ckpt.get(rid) or ""
        return ck in ol.NO_CKPT_MODELS or Path(ck).name.startswith(paper.OPENLOOP_RECIPE)

    def test_every_eval_ckpt_names_a_recipe(self):
        for rid, ck in self.ckpt.items():
            if ck is None:
                continue                                   # no results JSON: dropped by openloop anyway
            self.assertTrue(ck in ol.NO_CKPT_MODELS or re.match(r"g1[a-z0-9]*-", Path(ck).name), (rid, ck))

    def test_entries_cite_one_recipe(self):
        self.assertIn("tab_openloop", self.reg)
        self.assertGreaterEqual(len(self.reg), 5)
        with tempfile.TemporaryDirectory() as t:
            for rid, e in self.reg.items():
                sel = _select(self.rows, e["query"])
                fn = getattr(paper, e["generator"].split(":")[1])
                try:
                    runs = fn(sel, rid)[1] if e["kind"] == "number" else fn(sel, rid, Path(t) / f"{rid}.tex")
                except ValueError:
                    continue                               # no g1gpu row yet: TBD, cites nothing
                self.assertTrue(runs, rid)
                bad = [r for r in runs if not self._ok(r)]
                self.assertEqual(bad, [], f"{rid} cites another recipe: {[(r, self.ckpt.get(r)) for r in bad]}")


if __name__ == "__main__":
    unittest.main()
