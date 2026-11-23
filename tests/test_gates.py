"""L-22: the G1 gate on synthetic manifests (temp dir only; manifest.csv and results/ untouched)."""

import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from latmpc import manifest as mf
from latmpc.analysis import gates

K = 60


class Fixture:
    """A temp experiment dir: manifest.csv plus results/eval/*.json written like latmpc.eval."""

    def __init__(self, d: Path):
        self.d = d
        self.rows: list[dict] = []
        self.n = 0

    def add(self, model, seed, pos, att, *, lam="0.08", family="g1cpu-", ts="20261109-130000", split="test",
            klen=K):
        self.n += 1
        tid = f"{ts}-t{self.n:07d}"
        eid = f"{ts}-e{self.n:07d}"
        ckpt = f"runs/train/{family}{model}-s{seed}.pt" if model != "nominal" else "nominal"
        tnotes = (f"lam_sig={lam}; " if (model == "jepa" and lam is not None) else "") + f"ckpt={ckpt}"
        if model != "nominal":
            self.rows.append({"run_id": tid, "kind": "train", "git_commit": "a" * 40, "dirty": "false",
                              "seed": str(seed), "model": model, "notes": tnotes})
        res = Path("results/eval") / f"eval-{model}-{eid}.json"
        (self.d / res).parent.mkdir(parents=True, exist_ok=True)
        curves = {"pos_rmse": [pos * (i + 1) / klen for i in range(klen)],
                  "att_rms_deg": [att * (i + 1) / klen for i in range(klen)]}
        (self.d / res).write_text(json.dumps({
            "model": model, "train_run_id": tid if model != "nominal" else "none", "n_windows": 10,
            "config": {"ckpt": ckpt, "data": "runs/data/d.h5", "split": split, "K": klen}, "curves": curves}))
        self.rows.append({"run_id": eid, "kind": "eval", "git_commit": "b" * 40, "dirty": "false",
                          "seed": str(seed), "model": model, "rmse_pos": repr(pos), "rmse_att": repr(att),
                          "notes": f"K={klen}; split={split}; train_run={tid if model != 'nominal' else 'none'}; "
                                   f"results={res.as_posix()}"})
        return eid

    def three(self, model, pos, att, **kw):
        return [self.add(model, s, p, a, **kw) for s, (p, a) in enumerate(zip(pos, att))]

    def write(self) -> Path:
        man = self.d / "manifest.csv"
        with open(man, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=mf.COLUMNS, lineterminator="\n")
            w.writeheader()
            for r in self.rows:
                w.writerow({c: r.get(c, "") for c in mf.COLUMNS})
        return man

    def evaluate(self):
        man = self.write()
        return gates.evaluate_g1(mf.read_manifest(man), ckpt_contains="g1cpu-", base=self.d)


PRED_POS, PRED_ATT = (2.0, 2.1, 2.2), (20.0, 21.0, 22.0)          # ranges 0.2 m, 2 deg


class TestG1(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.f = Fixture(Path(self._t.name))

    def tearDown(self):
        self._t.cleanup()

    def test_pass(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (1.0, 1.05, 1.1), (10.0, 10.5, 11.0))
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "PASS")
        self.assertAlmostEqual(r["metrics"]["pos"]["margin"], 1.05)
        self.assertAlmostEqual(r["metrics"]["pos"]["larger_range"], 0.2)

    def test_fail_pos_only(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (2.0, 2.05, 2.1), (10.0, 10.5, 11.0))   # pos margin 0.05 < 0.2
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "FAIL")
        self.assertFalse(r["metrics"]["pos"]["pass"])
        self.assertTrue(r["metrics"]["att"]["pass"])

    def test_fail_att_only(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (1.0, 1.05, 1.1), (20.0, 23.0, 26.0))   # att mean 23 > 21: margin -2
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "FAIL")
        self.assertTrue(r["metrics"]["pos"]["pass"])
        self.assertFalse(r["metrics"]["att"]["pass"])

    def test_margin_equal_to_range_fails(self):
        # binary-exact values: pred pos range 0.5, jepa mean 0.5 below pred mean
        self.f.three("pred", (2.0, 2.25, 2.5), (20.0, 21.0, 22.0))
        self.f.three("jepa", (1.75, 1.75, 1.75), (10.0, 10.0, 10.0))
        r = self.f.evaluate()
        self.assertEqual(r["metrics"]["pos"]["margin"], 0.5)
        self.assertEqual(r["metrics"]["pos"]["larger_range"], 0.5)
        self.assertEqual(r["verdict"], "FAIL")

    def test_insufficient_seeds(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.add("jepa", 0, 1.0, 10.0)
        self.f.add("jepa", 1, 1.0, 10.0)
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "INSUFFICIENT")

    def test_lam_sig_filter_excludes_old_jepa(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (1.0, 1.05, 1.1), (10.0, 10.5, 11.0))
        # later old-scaling rows (bad numbers) must neither count nor supersede the valid ones
        old = self.f.three("jepa", (9.0, 9.0, 9.0), (90.0, 90.0, 90.0), lam="0.02", ts="20261109-140000")
        nolam = self.f.add("jepa", 0, 9.0, 90.0, lam=None, ts="20261109-150000")
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "PASS")
        self.assertEqual({e for e, _, _ in r["lam_excluded"]}, set(old) | {nolam})
        self.assertTrue(all(e.run_id not in old for e in r["models"]["jepa"]))

    def test_context_models_do_not_affect_verdict(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (5.0, 5.0, 5.0), (30.0, 30.0, 30.0))
        base = self.f.evaluate()
        self.f.three("jepa_p2", (0.1, 0.1, 0.1), (1.0, 1.0, 1.0))
        self.f.three("jepa_p4", (0.1, 0.1, 0.1), (1.0, 1.0, 1.0))
        self.f.three("pred_phys", (0.1, 0.1, 0.1), (1.0, 1.0, 1.0))
        self.f.add("nominal", 0, 0.1, 1.0)
        r = self.f.evaluate()
        self.assertEqual(base["verdict"], "FAIL")
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["metrics"], base["metrics"])
        self.assertEqual(set(r["context"]), {"jepa_p2", "jepa_p4", "pred_phys", "nominal"})

    def test_duplicate_seed_takes_latest(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (9.0, 1.05, 1.1), (90.0, 10.5, 11.0))
        late = self.f.add("jepa", 0, 1.0, 10.0, ts="20261109-200000")
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "PASS")
        self.assertIn(late, [e.run_id for e in r["models"]["jepa"]])
        self.assertTrue(any("superseded" in w for w in r["warnings"]))

    def test_other_family_and_split_ignored(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (1.0, 1.05, 1.1), (10.0, 10.5, 11.0))
        self.f.three("jepa", (9.0, 9.0, 9.0), (90.0, 90.0, 90.0), family="g1long-", ts="20261109-200000")
        self.f.three("jepa", (9.0, 9.0, 9.0), (90.0, 90.0, 90.0), split="val", ts="20261109-210000")
        self.assertEqual(self.f.evaluate()["verdict"], "PASS")

    def test_cli_byte_stable_rule_first_exit_zero(self):
        self.f.three("pred", PRED_POS, PRED_ATT)
        self.f.three("jepa", (5.0, 5.0, 5.0), (30.0, 30.0, 30.0))
        man = self.f.write()
        out = self.f.d / "results" / "g1.md"
        texts = []
        for _ in range(2):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
                rc = gates.main(["g1", "--ckpt-contains", "g1cpu-", "--manifest", str(man), "--out", str(out)])
            self.assertEqual(rc, 0)                                  # 0 even on FAIL
            self.assertIn("FAIL", buf.getvalue())
            texts.append(out.read_bytes())
        self.assertEqual(texts[0], texts[1])
        t = texts[0].decode()
        self.assertIn(gates.G1_RULE, t)
        self.assertLess(t.index("## Rule"), t.index("## Numbers"))
        self.assertLess(t.index(gates.G1_RULE), t.index("5.0000"))
        for h in ("## Inputs", "## Verdict", "## Confirmed verdict (L-22c)"):
            self.assertIn(h, t)
        self.assertNotIn(str(self.f.d), t)                           # no temp paths leak

    def test_cli_error_nonzero(self):
        with contextlib.redirect_stderr(io.StringIO()):
            rc = gates.main(["g1", "--ckpt-contains", "g1cpu-", "--manifest", str(self.f.d / "nope.csv"),
                             "--out", str(self.f.d / "g1.md")])
        self.assertNotEqual(rc, 0)


# --------------------------------------------------------------------------- g1confirm (L-22c)


def _block(ratio=0.95, sign=1.0, slope=0.0):
    b = {"all": {"n": 300, "n_used": 300, "ratio_median": ratio, "sign_agree": sign, "n_slope": 300, "slope": slope}}
    for name in ("low (m 0.6-1.1 kg)", "mid (m 1.1-1.5 kg)", "high (m 1.5-1.9 kg)"):
        b[name] = {"n": 100, "n_used": 100, "ratio_median": ratio, "sign_agree": sign, "n_slope": 100, "slope": 0.0}
    return b


class CFixture:
    """Temp experiment dir for the amended evaluation: eval rows at k = 20 / 60, response and smoke files."""

    def __init__(self, d: Path, smoke_hash: str | None):
        self.d, self.h = d, smoke_hash
        self.rows: list[dict] = []
        self.n = 0

    def add(self, model, seed, pos20, pos60, att20=10.0, att60=20.0, *, ratio=0.95, crashes=0, files=True):
        self.n += 1
        ts = "20261112-100000"
        tid, eid = f"{ts}-t{self.n:07d}", f"{ts}-e{self.n:07d}"
        ckpt = f"weights/ckpt/g1long-{model}-s{seed}.pt" if model != "nominal" else "nominal"
        if model != "nominal":
            self.rows.append({"run_id": tid, "kind": "train", "git_commit": "a" * 40, "dirty": "false",
                              "seed": str(seed), "model": model,
                              "notes": ("lam_sig=0.08; " if model.startswith("jepa") else "") + f"ckpt={ckpt}"})
        res = Path("results/eval") / f"eval-{model}-{eid}.json"
        (self.d / res).parent.mkdir(parents=True, exist_ok=True)

        def curve(v20, v60):
            return [v20 * (i + 1) / 20 if i < 20 else v20 + (v60 - v20) * (i - 19) / 40 for i in range(K)]
        (self.d / res).write_text(json.dumps({
            "model": model, "train_run_id": tid if model != "nominal" else "none", "n_windows": 10,
            "config": {"ckpt": ckpt, "data": "runs/data/d.h5", "split": "test", "K": K},
            "curves": {"pos_rmse": curve(pos20, pos60), "att_rms_deg": curve(att20, att60)}}))
        self.rows.append({"run_id": eid, "kind": "eval", "git_commit": "b" * 40, "dirty": "false",
                          "seed": str(seed), "model": model, "rmse_pos": repr(pos60), "rmse_att": repr(att60),
                          "notes": f"K={K}; split=test; train_run={tid if model != 'nominal' else 'none'}; "
                                   f"results={res.as_posix()}"})
        if model == "jepa_p2" and files:
            stem = Path(ckpt).stem
            blk = _block(ratio=ratio)
            self.put("response", f"response-{stem}.json", {"model": model, "ckpt": ckpt, "metrics": {
                "collective10": blk, "collective20": blk, "roll5": blk, "roll10": blk}})
            self.put("smoke", f"smoke-{stem}.json", {
                "model": model, "ckpt": ckpt, "full": True, "n_episodes": 24, "n_crashes": crashes,
                "warm_start": "hover", "settings_hash": self.h, "crash_reasons": {"pos_err": crashes, "tilt": 0}})
        return eid, tid

    def put(self, sub, name, obj):
        p = self.d / "results" / sub / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))

    def standard(self, ratio=(0.95, 0.95, 0.95), pos20=(1.0, 1.01, 1.02), files=(True, True, True)):
        ids = [self.add("nominal", 0, 2.0, 10.0, 8.0, 15.0)]
        for s in range(3):
            ids.append(self.add("jepa_p2", s, pos20[s], 2.3 + 0.05 * s, 12.0, 25.0, ratio=ratio[s], files=files[s]))
        for s in range(3):                                   # pred better at k = 60: L-22's rule would fail
            ids.append(self.add("pred", s, 0.5, 1.5 + 0.05 * s, 3.0, 15.0))
        return ids

    def write(self) -> Path:
        man = self.d / "manifest.csv"
        with open(man, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=mf.COLUMNS, lineterminator="\n")
            w.writeheader()
            for r in self.rows:
                w.writerow({c: r.get(c, "") for c in mf.COLUMNS})
        return man

    def render(self):
        man = self.write()
        res = gates.evaluate_g1amend(mf.read_manifest(man), ckpt_contains="g1long-", model="jepa_p2",
                                     base=self.d, smoke_hash=self.h)
        return res, gates.render_g1confirm(res, manifest_label="manifest.csv", model="jepa_p2",
                                           ckpt_contains="g1long-", base=self.d)


class TestG1Confirm(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.f = CFixture(Path(self._t.name), "H")

    def tearDown(self):
        self._t.cleanup()

    def test_pass_render_and_run_ids(self):
        ids = self.f.standard()
        res, t = self.f.render()
        self.assertEqual(res["verdict"], "PASS")
        self.assertTrue(t.startswith(gates.CONFIRM_BEGIN) and t.endswith(gates.CONFIRM_END + "\n"))
        self.assertIn("**Verdict: PASS**", t)
        self.assertIn("JEPA+P2 is the learned model from L-11 on", t)
        self.assertIn("Status (D-033): mechanical gate, applied at once, 48 h overrule window", t)
        self.assertIn("L-37 amended G1 rule (D-036 = a)", t)
        self.assertIn("python3 -m latmpc.analysis.gates g1confirm --ckpt-contains g1long- --model jepa_p2", t)
        for eid, tid in ids[:4]:                             # nominal + jepa_p2 eval runs, jepa_p2 train runs
            self.assertIn(f"`{eid}`", t)
        for _, tid in ids[1:4]:
            self.assertIn(f"`{tid}`", t)
        for s in range(3):
            self.assertIn(f"results/response/response-g1long-jepa_p2-s{s}.json", t)
            self.assertIn(f"results/smoke/smoke-g1long-jepa_p2-s{s}.json", t)
        self.assertIn("would not pass", t)                   # L-22's rule vs pred, context only
        self.assertIn("Attitude (reported, not gated", t)
        self.assertNotIn(str(self.f.d), t)

    def test_fail_branch_recommendation(self):
        self.f.standard(ratio=(0.95, 1.3, 0.95))             # causal check fails on seed 1
        res, t = self.f.render()
        self.assertEqual(res["verdict"], "FAIL")
        self.assertIn("**Verdict: FAIL**", t)
        self.assertIn("Recommendation: NominalPhysics + mass estimate (L-42), because the causal check failed", t)
        self.assertNotIn("is the learned model from L-11", t)
        with tempfile.TemporaryDirectory() as d:                 # position fails, causal passes -> JEPA+P2
            f = CFixture(Path(d), "H")
            f.standard(pos20=(1.5, 1.9, 1.95))
            res2, t2 = f.render()
            self.assertEqual(res2["verdict"], "FAIL")
            self.assertIn("Recommendation: JEPA+P2 (the causal check passed)", t2)

    def test_insufficient(self):
        self.f.standard(files=(True, False, True))
        res, t = self.f.render()
        self.assertEqual(res["verdict"], "INSUFFICIENT")
        self.assertIn("**Verdict: INSUFFICIENT**", t)
        self.assertIn("nothing else changes", t)
        self.assertNotIn("Status (D-033)", t)
        self.assertNotIn("learned model from L-11", t)

    def test_cli_round_trip(self):
        f = CFixture(self.f.d, gates._expected_smoke_hash())    # the CLI checks the real settings hash
        f.standard()
        f.add("jepa", 0, 1.0, 13.0)
        man = f.write()
        out = f.d / "results" / "g1.md"
        args = ["--manifest", str(man), "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(gates.main(["g1", "--ckpt-contains", "g1long-"] + args), 0)
            self.assertIn("Pending L-22c", out.read_text())          # default without a confirmed section
            self.assertEqual(gates.main(["g1amend", "--ckpt-contains", "g1long-"] + args), 0)
            t0 = out.read_text()
            amend = gates.amend_section_of(t0)
            self.assertIn("**PASS**", amend)
            self.assertEqual(gates.main(["g1confirm", "--ckpt-contains", "g1long-"] + args), 0)
            t1 = out.read_text()
            self.assertEqual(gates.amend_section_of(t1), amend)      # amend section byte-identical
            head = t0[:t0.index(gates.CONFIRM_HEADING)]
            self.assertTrue(t1.startswith(head))                    # nothing before the section changed
            self.assertEqual(t1.count(gates.CONFIRM_HEADING), 1)
            self.assertEqual(t1.count(gates.CONFIRM_BEGIN), 1)
            self.assertNotIn("Pending L-22c: the same rule", t1)
            self.assertIn("**Verdict: PASS**", t1)
            self.assertLess(t1.index(gates.CONFIRM_END), t1.index(gates.AMEND_BEGIN))
            self.assertEqual(gates.main(["g1confirm", "--ckpt-contains", "g1long-"] + args), 0)
            self.assertEqual(out.read_text(), t1)                   # idempotent
            self.assertEqual(gates.main(["g1", "--ckpt-contains", "g1long-"] + args), 0)
            self.assertEqual(out.read_text(), t1)                   # a G1 re-run keeps both sections
            self.assertEqual(gates.main(["g1amend", "--ckpt-contains", "g1long-"] + args), 0)
            self.assertEqual(out.read_text(), t1)

    def test_splice_confirm_cases(self):
        sec = gates.CONFIRM_BEGIN + "\n\nX\n\n" + gates.CONFIRM_END + "\n"
        base = "# T\n\n" + gates.CONFIRM_HEADING + "\n\nPending.\n\n" + gates.AMEND_BEGIN + "\nA\n" + gates.AMEND_END + "\n"
        t = gates.splice_confirm(base, sec)
        self.assertEqual(t, "# T\n\n" + sec + "\n" + gates.AMEND_BEGIN + "\nA\n" + gates.AMEND_END + "\n")
        sec2 = sec.replace("X", "Y")
        self.assertEqual(gates.splice_confirm(t, sec2), t.replace("\nX\n", "\nY\n"))
        self.assertEqual(gates.splice_confirm("# T\n", sec), "# T\n\n" + sec)      # absent: appended
        self.assertEqual(gates.confirm_section_of(t), sec)


if __name__ == "__main__":
    unittest.main()
