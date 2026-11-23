"""L-37: the G1 amendment (gates g1amend), the closed-loop smoke and the hover first-plan warm start.

Synthetic manifests, response and smoke files live in a temp dir (manifest.csv and results/ untouched).
The full 24-episode oracle smokes are slow (about 5 min each on one core): LATMPC_SLOW=1.
"""

import contextlib
import csv
import io
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from latmpc import manifest as mf
from latmpc.analysis import gates, smoke
from latmpc.plan import MPPI, MPPIConfig
from latmpc.runtime import clock as ck
from latmpc.runtime.loop import run_episode, seed_hover_warm_start
from latmpc.sim import load_nominal
from latmpc.sim.refgen import gp_reference

SLOW = os.environ.get("LATMPC_SLOW") == "1"
NOM = load_nominal()
K = 60


# --------------------------------------------------------------------------- warm start (loop.py)


class Recorder:
    """A DynamicsModel that records the a_fut of its first rollout call (the first plan's samples)."""
    name = "recorder"

    def __init__(self):
        self.first = None

    def rollout(self, x_hist, a_hist, a_fut):
        if self.first is None:
            self.first = a_fut.detach().clone()
        return x_hist[:, -1:].expand(-1, a_fut.shape[1], -1).contiguous()

    def cost_per_rollout_step(self):
        return {"flops": 0, "params": 0}


CFG = MPPIConfig(S=8, U=4, lam=100.0, chunk=8, use_cuda_graphs=False, cost_norm=False,
                 sigma=(1e-9, 1e-9, 1e-9, 1e-9), noise_space="motor")


class TestWarmStart(unittest.TestCase):
    def setUp(self):
        self.ref = gp_reference(1, 100, params=NOM, dt=0.01)
        a = self.ref.a_ref.copy()
        a[:] = 1.6 * NOM.hover_thrust()                 # a feed-forward far from hover (as a nominal a_ref on a light plant)
        self.ref_ff = dataclass_replace_ref(self.ref, a)

    def _first(self, **kw):
        m = Recorder()
        run_episode(m, CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref_ff, NOM, T_s=0.1, dt_sim=5e-3, **kw)
        return m.first[0].mean(0)                       # (U, 4) mean over samples ~ the nominal sequence

    def test_default_is_reference_feed_forward(self):
        a = self._first()
        np.testing.assert_allclose(a.numpy(), 1.6 * NOM.hover_thrust(), rtol=1e-6)

    def test_hover_option(self):
        a = self._first(warm_start="hover")
        np.testing.assert_allclose(a.numpy(), NOM.hover_thrust(), rtol=1e-6)

    def test_explicit_ref_equals_default_bitwise(self):
        r0 = run_episode(Recorder(), CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref, NOM, T_s=0.2, dt_sim=5e-3)
        r1 = run_episode(Recorder(), CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref, NOM, T_s=0.2, dt_sim=5e-3,
                         warm_start="ref")
        self.assertTrue(np.array_equal(r0.x, r1.x))

    def test_bad_option(self):
        with self.assertRaises(ValueError):
            run_episode(Recorder(), CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref, NOM, T_s=0.1,
                        warm_start="ff")

    def test_seed_helper_nominal(self):
        p = MPPI(Recorder(), CFG)
        h = np.full(4, NOM.hover_thrust())
        seed_hover_warm_start(p, h, CFG.U)
        u = p._nominal(torch.zeros(1, 10, 4, dtype=torch.float64), torch.ones(CFG.U, 4, dtype=torch.float64), True, CFG.U)
        np.testing.assert_allclose(u.numpy(), np.tile(h, (CFG.U, 1)))


def dataclass_replace_ref(ref, a_ref):
    import dataclasses
    return dataclasses.replace(ref, a_ref=a_ref)


# --------------------------------------------------------------------------- smoke


class TestSmoke(unittest.TestCase):
    def setUp(self):
        self.settings = smoke.load_settings(smoke.DEFAULT_CONFIG)

    def test_settings_from_data_5k(self):
        s = self.settings
        self.assertEqual((s["max_pos_err"], s["max_tilt_deg"]), (5.0, 60.0))
        self.assertEqual((s["mppi"]["S"], s["mppi"]["U"], s["mppi"]["lam"]), (256, 15, 100.0))

    def test_platforms_match_l23(self):
        # L-23 step 3 C1 platforms.json (diagnostics/2026-11-09-l23-step3/C1-closedloop)
        seeds = [900136, 900161, 900265, 900325, 900329, 900083, 900034, 900228, 900174, 900372, 900253, 900182]
        ps = smoke.platforms(self.settings)
        self.assertEqual([s for s, _ in ps], seeds)
        ratios = [p.mass / NOM.mass for _, p in ps]
        self.assertAlmostEqual(ratios[0], 0.55, delta=0.02)
        self.assertAlmostEqual(ratios[-1], 1.45, delta=0.02)

    def test_classify(self):
        x = np.zeros((300, 18))
        x[:, 14] = 1.0                                   # R[2,2] = 1: level
        ref = np.zeros((300, 18))
        c = smoke.classify(x, ref, 5.0, 60.0)
        self.assertFalse(c["crash"])
        self.assertIsNone(c["reason"])
        x2 = x.copy()
        x2[150:, 0] = 6.0
        c = smoke.classify(x2, ref, 5.0, 60.0)
        self.assertEqual((c["crash"], c["reason"], c["t_crash"]), (True, "pos_err", 1.5))
        x3 = x.copy()
        x3[120:, 14] = np.cos(np.radians(61))
        self.assertEqual(smoke.classify(x3, ref, 5.0, 60.0)["reason"], "tilt")
        x4 = x3.copy()
        x4[120, 3] = np.nan                              # same tick: non-finite wins
        c = smoke.classify(x4, ref, 5.0, 60.0)
        self.assertEqual((c["reason"], c["t_crash"]), ("nonfinite", 1.2))

    def test_partial_run_deterministic_and_marked(self):
        a = smoke.run_smoke("oracle", self.settings, episodes=[(0, 0)], T_s=0.2)
        b = smoke.run_smoke("oracle", self.settings, episodes=[(0, 0)], T_s=0.2)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertFalse(a["full"])
        self.assertEqual(smoke.stem_of("weights/ckpt/g1long-jepa_p2-s0.pt", "hover", True), "g1long-jepa_p2-s0-partial")
        self.assertEqual(smoke.stem_of("oracle", "ref"), "oracle-ws_ref")
        ok, why = gates.check_smoke(a, "oracle", None)
        self.assertFalse(ok)
        self.assertIn("partial", why)
        # critic R1: a harness exception makes the file an invalid input, never a crash verdict
        full = dict(a, full=True, n_episodes=gates.AMEND_SMOKE_N, warm_start="hover",
                    crash_reasons={"nonfinite": 0, "pos_err": 0, "tilt": 0, "error": 2})
        ok, why = gates.check_smoke(full, "oracle", None)
        self.assertFalse(ok)
        self.assertIn("exception", why)
        ok, _ = gates.check_smoke(dict(full, crash_reasons={"error": 0}), "oracle", None)
        self.assertTrue(ok)
        with tempfile.TemporaryDirectory() as d:
            p1 = smoke.write(a, d, "x")
            t1 = p1.read_bytes()
            smoke.write(b, d, "x")
            self.assertEqual(t1, p1.read_bytes())

    @unittest.skipUnless(SLOW, "slow; set LATMPC_SLOW=1")
    def test_oracle_full_smoke_hover_vs_ref(self):
        hov = smoke.run_smoke("oracle", self.settings, warm_start="hover", workers=2)
        ref = smoke.run_smoke("oracle", self.settings, warm_start="ref", workers=2)
        self.assertEqual(hov["n_episodes"], 24)
        self.assertEqual(hov["n_crashes"], 0, [e for e in hov["episodes"] if e["crash"]])
        ok, _ = gates.check_smoke(hov, "oracle", smoke.settings_hash(self.settings))
        self.assertTrue(ok)
        # L-23 step 3 measured 19/24 for the feed-forward start; "many" is asserted, the count is printed
        print(f"\noracle smoke: hover {hov['n_crashes']}/24, ref feed-forward {ref['n_crashes']}/24")
        self.assertGreaterEqual(ref["n_crashes"], 12)


# --------------------------------------------------------------------------- gates g1amend


def resp_json(model, ckpt, ratio=(0.95, 0.95, 0.95), sign=(1.0, 1.0, 1.0), slope=0.0, tslope=0.0):
    def block():
        b = {"all": {"n": 300, "n_used": 300, "ratio_median": float(np.median(ratio)), "sign_agree": min(sign),
                     "n_slope": 300, "slope": slope}}
        for name, r, s in zip(("low (m 0.6-1.1 kg)", "mid (m 1.1-1.5 kg)", "high (m 1.5-1.9 kg)"), ratio, sign):
            b[name] = {"n": 100, "n_used": 100, "ratio_median": r, "sign_agree": s, "n_slope": 100, "slope": tslope}
        return b
    return {"model": model, "ckpt": ckpt, "metrics": {"collective10": block(), "collective20": block(),
                                                      "roll5": block(), "roll10": block()}}


def smoke_json(model, ckpt, crashes=0, full=True, n=24, warm="hover", h="H"):
    return {"model": model, "ckpt": ckpt, "full": full, "n_episodes": n, "n_crashes": crashes,
            "warm_start": warm, "settings_hash": h, "crash_reasons": {"pos_err": crashes, "tilt": 0}}


class AFixture:
    """Temp experiment dir: manifest, eval JSONs, results/response and results/smoke."""

    def __init__(self, d: Path):
        self.d = d
        self.rows: list[dict] = []
        self.n = 0

    def add(self, model, seed, pos20, pos60, att20=10.0, att60=20.0, *, lam="0.08", family="g1long-"):
        self.n += 1
        ts = "20261112-100000"
        tid, eid = f"{ts}-t{self.n:07d}", f"{ts}-e{self.n:07d}"
        ckpt = f"weights/ckpt/{family}{model}-s{seed}.pt" if model != "nominal" else "nominal"
        if model != "nominal":
            self.rows.append({"run_id": tid, "kind": "train", "git_commit": "a" * 40, "dirty": "false",
                              "seed": str(seed), "model": model,
                              "notes": (f"lam_sig={lam}; " if lam else "") + f"ckpt={ckpt}"})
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
        return ckpt

    def jp2(self, pos20=(1.0, 1.01, 1.02), pos60=(2.3, 2.35, 2.4), resp=None, smk=None, **kw):
        for s in range(len(pos20)):
            ckpt = self.add("jepa_p2", s, pos20[s], pos60[s], **kw)
            stem = Path(ckpt).stem
            r = (resp or {}).get(s, {})
            if r is not None:
                self.put("response", f"response-{stem}.json", resp_json("jepa_p2", ckpt, **r))
            m = (smk or {}).get(s, {})
            if m is not None:
                self.put("smoke", f"smoke-{stem}.json", smoke_json("jepa_p2", ckpt, **m))

    def put(self, sub, name, obj):
        p = self.d / "results" / sub / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj))

    def write(self) -> Path:
        man = self.d / "manifest.csv"
        with open(man, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=mf.COLUMNS, lineterminator="\n")
            w.writeheader()
            for r in self.rows:
                w.writerow({c: r.get(c, "") for c in mf.COLUMNS})
        return man

    def evaluate(self, model="jepa_p2"):
        man = self.write()
        return gates.evaluate_g1amend(mf.read_manifest(man), ckpt_contains="g1long-", model=model, base=self.d,
                                      smoke_hash="H")


class TestG1Amend(unittest.TestCase):
    def setUp(self):
        self._t = tempfile.TemporaryDirectory()
        self.f = AFixture(Path(self._t.name))
        self.f.add("nominal", 0, 2.0, 10.0, 8.0, 15.0)

    def tearDown(self):
        self._t.cleanup()

    def test_pass(self):
        self.f.jp2()
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "PASS", r["insufficient"])
        c = r["comp"][(20, "pos")]
        self.assertAlmostEqual(c["margin"], 2.0 - 1.01)
        self.assertAlmostEqual(c["model_range"], 0.02)

    def test_attitude_reported_not_gated(self):
        self.f.jp2(att20=50.0, att60=90.0)               # far worse than nominal in attitude
        r = self.f.evaluate()
        self.assertFalse(r["comp"][(60, "att")]["pass"])
        self.assertEqual(r["verdict"], "PASS")

    def test_fail_k20_margin_within_range(self):
        self.f.jp2(pos20=(1.5, 1.9, 1.95))               # mean 1.783, margin 0.217 < range 0.45
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "FAIL")
        self.assertFalse(r["comp"][(20, "pos")]["pass"])
        self.assertTrue(r["comp"][(60, "pos")]["pass"])

    def test_fail_response_ratio_one_tercile(self):
        self.f.jp2(resp={1: {"ratio": (0.95, 0.95, 1.3)}})
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual([s["response"]["pass"] for s in r["seeds"]], [True, False, True])

    def test_ratio_bounds_inclusive(self):
        self.f.jp2(resp={0: {"ratio": (0.8, 1.0, 1.25)}})
        self.assertEqual(self.f.evaluate()["verdict"], "PASS")

    def test_fail_slope_and_sign(self):
        self.f.jp2(resp={0: {"slope": -0.31}, 2: {"sign": (1.0, 0.94, 1.0)}})
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual([s["response"]["pass"] for s in r["seeds"]], [False, True, False])

    def test_tercile_slope_reported_not_gated(self):
        self.f.jp2(resp={0: {"tslope": 0.5}})
        self.assertEqual(self.f.evaluate()["verdict"], "PASS")

    def test_fail_smoke_crash(self):
        self.f.jp2(smk={2: {"crashes": 1}})
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "FAIL")
        self.assertEqual(r["seeds"][2]["smoke_crashes"], 1)

    def test_insufficient_missing_or_invalid_inputs(self):
        for kw in ({"smk": {1: None}}, {"resp": {0: None}}, {"smk": {0: {"warm": "ref"}}},
                   {"smk": {0: {"full": False}}}, {"smk": {0: {"n": 23}}}, {"smk": {0: {"h": "other"}}}):
            with self.subTest(kw=kw):
                with tempfile.TemporaryDirectory() as d:
                    f = AFixture(Path(d))
                    f.add("nominal", 0, 2.0, 10.0)
                    f.jp2(**kw)
                    r = f.evaluate()
                    self.assertEqual(r["verdict"], "INSUFFICIENT")
                    self.assertTrue(r["missing"])

    def test_insufficient_two_seeds_or_no_nominal(self):
        self.f.jp2(pos20=(1.0, 1.01), pos60=(2.3, 2.35))
        self.assertEqual(self.f.evaluate()["verdict"], "INSUFFICIENT")
        with tempfile.TemporaryDirectory() as d:
            f = AFixture(Path(d))
            f.jp2()
            self.assertEqual(f.evaluate()["verdict"], "INSUFFICIENT")

    def test_lam_filter_applies_to_gate_model(self):
        self.f.jp2(lam="0.01")
        r = self.f.evaluate()
        self.assertEqual(r["verdict"], "INSUFFICIENT")
        self.assertEqual(len(r["lam_excluded"]), 3)

    def test_model_is_a_parameter(self):
        self.f.jp2()
        r = self.f.evaluate(model="jepa")
        self.assertEqual(r["verdict"], "INSUFFICIENT")   # no jepa rows; jepa_p2 becomes context
        self.assertIn("jepa_p2", r["context"])

    def test_render_deterministic_and_rule_before_numbers(self):
        self.f.jp2()
        man = self.f.write()
        res = self.f.evaluate()
        a = gates.render_g1amend(res, manifest_label="manifest.csv", model="jepa_p2", ckpt_contains="g1long-")
        b = gates.render_g1amend(self.f.evaluate(), manifest_label="manifest.csv", model="jepa_p2",
                                 ckpt_contains="g1long-")
        self.assertEqual(a, b)
        self.assertLess(a.index("### Rule"), a.index("### Numbers"))
        self.assertIn(gates.AMEND_RULE, a)
        self.assertIn("### Verdict (computed by the command above)\n\n**PASS**", a)
        self.assertTrue(man.exists())

    def test_cli_splices_section_and_g1_keeps_it(self):
        self.f.jp2()
        self.f.add("jepa", 0, 1.0, 13.0)
        man = self.f.write()
        out = self.f.d / "results" / "g1.md"
        args = ["--manifest", str(man), "--out", str(out)]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(gates.main(["g1", "--ckpt-contains", "g1long-"] + args), 0)
            g1_only = out.read_text()
            self.assertEqual(gates.main(["g1amend", "--ckpt-contains", "g1long-", "--rule-only"] + args), 0)
            t1 = out.read_text()
            self.assertTrue(t1.startswith(g1_only))
            self.assertIn("Pending L-22c", t1)
            self.assertNotIn("### Verdict", t1)
            self.assertEqual(gates.main(["g1amend", "--ckpt-contains", "g1long-", "--rule-only"] + args), 0)
            self.assertEqual(out.read_text(), t1)    # idempotent: replaced, not appended twice
            self.assertEqual(gates.main(["g1", "--ckpt-contains", "g1long-"] + args), 0)
            self.assertEqual(out.read_text(), t1)    # a G1 re-run keeps the L-37 section
            self.assertEqual(gates.main(["g1amend", "--ckpt-contains", "g1long-",
                                         "--smoke-dir", str(self.f.d / "nowhere")] + args), 0)
            t2 = out.read_text()
            self.assertTrue(t2.startswith(g1_only))
            self.assertEqual(t2.count(gates.AMEND_BEGIN), 1)
            self.assertIn("**INSUFFICIENT**", t2)


if __name__ == "__main__":
    unittest.main()
