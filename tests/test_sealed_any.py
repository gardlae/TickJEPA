"""Draft A6 (D-065): latmpc.analysis.sealed_any, a sealed prediction for any held-out unit.

* ``frozen`` is A3: on synthetic rows it equals ``latmpc.analysis.sealed``; on the real manifest it reproduces
  A3's committed Pi seal (``results/prereg/a3_pi5_sealed.json``, on the manifest prefix whose sha256 the seal
  recorded, with A3's three training units) and A3's committed score.
* ``hurdle`` recovers a planted hurdle surface where ``frozen`` shows the offset, and never predicts above log 5 m.
* The A6 grids, the refusals and the CLI.
"""

import contextlib
import csv
import hashlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

from latmpc.analysis import envelope as env
from latmpc.analysis import prereg as P
from latmpc.analysis import sealed as SA
from latmpc.analysis import sealed_any as SX
from tests.test_prereg_scoring import l1_rows, row
from tests._release import needs, needs_run_log  # noqa: E402

LM = Path(__file__).resolve().parents[1]
A3_SEAL = LM / "results" / "prereg" / "a3_pi5_sealed.json"
A3_SCORE = LM / "results" / "prereg" / "a3_pi5_score.json"
MANIFEST = LM / "manifest.csv"
A3_UNITS = ("orin-nano", "orin-nano-cpu", "cloud-x86")
A6_HASH = {g: h for h, g in SX.A6_GRIDS.items()}

# planted hurdle surface (intercept, log B, log Lambda, m)
C_TRUE = (-1.0, -0.4, 2.5, 0.0)        # crash logit
S_TRUE = (2.0, -0.35, 0.15, 0.0)       # survivor log RMSE
LAM = {"orin-nano": 0.7, "cloud-x86": 1.3, "pi5": 1.8, "orin-nano-cpu": 12.0, "rtx5070": 0.4}
V1_GRID = {"orin-nano": "pilot_orin_gpu", "orin-nano-cpu": "pilot_orin_cpu", "pi5": "pilot_pi5",
           "cloud-x86": "pilot_cloud_live"}


def a6_row(run_id, unit, **kw):
    """A confirmatory row of ``unit``'s A6 grid (the v1 row helper with the A6 grid hash)."""
    r = row(run_id, grid="pilot_pi5", device=unit, **kw)
    r["notes"] = r["notes"].replace(P.notes_of(r)["sweep_grid"], A6_HASH[SX.A6_UNITS[unit]])
    return r


def hurdle_rows(seed=0, n_seeds=10, refs=("gp0", "gp1", "gp2", "gp3", "gp4"), noise=0.05, lam_held=None):
    """Raw rows on the four v1 units (v1 pilot grids) and rtx5070 (its A6 grid) from the planted hurdle: a crash
    with probability sigmoid(x C_TRUE) (failure-aware 5 m), else exp(x S_TRUE + noise). orin-nano-cpu is
    crash-dominated (Lambda about 12), as in the real training rows."""
    rng = np.random.default_rng(seed)
    out = []
    lams = dict(LAM, **({} if lam_held is None else {"rtx5070": lam_held}))
    for u, lam0 in lams.items():
        for S in (64, 128, 256, 512):
            for ref in refs:
                for s in range(n_seeds):
                    lam = lam0 * (S / 256) ** 0.5 * math.exp(rng.normal(0, 0.1))
                    m = float(np.clip(0.3 * math.log(lam) + 0.2 + rng.normal(0, 0.1), 0, 1))
                    x = np.array([1.0, math.log(S * 10), math.log(lam), m])
                    crashed = rng.random() < 1 / (1 + math.exp(-x @ C_TRUE))
                    y = 9.0 if crashed else min(math.exp(x @ S_TRUE + rng.normal(0, noise)), 4.9)
                    kw = dict(S=S, lam=lam, m=m, y=y, ref=ref, seed=s, crashed=int(crashed))
                    rid = f"{u}-S{S}-{ref}-{s}"
                    out.append(row(rid, grid=V1_GRID[u], device=u, **kw) if u in V1_GRID else a6_row(rid, u, **kw))
    return out


def manifest_as_sealed(seal: dict) -> list[dict]:
    """The rows of the manifest prefix whose sha256 is the seal's ``manifest_sha256`` (the manifest is append-only)."""
    data = MANIFEST.read_bytes()
    h, pos = hashlib.sha256(), 0
    for line in data.splitlines(keepends=True):
        h.update(line)
        pos += len(line)
        if h.hexdigest() == seal["manifest_sha256"]:
            return [dict(r) for r in csv.DictReader(io.StringIO(data[:pos].decode("utf-8")))]
    raise AssertionError("no manifest prefix has the sealed sha256 (was manifest.csv rewritten?)")


class TestFrozenIsA3(unittest.TestCase):
    def setUp(self):
        self.rows = l1_rows(seed=2, difficulty=0.0)
        self.before = [r for r in self.rows if r["device"] != "pi5"]

    def test_seal_equals_a3(self):
        a3 = SA.seal(self.before, "pi5")
        a6 = SX.seal(self.before, "pi5", variant="frozen", describe=())
        for k in ("model", "features", "target", "units", "train_run_ids", "train_run_ids_sha256", "n_train",
                  "n_skipped", "train_range"):
            self.assertEqual(a6[k], env._jsonable(a3[k]), k)
        self.assertEqual(a6["fit"], env._jsonable(a3["fit"]))
        self.assertEqual(a6["amendment"], "A6")
        self.assertEqual(a6["train_units"], list(A3_UNITS))

    def test_score_equals_a3(self):
        sealed = SX.seal(self.before, "pi5", variant="frozen", describe=())
        a3 = SA.score(self.rows, sealed, n_boot=300)
        a6 = SX.score(self.rows, sealed, n_boot=300)
        self.assertEqual(a6["test"], a3["test"])
        self.assertEqual(a6["cells"], a3["cells"])
        self.assertEqual(a6["verdict"], a3["verdict"])

    def test_paired_rule_equals_heldout_paired(self):
        ers, _, by = P._fa(self.rows)
        tr = [r for r in ers if r.device != "pi5"]
        te = [r for r in ers if r.device == "pi5"]
        key_of = lambda r: (by[r.run_id]["ref_id"], str(r.seed))  # noqa: E731
        ref = P.heldout_paired(tr, te, key_of, "base", 300, 0)
        f = env.fit(tr, "base", target=env.FA_TARGET)
        e_tr = np.log([r.y for r in tr]) - env.predict(f, tr)
        e_te = np.log([r.y for r in te]) - env.predict(f, te)
        got = SX.paired_rule(tr, e_tr, te, e_te, key_of, 300, 0)
        self.assertEqual(got.pop("sigma_pair_own"), ref["sigma_pair"])
        self.assertEqual(got, ref)

    def test_trace_prediction_equals_a3(self):
        sealed = SX.seal(self.before, "pi5", variant="frozen", describe=())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "timing_plan_torch-cpu_fp32_S256_U10_x.csv"
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["latency_s", "S", "U", "what"])
                for i in range(100):
                    w.writerow([0.008 if i < 80 else 0.02, 256, 10, "plan"])
            a3, a6 = SA.predict_from_trace(sealed, p), SX.predict_from_trace(sealed, p)
        for k in ("B", "lambda", "m", "predicted_rmse_m", "band_m"):
            self.assertEqual(a6[k], a3[k], k)


@unittest.skipUnless(A3_SEAL.exists() and A3_SCORE.exists() and MANIFEST.exists(), "A3 files or manifest missing")
class TestA3Reproduced(unittest.TestCase):
    """--held-out pi5, variant frozen, A3's training units: A3's committed numbers."""

    @classmethod
    def setUpClass(cls):
        cls.a3 = json.loads(A3_SEAL.read_text(encoding="utf-8"))
        cls.raw_then = manifest_as_sealed(cls.a3)
        cls.raw_now = P.read_manifest(MANIFEST)

    def test_seal_reproduced_on_the_manifest_as_sealed(self):
        rec = SX.seal(self.raw_then, "pi5", variant="frozen", train_units=A3_UNITS, trace_base=LM, describe=())
        for k in ("units", "train_run_ids", "train_run_ids_sha256", "n_train", "n_skipped", "train_range",
                  "features", "model", "target"):
            self.assertEqual(rec[k], self.a3[k], k)
        self.assertEqual(rec["fit"]["coef"], self.a3["fit"]["coef"])
        self.assertEqual(rec["fit"]["resid_std"], self.a3["fit"]["resid_std"])
        self.assertEqual(rec["fit"]["names"], self.a3["fit"]["names"])
        self.assertEqual(rec["n_train"], 325)

    def test_cli_with_training_units(self):
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "manifest.csv"
            with open(man, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(self.raw_then[0]))
                w.writeheader()
                w.writerows(self.raw_then)
            argv = ["seal", "--manifest", str(man), "--trace-base", str(LM), "--held-out", "pi5", "--variant",
                    "frozen", "--no-traces", "--out-dir", d]
            for u in A3_UNITS:
                argv += ["--train-unit", u]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SX.main(argv), 0)
            rec = json.loads((Path(d) / "a6_v1_pi5_frozen_sealed.json").read_text())
        self.assertEqual(rec["fit"]["coef"], self.a3["fit"]["coef"])
        self.assertEqual(rec["train_run_ids_sha256"], self.a3["train_run_ids_sha256"])

    def test_same_training_rows_on_todays_manifest(self):
        ids = sorted(r["run_id"] for r in SX.training_rows(self.raw_now, P.PRIMARY_MODEL, A3_UNITS))
        self.assertEqual(SA._ids_sha(ids), self.a3["train_run_ids_sha256"])

    def test_seal_refused_now_the_pi_has_flown(self):
        with self.assertRaises(ValueError):
            SX.seal(self.raw_now, "pi5", train_units=A3_UNITS)

    def test_score_reproduced(self):
        got = SX.score(self.raw_now, self.a3, trace_base=LM)
        ref = json.loads(A3_SCORE.read_text(encoding="utf-8"))
        self.assertEqual(got["test"], ref["test"])
        for k in ("cells", "verdict", "run_ids", "n_test", "n_outside_train_range", "rows_before_seal"):
            self.assertEqual(got[k], ref[k], k)


class TestHurdle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = hurdle_rows()
        cls.before = [r for r in cls.rows if r["device"] != "rtx5070"]
        cls.sealed = {v: SX.seal(cls.before, "rtx5070", variant=v, describe=()) for v in ("frozen", "hurdle")}
        cls.scores = {v: SX.score(cls.rows, s, n_boot=300) for v, s in cls.sealed.items()}

    def test_recovers_planted_coefficients(self):
        rng = np.random.default_rng(1)
        n = 20000
        lb, ll, m = rng.uniform(6.0, 9.0, n), rng.uniform(-1.0, 3.0, n), rng.uniform(0, 1, n)
        X = np.column_stack([np.ones(n), lb, ll, m])
        crashed = rng.random(n) < 1 / (1 + np.exp(-X @ np.array(C_TRUE)))
        y = np.where(crashed, env.FAILURE_PENALTY_M, np.minimum(np.exp(X @ np.array(S_TRUE) + rng.normal(0, 0.05, n)), 4.9))
        ers = [env.EpisodeRow(run_id=str(i), device="u", seed="0", cell=(), B=math.exp(lb[i]), lam=math.exp(ll[i]),
                              m=m[i], y=y[i], crashed=bool(crashed[i])) for i in range(n)]
        f = SX.VARIANTS["hurdle"].fit(ers, "base")
        self.assertTrue(f["crash"]["converged"])
        self.assertEqual(f["crash"]["ridge"], 0.0)
        np.testing.assert_allclose(f["crash"]["coef"][1:], C_TRUE[1:], atol=0.15)   # the intercept trades off
        dz = X @ (np.array(f["crash"]["coef"]) - np.array(C_TRUE))                    # against log B (6-9)
        self.assertLess(float(np.mean(np.abs(dz))), 0.1)
        np.testing.assert_allclose(f["survivor"]["coef"], S_TRUE, atol=0.02)
        self.assertEqual(f["crash"]["n_crashed"], int(crashed.sum()))

    def test_hurdle_holds_where_frozen_shows_the_offset(self):
        fr, hu = self.scores["frozen"]["test"], self.scores["hurdle"]["test"]
        self.assertEqual(self.scores["frozen"]["verdict"], "prediction fails")
        self.assertGreater(fr["bias"], 0.3)                    # the crash-dominated unit tilts the log Lambda slope
        self.assertGreater(self.sealed["frozen"]["fit"]["coef"][2], S_TRUE[2] + 0.3)
        self.assertEqual(self.scores["hurdle"]["verdict"], "prediction holds", hu)
        self.assertLess(abs(hu["bias"]), 0.1)
        self.assertEqual(hu["sigma_pair"], fr["sigma_pair"])  # the same threshold for every variant
        self.assertIn("sigma_pair_own", hu)
        self.assertTrue(self.scores["hurdle"]["coefficients_reproduced"])

    def test_predictions_never_exceed_the_cap(self):
        blk = self.sealed["hurdle"]
        cap = math.log(env.FAILURE_PENALTY_M)
        tampered = json.loads(json.dumps(blk))
        tampered["fit"]["survivor"]["coef"] = [3.0, 0.0, 2.0, 1.0]         # a survivor surface far above the cap
        frozen_above = False
        for B in (10.0, 640.0, 5120.0, 1e6):
            for lam in (1e-3, 0.3, 1.0, 30.0, 1e4):
                for m in (0.0, 0.5, 1.0):
                    for b in (blk, tampered):
                        lp = SX.predict_log(b, B, lam, m)
                        self.assertLessEqual(lp, cap + 1e-12)
                        self.assertLessEqual(max(SX.interval(b, lp)), env.FAILURE_PENALTY_M)
                    frozen_above |= SX.predict_log(self.sealed["frozen"], B, lam, m) > cap
        self.assertTrue(frozen_above)        # the failure mode the hurdle removes

    def test_tampered_hurdle_seal_is_refused(self):
        bad = json.loads(json.dumps(self.sealed["hurdle"]))
        bad["fit"]["crash"]["coef"][2] += 0.01
        with self.assertRaises(ValueError):
            SX.score(self.rows, bad, n_boot=50)

    def test_ridge_only_when_needed(self):
        rng = np.random.default_rng(3)
        ll = rng.uniform(-1, 3, 200)
        ers = [env.EpisodeRow(run_id=str(i), device="u", seed="0", cell=(), B=math.exp(rng.uniform(6, 9)),
                              lam=math.exp(ll[i]), m=float(rng.uniform()), y=(5.0 if ll[i] > 1 else 0.5),
                              crashed=bool(ll[i] > 1)) for i in range(200)]   # perfectly separable
        f = SX.VARIANTS["hurdle"].fit(ers, "base")
        self.assertEqual(f["crash"]["ridge"], SX.RIDGE_FALLBACK)
        self.assertTrue(f["crash"]["converged"])

    def test_p_crash_in_cells_and_traces(self):
        self.assertTrue(all("p_crash_mean" in c for c in self.scores["hurdle"]["cells"]))
        self.assertTrue(all("p_crash_mean" not in c for c in self.scores["frozen"]["cells"]))


class TestCrashScore(unittest.TestCase):
    def test_rule(self):
        y = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0, 1], float)
        perfect = SX.crash_score(y, y, 0.25)
        self.assertEqual(perfect["brier_skill"], 1.0)
        self.assertTrue(perfect["passes"])
        const = SX.crash_score(np.full(10, 0.3), y, 0.3)        # the reference itself: skill 0, not > 0
        self.assertAlmostEqual(const["brier_skill"], 0.0)
        self.assertFalse(const["skill_ok"])
        self.assertTrue(const["calibration_ok"])
        self.assertFalse(const["passes"])
        sharp_off = SX.crash_score(np.where(y == 1, 0.95, 0.2), y, 0.6)   # skilful but 0.155 too high on average
        self.assertGreater(sharp_off["brier_skill"], 0)
        self.assertFalse(sharp_off["calibration_ok"])
        self.assertFalse(sharp_off["passes"])
        self.assertIsNone(SX.crash_score([], [], 0.2)["passes"])

    def test_frozen_implied_p(self):
        rows = hurdle_rows()
        sealed = SX.seal([r for r in rows if r["device"] != "rtx5070"], "rtx5070", variant="frozen", describe=())
        ers, _, _ = P._fa([r for r in rows if r["device"] == "orin-nano-cpu"])
        p, kind = SX.crash_probability(sealed, ers)
        self.assertEqual(kind, "implied")
        self.assertTrue(set(np.unique(p)) <= {0.0, 1.0})
        lp = SX.VARIANTS["frozen"].predict(sealed, ers)
        np.testing.assert_array_equal(p, (lp >= math.log(5.0) - 1e-12).astype(float))

    def test_hurdle_crash_score_on_the_cliff(self):
        """A held-out unit at Lambda 2.5 crashes often: the hurdle's p passes, frozen's implied p is a description."""
        rows = hurdle_rows(lam_held=2.5)
        before = [r for r in rows if r["device"] != "rtx5070"]
        hu = SX.score(rows, SX.seal(before, "rtx5070", variant="hurdle", describe=()), n_boot=200)
        fr = SX.score(rows, SX.seal(before, "rtx5070", variant="frozen", describe=()), n_boot=200)
        c = hu["crash"]
        self.assertGreater(c["n_crashed"], 10)
        self.assertEqual(c["p_kind"], "model")
        self.assertEqual(hu["crash_verdict"], "crash prediction holds", c)
        self.assertGreater(c["brier_skill"], 0)
        self.assertLessEqual(c["calibration_gap"], 0.10)
        self.assertEqual(fr["crash"]["p_kind"], "implied")
        self.assertTrue(fr["crash_verdict"].endswith("(implied p: a description)"))
        self.assertEqual(hu["role"], "primary")
        self.assertEqual(fr["role"], "comparison")


class TestStages(unittest.TestCase):
    def test_esc2_refused_until_a5_is_frozen(self):
        rows = [r for r in l1_rows(seed=2, difficulty=0.0) if r["device"] != "pi5"]
        with self.assertRaises(ValueError):
            SX.seal(rows, "pi5", stage="esc2")
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            SX.main(["seal", "--stage", "esc2", "--held-out", "pi5", "--no-traces", "--out-dir", d])

    def test_a_registered_track_uses_its_own_rows(self):
        """A stand-in esc2 track (the v1 pilot hashes as its training grids, a made-up laptop grid): training rows
        come from its grids only, its seal is refused by its own laptop rows, and v1 laptop rows are only reported."""
        v1 = l1_rows(seed=2, difficulty=0.0)
        fake = SX.Stage("esc2", "test track", {h: n for h, n in P.GRIDS.items() if n.startswith("pilot_")},
                        {"abcabcabcabc": "esc2_laptop_gpu"}, {"rtx5070": "esc2_laptop_gpu"}, {})
        v1_laptop = a6_row("v1lap", "rtx5070", S=256)
        with mock.patch.dict(SX.STAGES, {"esc2": fake}):
            rec = SX.seal([r for r in v1 if r["device"] != "pi5"] + [v1_laptop], "rtx5070", stage="esc2",
                          describe=())
            self.assertEqual(rec["stage"], "esc2")
            self.assertEqual(rec["seen_other_track_rows"], ["v1lap"])
            self.assertEqual(rec["n_train"], 72)
            flown = dict(v1_laptop, run_id="e1")
            flown["notes"] = flown["notes"].replace(A6_HASH["pilot_laptop_gpu"], "abcabcabcabc")
            with self.assertRaises(ValueError):
                SX.seal(v1 + [flown], "rtx5070", stage="esc2", describe=())
            got, _ = SX.heldout_rows([flown], "rtx5070", "jepa_p2", stage="esc2")
            self.assertEqual([r["run_id"] for r in got], ["e1"])
        with self.assertRaises(ValueError):        # on v1 the v1 laptop row is too late (A3's rule)
            SX.seal([r for r in v1 if r["device"] != "pi5"] + [v1_laptop], "rtx5070", describe=())


class TestA6Rows(unittest.TestCase):
    def _rows(self):
        rows = [r for r in l1_rows(seed=2, difficulty=0.0)]
        return rows

    def test_a6_rows_selected_and_never_in_v1(self):
        rows = self._rows() + [a6_row("x1", "rtx5070", S=256, lam=0.9, y=0.6), a6_row("x2", "laptop-cpu", S=256)]
        got, _ = SX.heldout_rows(rows, "rtx5070", "jepa_p2")
        self.assertEqual([r["run_id"] for r in got], ["x1"])
        self.assertNotIn("x1", {r["run_id"] for r in P._l1_rows(rows, "sweep", "jepa_p2")})
        self.assertIsNone(P.grid_of(rows[-1]))

    def test_refusals(self):
        before = [r for r in self._rows() if r["device"] != "pi5"]
        SX.seal(before, "rtx5070", describe=())                        # no laptop row yet: fine
        flown = a6_row("x1", "rtx5070", model="exact")
        with self.assertRaises(ValueError):
            SX.seal(before + [flown], "rtx5070")
        untagged = dict(flown, notes=flown["notes"].replace("prereg=v1", "prereg=v0"))
        with self.assertRaises(ValueError):                          # any row of its A6 grid blocks the seal
            SX.seal(before + [untagged], "rtx5070")
        with self.assertRaises(ValueError):
            SX.seal(before, "rtx5070", train_units=("orin-nano", "rtx5070"))
        with self.assertRaises(ValueError):
            SX.seal(before, "rtx5080")
        with self.assertRaises(ValueError):
            SX.seal(before, "rtx5070", variant="nope")

    def test_exploratory_rows_reported_not_fitted(self):
        before = [r for r in self._rows() if r["device"] != "pi5"]
        ex = dict(row("dp1", grid="pilot_pi5", device="rtx5070", S=256, lam=0.9, y=1.5, mode="default-perf"))
        ex["notes"] = "config=live_exact.yaml; protocol=devpoint-v0; crashed=0"
        rec = SX.seal(before + [ex], "rtx5070", describe=())
        seen = rec["exploratory_seen_not_in_fit"]
        self.assertEqual(seen["by_mode"]["default-perf"]["run_ids"], ["dp1"])
        self.assertNotIn("dp1", rec["train_run_ids"])

    def test_description_model_drops_a_constant_regressor(self):
        rows = [dict(r, model="exact", run_id=r["run_id"] + "e", miss_rate="1.0") for r in self._rows()
                if r["device"] != "pi5"]
        rec = SX.seal([r for r in self._rows() if r["device"] != "pi5"] + rows, "rtx5070")
        self.assertEqual(rec["description"]["exact"]["features_dropped"], ["m"])
        self.assertEqual(rec["description"]["exact"]["fit"]["names"], ["intercept", "log_B", "log_lambda"])

    def test_cli_writes_one_file_per_variant_and_refuses_overwrite(self):
        before = [r for r in self._rows() if r["device"] != "pi5"]
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "m.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(before[0]))
                w.writeheader()
                w.writerows(before)
            argv = ["seal", "--manifest", str(man), "--held-out", "rtx5070", "--no-traces", "--out-dir", d]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SX.main(argv), 0)
            self.assertEqual(sorted(p.name for p in Path(d).glob("a6_*")),
                             ["a6_v1_rtx5070_frozen_sealed.json", "a6_v1_rtx5070_hurdle_sealed.json"])
            with self.assertRaises(SystemExit):
                SX.main(argv)


class TestA6Grids(unittest.TestCase):
    def test_grids(self):
        from latmpc.config import config_hash
        from latmpc.sweep import load_grid
        from tests.test_prereg_configs import hash_table
        table = hash_table()
        pi5 = yaml.safe_load((LM / "configs/prereg/pilot_pi5.yaml").read_text())
        orin = yaml.safe_load((LM / "configs/prereg/pilot_orin_gpu.yaml").read_text())
        for h, name in SX.A6_GRIDS.items():
            p = LM / "configs" / "prereg" / f"{name}.yaml"
            with self.subTest(grid=name):
                raw = yaml.safe_load(p.read_text())
                g = load_grid(p)
                self.assertEqual(g.hash, h)
                self.assertEqual(config_hash(raw), h)
                self.assertEqual(len(g.jobs), SX.A6_GRID_JOBS[name])
                self.assertEqual(table[f"{name}.yaml"], (h, hashlib.sha256(p.read_bytes()).hexdigest(), 60))
                self.assertEqual((LM / "configs" / "sweep" / f"{name}.yaml").read_bytes(), p.read_bytes())
                for ax in ("model", "policy", "clock", "contention", "ref", "seed"):
                    self.assertEqual(raw["axes"][ax], pi5["axes"][ax], ax)
                self.assertEqual(raw["axes"]["model"], orin["axes"]["model"])     # jepa_p2 with CUDA graphs
                self.assertEqual(raw["set"], {})
                self.assertEqual(g.base.resolve(), (LM / "configs/prereg/base_episode.yaml").resolve())

    @needs("traces/rtx5070", "traces/laptop-cpu")
    def test_device_axis_mirrors_the_nov21_fixed_clock_points(self):
        for unit, name in SX.A6_UNITS.items():
            raw = yaml.safe_load((LM / "configs" / "prereg" / f"{name}.yaml").read_text())
            (dev,) = raw["axes"]["device"]
            info = {}
            for line in (LM / "traces" / unit / "default-perf" / "run_info.txt").read_text().splitlines():
                k, sep, v = line.partition("=")
                if sep:
                    info[k] = v
            with self.subTest(unit=unit):
                self.assertEqual(dev["id"], unit)
                self.assertEqual(dev["set"]["device_name"], info["device"])
                self.assertEqual(dev["set"]["device_mode"], info["mode"])
                self.assertEqual(dev["set"]["device"], info["torch_device"])
                self.assertEqual(dev["set"]["sim_cpus"], json.loads(info["sim_cpus"]))
                self.assertEqual(dev["set"]["ctrl_cpus"], json.loads(info["ctrl_cpus"]))
                self.assertEqual(info["clocks"], "fixed")


if __name__ == "__main__":
    unittest.main()


class TestSlowPlantRule(unittest.TestCase):
    """A6's declared real-time rule: rows with wall/sim > 1.05 leave both rules; > 10 % of them: not scored."""

    def test_split(self):
        from latmpc.analysis import sealed_any as A
        mk = lambda i, w: {"run_id": f"r{i}", "notes": f"loop_unix0=100; loop_unix1={100 + 10 * w}; sweep_T_s=10"}
        kept, slow = A.split_slow_plant([mk(0, 1.0), mk(1, 1.049), mk(2, 1.2), mk(3, 0.6), {"run_id": "r4", "notes": ""}])
        self.assertEqual([r["run_id"] for r in kept], ["r0", "r1", "r3", "r4"])
        self.assertEqual(slow, [{"run_id": "r2", "wall_per_sim": 1.2}])


class TestCrashUninformative(unittest.TestCase):
    """A6 critic fix 1: a pass with <= 1 crash or max p < 0.05 reads "uninformative about the cliff"."""

    def test_readings(self):
        from latmpc.analysis.sealed_any import crash_score
        one = crash_score([0.01] * 30, [1] + [0] * 29, 0.12)
        self.assertTrue(one["passes"]); self.assertTrue(one["uninformative"])
        self.assertEqual(one["reading"], "few crashes predicted and observed: uninformative about the cliff")
        many = crash_score([0.4] * 29, [1] * 12 + [0] * 17, 0.12)
        self.assertFalse(many["uninformative"])
        self.assertEqual(many["reading"], "crash prediction holds" if many["passes"] else "crash prediction fails")
