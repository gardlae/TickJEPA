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


ESC2_HASH = {g: h for h, g in {**P.ESC2_GRIDS, **SX.ESC2_A6_GRIDS}.items()}
ESC2_OF = {"pilot_orin_gpu": "esc2_pilot_orin_gpu", "pilot_orin_cpu": "esc2_pilot_orin_cpu",
           "pilot_pi5": "esc2_pilot_pi5", "pilot_cloud_live": "esc2_pilot_cloud_live",
           "pilot_laptop_gpu": "esc2_pilot_laptop_gpu", "pilot_laptop_cpu": "esc2_pilot_laptop_cpu"}


def to_esc2(r, grid=None):
    """The same synthetic row on the A5 track: its v1 pilot (or v1 laptop) grid hash swapped for the esc2 copy's,
    or for ``grid``'s."""
    v1 = {**{h: g for h, g in P.GRIDS.items()}, **SX.A6_GRIDS}
    h = P.notes_of(r)["sweep_grid"]
    out = dict(r, run_id="e2-" + r["run_id"])
    out["notes"] = r["notes"].replace(f"sweep_grid={h}", f"sweep_grid={ESC2_HASH[grid or ESC2_OF[v1[h]]]}")
    return out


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
    def test_esc2_no_longer_refused_for_lack_of_grids(self):
        """Until A5's freeze ``--stage esc2`` refused (no training grids); A6's line of 2026-11-24 registers them,
        so the refusal left is the track's own (a unit that has flown it)."""
        st = SX.STAGES["esc2"]
        self.assertTrue(st.train_grids and st.a6_grids and st.a6_units)
        self.assertNotIn("not sealable", st.description)
        rows = [to_esc2(r) for r in l1_rows(seed=2, difficulty=0.0) if r["device"] != "pi5"]
        rec = SX.seal(rows, "pi5", stage="esc2", describe=())       # fine: the Pi has no esc2 row here
        self.assertEqual(rec["stage"], "esc2")
        with self.assertRaises(ValueError):                         # its own A5 rows make it too late
            SX.seal([to_esc2(r) for r in l1_rows(seed=2, difficulty=0.0)], "pi5", stage="esc2", describe=())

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
        rows = [dict(r, model="exact", run_id=r["run_id"] + "e", miss_rate="1.0",
                     # another model is another sweep key (prereg.confirmatory keeps the first row per key, D-068)
                     notes=r["notes"].replace(f"sweep_key=k{r['run_id']}", f"sweep_key=k{r['run_id']}e"))
                for r in self._rows() if r["device"] != "pi5"]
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


# planted hinge surface: the survivors' log RMSE is flat at H_FLOOR while Lambda <= 1 and rises by H_SLOPE per unit
# of log Lambda above it; crashes follow the hurdle's planted logit C_TRUE
H_FLOOR, H_SLOPE = math.log(0.6), 0.18
H_LAM = {"orin-nano": 0.5, "cloud-x86": 1.3, "pi5": 2.0, "orin-nano-cpu": 12.0, "rtx5070": 0.3}


def hinge_rows(seed=0, n_seeds=10, refs=("gp0", "gp1", "gp2", "gp3", "gp4"), noise=0.05):
    rng = np.random.default_rng(seed)
    out = []
    for u, lam0 in H_LAM.items():
        for S in (64, 128, 256, 512):
            for ref in refs:
                for s in range(n_seeds):
                    lam = lam0 * (S / 256) ** 0.5 * math.exp(rng.normal(0, 0.3))
                    m = float(np.clip(0.3 * math.log(lam) + 0.2 + rng.normal(0, 0.1), 0, 1))
                    x = np.array([1.0, math.log(S * 10), math.log(lam), m])
                    crashed = rng.random() < 1 / (1 + math.exp(-x @ C_TRUE))
                    mu = H_FLOOR + H_SLOPE * max(0.0, math.log(lam))
                    y = 9.0 if crashed else min(math.exp(mu + rng.normal(0, noise)), 4.9)
                    kw = dict(S=S, lam=lam, m=m, y=y, ref=ref, seed=s, crashed=int(crashed))
                    rid = f"{u}-S{S}-{ref}-{s}"
                    out.append(row(rid, grid=V1_GRID[u], device=u, **kw) if u in V1_GRID else a6_row(rid, u, **kw))
    return out


def stand_in_esc2():
    """An esc2 track for tests: the v1 pilot hashes as training grids, the v1 laptop grids as its laptop grids."""
    return SX.Stage("esc2", "test track", {h: n for h, n in P.GRIDS.items() if n.startswith("pilot_")},
                    dict(SX.A6_GRIDS), dict(SX.A6_UNITS), {})


class TestHinge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = hinge_rows()
        cls.before = [r for r in cls.rows if r["device"] != "rtx5070"]
        with mock.patch.dict(SX.STAGES, {"esc2": stand_in_esc2()}):
            cls.sealed = {v: SX.seal(cls.before, "rtx5070", variant=v, describe=(), stage="esc2")
                          for v in ("frozen", "hurdle", "hinge")}
            cls.scores = {v: SX.score(cls.rows, s, n_boot=300) for v, s in cls.sealed.items()}

    def test_recovers_the_slope_above_the_knee_and_the_flat_part_is_flat(self):
        f = self.sealed["hinge"]["fit"]
        self.assertEqual(f["survivor"]["names"], ["intercept", "max0_log_lambda"])
        self.assertEqual(f["survivor"]["knee_log_lambda"], 0.0)
        np.testing.assert_allclose(f["survivor"]["coef"], [H_FLOOR, H_SLOPE], atol=0.02)
        self.assertTrue(f["crash"]["converged"])
        self.assertEqual(f["resid_ddof"], 4 + 2)
        rows = [SX._rowx(B, lam, m) for B in (640.0, 5120.0) for lam in (0.05, 0.2, 0.6, 1.0) for m in (0.0, 0.5)]
        _, mu = SX._hinge_parts(f, rows)
        np.testing.assert_array_equal(mu, np.full(len(rows), f["survivor"]["coef"][0]))   # flat below the knee
        _, mu_hi = SX._hinge_parts(f, [SX._rowx(640.0, lam, 0.0) for lam in (math.e, math.e ** 2)])
        self.assertAlmostEqual(float(mu_hi[1] - mu_hi[0]), f["survivor"]["coef"][1], places=12)

    def test_crash_part_is_the_hurdles(self):
        hu, hi = self.sealed["hurdle"]["fit"]["crash"], self.sealed["hinge"]["fit"]["crash"]
        self.assertEqual(hi, hu)

    def test_score_like_the_other_variants(self):
        sc, fr = self.scores["hinge"], self.scores["frozen"]
        self.assertEqual(self.sealed["hinge"]["role"], "comparison (A6, registered for the A5 track only)")
        self.assertEqual(sc["role"], "comparison (A6, registered for the A5 track only)")
        self.assertEqual(sc["stage"], "esc2")
        self.assertTrue(sc["coefficients_reproduced"])
        self.assertEqual(sc["test"]["sigma_pair"], fr["test"]["sigma_pair"])   # the shared threshold
        self.assertIn("sigma_pair_own", sc["test"])
        self.assertEqual(sc["crash"]["p_kind"], "model")
        self.assertTrue(all("p_crash_mean" in c for c in sc["cells"]))
        self.assertEqual(sc["verdict"], "prediction holds", sc["test"])        # held out below the knee
        self.assertLess(abs(sc["test"]["bias"]), 0.1)
        self.assertGreater(abs(fr["test"]["bias"]), abs(sc["test"]["bias"]))
        bad = json.loads(json.dumps(self.sealed["hinge"]))
        bad["fit"]["survivor"]["coef"][1] += 0.01
        with self.assertRaises(ValueError):
            SX.score(self.rows, bad, n_boot=50)

    def test_predictions_never_exceed_the_cap(self):
        blk = self.sealed["hinge"]
        cap = math.log(env.FAILURE_PENALTY_M)
        tampered = json.loads(json.dumps(blk))
        tampered["fit"]["survivor"]["coef"] = [3.0, 2.0]                     # a survivor surface far above the cap
        for B in (10.0, 640.0, 5120.0, 1e6):
            for lam in (1e-3, 0.3, 1.0, 30.0, 1e4):
                for m in (0.0, 0.5, 1.0):
                    for b in (blk, tampered):
                        lp = SX.predict_log(b, B, lam, m)
                        self.assertLessEqual(lp, cap + 1e-12)
                        self.assertLessEqual(max(SX.interval(b, lp)), env.FAILURE_PENALTY_M)

    def test_v1_seal_refused(self):
        for kw in ({}, {"stage": "v1"}):
            with self.assertRaises(ValueError) as cm:
                SX.seal(self.before, "rtx5070", variant="hinge", describe=(), **kw)
            self.assertIn("hinge was chosen after the v1 data", str(cm.exception))
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "m.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(self.before[0]))
                w.writeheader()
                w.writerows(self.before)
            with self.assertRaises(SystemExit) as cm:
                SX.main(["seal", "--manifest", str(man), "--held-out", "rtx5070", "--variant", "hinge",
                         "--no-traces", "--out-dir", d])
            self.assertIn("hinge was chosen after the v1 data", str(cm.exception))
            self.assertEqual(list(Path(d).glob("a6_*")), [])

    def test_default_variants_per_stage(self):
        self.assertEqual(SX.default_variants("v1"), ["frozen", "hurdle"])
        self.assertEqual(SX.default_variants("esc2"), ["frozen", "hinge", "hurdle"])
        # twocause, budget_rate, simcal: never sealed (retrodiction only)
        self.assertEqual(sorted(SX.VARIANTS), ["budget_rate", "frozen", "hinge", "hurdle", "simcal", "twocause"])
        self.assertEqual(SX.retro_variants(), ["budget_rate", "simcal", "twocause"])
        self.assertIsNone(SX.refusal("hinge", "esc2"))
        self.assertIsNone(SX.refusal("hurdle", "v1"))
        self.assertEqual(SX.PRIMARY_VARIANT, "hurdle")


def manifest_prefix_bytes(sha: str) -> bytes:
    data = MANIFEST.read_bytes()
    h, pos = hashlib.sha256(), 0
    for line in data.splitlines(keepends=True):
        h.update(line)
        pos += len(line)
        if h.hexdigest() == sha:
            return data[:pos]
    raise AssertionError("no manifest prefix has the sealed sha256 (was manifest.csv rewritten?)")


A6_V1_SEALS = {v: LM / "results" / "prereg" / f"a6_v1_rtx5070_{v}_sealed.json" for v in ("frozen", "hurdle")}


@needs_run_log
@needs("traces/rtx5070")
@unittest.skipUnless(all(p.exists() for p in A6_V1_SEALS.values()), "A6 v1 rtx5070 seals missing")
class TestCommittedV1SealsUnchanged(unittest.TestCase):
    """Adding a variant leaves frozen and hurdle as sealed: the v1 rtx5070 seal recomputed into a temporary folder
    from the manifest prefix it sealed equals the committed files, except the time and the code sha256."""

    def test_recomputed_seal_equals_the_committed_one(self):
        committed = {v: json.loads(p.read_text(encoding="utf-8")) for v, p in A6_V1_SEALS.items()}
        c0 = committed["frozen"]
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "manifest.csv"
            man.write_bytes(manifest_prefix_bytes(c0["manifest_sha256"]))
            raw = P.read_manifest(man)
            traces = {m: SX.discover_traces("rtx5070", m, LM) for m in (P.PRIMARY_MODEL,) + tuple(SX.DESCRIPTION_MODELS)}
            for v, ref in committed.items():
                rec = SX.seal(raw, "rtx5070", variant=v, git_commit=ref["git_commit"], dirty=ref["dirty"],
                              manifest_sha256=hashlib.sha256(man.read_bytes()).hexdigest(), trace_base=LM,
                              traces=traces)
                out = Path(d) / SX.seal_name("rtx5070", v)
                out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
                got = json.loads(out.read_text(encoding="utf-8"))
                with self.subTest(variant=v):
                    for k in ("sealed_utc", "code_sha256"):
                        got.pop(k)
                        ref = {kk: vv for kk, vv in ref.items() if kk != k}
                    self.assertEqual(got, ref)


# planted two-cause crash surface (noisy-OR): a budget cause on log B and a deadline cause on max(0, log Lambda), m
T_TRUE = (12.0, -2.0, -3.0, 1.5, 1.0)
T_SURV = math.log(0.6)


def twocause_ers(n=4000, seed=0):
    """EpisodeRows with B log-uniform in [400, 6000], Lambda log-uniform in [0.05, 50], m uniform: a crash (5 m)
    with the planted noisy-OR probability, else exp(T_SURV + noise)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        B, lam, m = math.exp(rng.uniform(math.log(400), math.log(6000))), math.exp(rng.uniform(-3.0, 3.9)), rng.random()
        Xa, Xb = np.array([[1.0, math.log(B)]]), np.array([[1.0, max(0.0, math.log(lam)), m]])
        crashed = bool(rng.random() < SX.noisy_or_p(T_TRUE, Xa, Xb)[0])
        y = env.FAILURE_PENALTY_M if crashed else math.exp(T_SURV + rng.normal(0, 0.1))
        out.append(env.EpisodeRow(run_id=f"t{i}", device="u", seed=str(i % 10), cell=(), B=B, lam=lam, m=m, y=y,
                                  crashed=crashed))
    return out


EXPL = LM / "results" / "exploratory"
COMMITTED_SEALS = sorted((LM / "results" / "prereg").glob("a6_*_sealed.json"))
# Scored before the D-067 key n_test_excluded_outside_protocol existed (it is 0 there): the only difference.
OLDER_SCORE_FORMAT = {"a6_v1_rtx5070_frozen", "a6_v1_rtx5070_hurdle"}


class TestTwoCause(unittest.TestCase):
    """twocause (exploratory, post hoc, 2026-11-25): recovers a planted two-cause surface, ignores Lambda below 1,
    is never sealed, and is only fitted by ``retrodict``; registering it changes no committed score."""

    @classmethod
    def setUpClass(cls):
        cls.ers = twocause_ers()
        cls.fit = SX._twocause_fit(cls.ers, "base")

    def test_recovers_both_causes(self):
        c = self.fit["crash"]
        self.assertTrue(c["converged"])
        self.assertEqual(c["ridge"], 0.0)                         # not separated: no ridge
        self.assertEqual(c["names"], list(SX.TWOCAUSE_CRASH_NAMES))
        np.testing.assert_allclose(c["coef"], T_TRUE, rtol=0.25, atol=0.3)
        surv = [r for r in self.ers if not r.crashed]
        self.assertAlmostEqual(self.fit["survivor"]["coef"][0], float(np.mean(np.log([r.y for r in surv]))), 12)
        self.assertIn("coef", self.fit["hurdle_survivor_for_comparison"])
        self.assertEqual(self.fit["resid_ddof"], 6)
        # at a fast unit (Lambda 0.3) with a small budget the planted budget cause sets p; twocause finds it, and
        # does better there than the single logistic (hurdle's crash part) on the same rows
        blk = {"variant": "twocause", "fit": self.fit}
        hb = {"variant": "hurdle", "fit": SX._hurdle_fit(self.ers, "base")}
        probe = [SX._rowx(640.0, 0.3, 0.0)]
        truth = SX.noisy_or_p(T_TRUE, *SX._twocause_X(probe))[0]
        err2 = abs(SX._twocause_p_crash(blk, probe)[0] - truth)
        self.assertLess(err2, 0.05)
        self.assertGreater(abs(SX._hurdle_p_crash(hb, probe)[0] - truth), err2)

    def test_gradient_and_hessian_match_finite_differences(self):
        Xa, Xb = SX._twocause_X(self.ers[:300])
        y = SX._crash_flag(self.ers[:300])
        th = np.array([5.0, -1.0, -2.0, 1.0, 0.5])
        _, g, H = SX._noisy_or_terms(th, Xa, Xb, y, 0.0)
        h = 1e-6
        for k in range(5):
            e = np.zeros(5)
            e[k] = h
            lp, gp, _ = SX._noisy_or_terms(th + e, Xa, Xb, y, 0.0)
            lm, gm, _ = SX._noisy_or_terms(th - e, Xa, Xb, y, 0.0)
            self.assertAlmostEqual(g[k], (lp - lm) / (2 * h), delta=1e-4 * max(1.0, abs(g[k])))
            np.testing.assert_allclose(H[:, k], (gp - gm) / (2 * h), rtol=1e-4, atol=1e-3)

    def test_deterministic(self):
        again = SX._twocause_fit(self.ers, "base")
        self.assertEqual(again["crash"]["coef"], self.fit["crash"]["coef"])

    def test_invariant_to_lambda_below_one(self):
        blk = {"variant": "twocause", "fit": self.fit}
        for B in (640.0, 5120.0):
            for m in (0.0, 0.4):
                rows = [SX._rowx(B, lam, m) for lam in (1e-3, 0.05, 0.2, 0.6, 0.999, 1.0)]
                p, lp = SX._twocause_p_crash(blk, rows), SX._twocause_predict(blk, rows)
                np.testing.assert_array_equal(p, np.full(len(rows), p[0]))
                np.testing.assert_array_equal(lp, np.full(len(rows), lp[0]))
                self.assertGreater(SX._twocause_p_crash(blk, [SX._rowx(B, math.e ** 2, m)])[0], p[0])
                self.assertLessEqual(float(lp.max()), math.log(env.FAILURE_PENALTY_M) + 1e-12)

    def test_refused_by_seal_on_every_track_and_not_a_default(self):
        rows = hurdle_rows(n_seeds=2)
        before = [r for r in rows if r["device"] != "rtx5070"]
        for st in ("v1", "esc2"):
            self.assertIn("retrodict", SX.refusal("twocause", st))
            self.assertNotIn("twocause", SX.default_variants(st))
        self.assertEqual(SX.default_variants("v1"), ["frozen", "hurdle"])
        self.assertEqual(SX.default_variants("esc2"), ["frozen", "hinge", "hurdle"])
        with mock.patch.dict(SX.STAGES, {"esc2": stand_in_esc2()}):
            for st in ("v1", "esc2"):
                with self.assertRaises(ValueError) as cm:
                    SX.seal(before, "rtx5070", variant="twocause", describe=(), stage=st)
                self.assertIn("chosen after the laptop", str(cm.exception))
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "m.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(before[0]))
                w.writeheader()
                w.writerows(before)
            with self.assertRaises(SystemExit) as cm:
                SX.main(["seal", "--manifest", str(man), "--held-out", "rtx5070", "--variant", "twocause",
                         "--no-traces", "--out-dir", d])
            self.assertIn("chosen after the laptop", str(cm.exception))
            self.assertEqual(list(Path(d).glob("a6_*")), [])

    def test_retrodict_writes_a_post_hoc_file(self):
        rows = hurdle_rows(n_seeds=4)
        before = [r for r in rows if r["device"] != "rtx5070"]
        with mock.patch.dict(SX.STAGES, {"esc2": stand_in_esc2()}), tempfile.TemporaryDirectory() as d:
            sealed = SX.seal(before, "rtx5070", variant="hurdle", describe=(), stage="esc2")
            sp = Path(d) / "a6_esc2_rtx5070_hurdle_sealed.json"
            sp.write_text(json.dumps(sealed, indent=1) + "\n", encoding="utf-8")
            sc = SX.score(rows, sealed, n_boot=100)
            (Path(d) / "a6_esc2_rtx5070_hurdle_score.json").write_text(json.dumps(sc, indent=1, sort_keys=True) + "\n")
            man = Path(d) / "m.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            out = Path(d) / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SX.main(["retrodict", "--sealed", str(sp), "--manifest", str(man),
                                          "--out-dir", str(out)]), 0)
            files = list(out.glob("*"))
            self.assertEqual([p.name for p in files], ["a6_esc2_rtx5070_hurdle_twocause_retro.json"])
            rec = json.loads(files[0].read_text())
            self.assertIs(rec["exploratory"], True)
            self.assertIs(rec["post_hoc"], True)
            self.assertEqual(rec["source_seal_sha256"], hashlib.sha256(sp.read_bytes()).hexdigest())
            self.assertEqual(rec["variant"], "twocause")
            self.assertEqual(rec["train_run_ids"], sealed["train_run_ids"])
            self.assertEqual(rec["run_ids"], sc["run_ids"])
            self.assertTrue(rec["committed_score_same_rows"])
            self.assertEqual(rec["sealed_comparison"]["test"], sc["test"])
            self.assertEqual(rec["test"]["sigma_pair"], sc["test"]["sigma_pair"])    # the shared threshold
            self.assertIn("post hoc", rec["verdict"])
            self.assertTrue(all("p_crash_mean" in c for c in rec["cells"]))
            for k in ("fit", "crash", "test"):
                self.assertIn(k, rec)
            bad = dict(sc, run_ids=sc["run_ids"][1:])          # a committed score with other rows is refused
            with self.assertRaises(ValueError):
                SX.retrodict(rows, sealed, committed_score=bad, n_boot=50)

    @needs_run_log
    @unittest.skipUnless(COMMITTED_SEALS, "no committed A6 seals")
    def test_every_committed_score_reproduces(self):
        """Each committed A6 score re-scored from its seal, compared byte for byte (the two v1 rtx5070 scores
        predate the n_test_excluded_outside_protocol key, 0 there: equal without it)."""
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            for sp in COMMITTED_SEALS:
                stem = sp.name[: -len("_sealed.json")]
                self.assertEqual(SX.main(["score", "--sealed", str(sp), "--out", d]), 0)
                got, ref = (Path(d) / f"{stem}_score.json").read_bytes(), (sp.parent / f"{stem}_score.json").read_bytes()
                with self.subTest(score=stem):
                    if stem not in OLDER_SCORE_FORMAT:
                        self.assertEqual(got, ref)
                        continue
                    self.assertNotEqual(got, ref)
                    g = json.loads(got)
                    self.assertEqual(g.pop("n_test_excluded_outside_protocol"), 0)
                    for blk in g["description"].values():
                        self.assertEqual(blk.pop("n_test_excluded_outside_protocol"), 0)
                    self.assertEqual(g, json.loads(ref))

    @unittest.skipUnless(list(EXPL.glob("*_retro.json")), "no committed retrodictions")
    def test_committed_retrodictions_name_their_seal(self):
        files = sorted(EXPL.glob("*_retro.json"))
        self.assertTrue(files)
        for p in files:
            rec = json.loads(p.read_text(encoding="utf-8"))
            with self.subTest(file=p.name):
                self.assertIs(rec["exploratory"], True)
                self.assertIs(rec["post_hoc"], True)
                self.assertTrue(rec["committed_score_same_rows"])
                self.assertIn(rec["variant"], SX.retro_variants())
                src = LM / "results" / "prereg" / rec["source_seal"]
                self.assertEqual(SX.retro_name(src, rec["variant"]), p.name)
                self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), rec["source_seal_sha256"])


# --------------------------------------------------------------------------- budget_rate and simcal (2026-11-25)

SIM_HASH = {g: h for h, g in SX.SIMCAL_GRIDS.items()}
T_SIM = (12.0, -2.0, -3.0, 1.5, 1.0)     # the planted two-cause surface of the simulation rows (= T_TRUE)


def sim_row(run_id, stage, grid, **kw):
    """A simulation row of the cliff grids: no prereg=v1, notes exploratory=sim-cliff; track=<stage>; sweep_grid of
    ``grid`` (a configs/exploratory/cliff_* name), device sim-cpu."""
    r = row(run_id, grid="pilot_pi5", device=kw.pop("device", SX.SIMCAL_DEVICE), **kw)
    h = P.notes_of(r)["sweep_grid"]
    r["notes"] = (r["notes"].replace("prereg=v1; ", "").replace(f"sweep_grid={h}", f"sweep_grid={SIM_HASH[grid]}")
                  + f"; exploratory=sim-cliff; track={stage}; cause=test")
    return r


def sim_rows(stage="esc2", seed=1, n_seeds=30, lams=(0.0, 0.5, 1.0, 2.0, 3.0)):
    """Planted simulation rows on the four fixed budgets: zero-delay rows (Lambda 0, m 0) and delayed rows (log
    Lambda in ``lams``), crashing with the noisy-OR probability of T_SIM; the samples grid for Lambda 0, the
    lambda grid otherwise."""
    rng = np.random.default_rng(seed)
    out = []
    for S in (64, 128, 256, 512):
        for ll in lams:
            lam = 0.0 if ll == 0.0 else math.exp(ll + rng.normal(0, 0.05))
            for ref in ("lem0", "lem1"):
                for s in range(n_seeds):
                    m = 0.0 if lam == 0.0 else float(np.clip(0.3 * math.log(lam) + 0.2 + rng.normal(0, 0.1), 0, 1))
                    Xa = np.array([[1.0, math.log(S * 10)]])
                    Xb = np.array([[1.0, max(0.0, math.log(max(lam, env.LAMBDA_FLOOR))), m]])
                    crashed = bool(rng.random() < SX.noisy_or_p(T_SIM, Xa, Xb)[0])
                    y = 9.0 if crashed else math.exp(math.log(0.9) + rng.normal(0, 0.1))
                    grid = f"cliff_samples_const0_{stage}" if lam == 0.0 else "cliff_lambda_const_esc2"
                    out.append(sim_row(f"sim-{stage}-S{S}-l{ll}-{ref}-{s}", stage, grid, S=S, lam=lam, m=m, y=y,
                                       ref=ref, seed=s, crashed=int(crashed)))
    return out


class TestBudgetRate(unittest.TestCase):
    """budget_rate (the critic's baseline): the Laplace-smoothed crash fraction per rounded B level of the fit rows,
    an off-level B mapped to the nearest level in log B; never sealed."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3)
        cls.ers = []
        for B, crashed in ((640, 5), (1280, 2), (2560, 0), (5120, 0)):
            for i in range(10):
                c = i < crashed
                cls.ers.append(env.EpisodeRow(run_id=f"b{B}-{i}", device="u", seed=str(i), cell=(), B=float(B),
                                              lam=float(rng.uniform(0.2, 5)), m=float(rng.random()),
                                              y=env.FAILURE_PENALTY_M if c else math.exp(rng.normal(0, 0.1)),
                                              crashed=c))
        cls.fit = SX._budget_rate_fit(cls.ers, "base")

    def test_recovers_the_planted_per_budget_rates(self):
        c = self.fit["crash"]
        self.assertEqual(c["levels_B"], [640, 1280, 2560, 5120])
        self.assertEqual(c["n"], [10, 10, 10, 10])
        self.assertEqual(c["crashed"], [5, 2, 0, 0])
        np.testing.assert_allclose(c["p"], [6 / 12, 3 / 12, 1 / 12, 1 / 12])
        self.assertEqual(c["n_crashed"], 7)
        surv = [r for r in self.ers if not r.crashed]
        self.assertAlmostEqual(self.fit["survivor"]["coef"][0], float(np.mean(np.log([r.y for r in surv]))), 12)
        self.assertEqual(self.fit["resid_ddof"], 5)
        blk = {"variant": "budget_rate", "fit": self.fit}
        # the fit rows map to their own level, whatever Lambda and m
        np.testing.assert_allclose(SX._budget_rate_p_crash(blk, self.ers), [c["p"][k] for k in range(4) for _ in range(10)])
        self.assertTrue(SX._budget_rate_same_fit(SX._budget_rate_fit(self.ers, "base"), self.fit))

    def test_off_level_B_maps_to_the_nearest_level_in_log_B(self):
        blk = {"variant": "budget_rate", "fit": self.fit}
        p = self.fit["crash"]["p"]
        probes = [(800.0, p[0]), (1000.0, p[1]), (1900.0, p[2]), (3700.0, p[3]), (100.0, p[0]), (1e6, p[3]),
                  (math.sqrt(640.0 * 1280.0) * 1.001, p[1]),      # just above the geometric midpoint: the upper level
                  (math.sqrt(640.0 * 1280.0) * 0.999, p[0])]      # just below it: the lower level
        self.assertEqual(list(SX._nearest_level([640, 1280, 2560, 5120], [SX._rowx(1800.0, 1.0, 0.0)])), [1])  # < 1810
        for B, want in probes:
            rows = [SX._rowx(B, lam, m) for lam in (0.0, 0.3, 30.0) for m in (0.0, 0.9)]
            np.testing.assert_allclose(SX._budget_rate_p_crash(blk, rows), np.full(len(rows), want))
            lp = SX._budget_rate_predict(blk, rows)
            np.testing.assert_array_equal(lp, np.full(len(rows), lp[0]))
            self.assertLessEqual(float(lp.max()), math.log(env.FAILURE_PENALTY_M) + 1e-12)
        self.assertEqual(SX.predict_log(blk, 640.0, 1.0, 0.0), float(SX._budget_rate_predict(blk, [SX._rowx(640.0, 1.0, 0.0)])[0]))

    def test_refused_everywhere_and_not_a_default(self):
        for st in ("v1", "esc2"):
            self.assertIn("retrodict", SX.refusal("budget_rate", st))
            self.assertNotIn("budget_rate", SX.default_variants(st))
        self.assertFalse(SX.VARIANTS["budget_rate"].ridged)
        self.assertIsNone(SX.VARIANTS["budget_rate"].fit_rows)


class TestSimcal(unittest.TestCase):
    """simcal: twocause's form fitted on the track's simulation rows (exploratory=sim-cliff; track=<stage>; device
    sim-cpu), never on the seal's LIVE rows; survivor constant from the seal's training LIVE survivors."""

    @classmethod
    def setUpClass(cls):
        cls.live = hurdle_rows(n_seeds=4)
        cls.before = [r for r in cls.live if r["device"] != "rtx5070"]
        cls.sim = sim_rows("esc2")
        cls.decoys = [                                            # planted rows simcal must ignore
            sim_row("decoy-track-v1", "v1", "cliff_samples_const0_v1", S=64, lam=0.0, crashed=1, y=9.0),
            sim_row("decoy-dirty", "esc2", "cliff_samples_const0_esc2", S=64, lam=0.0, crashed=1, y=9.0, dirty="true"),
            sim_row("decoy-model", "esc2", "cliff_samples_const0_esc2", S=64, lam=0.0, crashed=1, y=9.0, model="exact"),
            sim_row("decoy-device", "esc2", "cliff_samples_const0_esc2", S=64, lam=0.0, crashed=1, y=9.0,
                    device="rtx5070"),
            dict(sim_row("decoy-kind", "esc2", "cliff_samples_const0_esc2", S=64, lam=0.0, crashed=1, y=9.0),
                 kind="timing"),
        ]
        cls.rows = cls.live + cls.sim + cls.decoys
        with mock.patch.dict(SX.STAGES, {"esc2": stand_in_esc2()}):
            cls.sealed = SX.seal(cls.before, "rtx5070", variant="hurdle", describe=(), stage="esc2")
            cls.committed = SX.score(cls.rows, cls.sealed, n_boot=100)

    def test_fit_rows_are_the_tracks_sim_rows_only(self):
        got = SX.VARIANTS["simcal"].fit_rows(self.rows, self.sealed)
        self.assertEqual(sorted(r["run_id"] for r in got), sorted(r["run_id"] for r in self.sim))
        self.assertEqual(sorted(r["run_id"] for r in SX.sim_rows(self.rows, "v1")), ["decoy-track-v1"])
        with self.assertRaises(ValueError) as cm:
            SX.VARIANTS["simcal"].fit_rows(self.live, self.sealed)         # a manifest without sim rows (today's)
        self.assertIn("no simulation rows on track esc2", str(cm.exception))
        self.assertIn("exploratory=sim-cliff", str(cm.exception))

    def test_fits_the_sim_rows_and_takes_the_survivor_constant_from_the_live_rows(self):
        with mock.patch.dict(SX.STAGES, {"esc2": stand_in_esc2()}):
            rec = SX.retrodict(self.rows, self.sealed, variant="simcal", committed_score=self.committed, n_boot=100)
        fit = rec["fit"]
        sim_ers, _, _ = P._fa(self.sim)
        live_ers, _, _ = P._fa([r for r in self.before if r["run_id"] in set(self.sealed["train_run_ids"])])
        # the crash part is the two-cause fit of the sim rows alone ...
        self.assertEqual(fit["crash"]["coef"], SX._twocause_crash_part(sim_ers)["coef"])
        self.assertEqual(fit["crash"]["ridge_mode"], "fallback")
        self.assertEqual(fit["n"], len(self.sim))
        self.assertEqual(fit["fit_rows"]["run_ids"], sorted(r["run_id"] for r in self.sim))
        self.assertEqual(fit["fit_rows"]["run_ids_sha256"], SA._ids_sha([r["run_id"] for r in self.sim]))
        self.assertIn("NOT the seal's training rows", fit["fit_rows"]["kind"])
        self.assertEqual(sorted(fit["fit_rows"]["by_grid"]), ["cliff_lambda_const_esc2", "cliff_samples_const0_esc2"])
        self.assertEqual(sum(g["n"] for g in fit["fit_rows"]["by_grid"].values()), len(self.sim))
        self.assertEqual(fit["fit_rows"]["by_grid"]["cliff_samples_const0_esc2"]["hash"], SIM_HASH["cliff_samples_const0_esc2"])
        # ... and not of the LIVE rows (a different planted surface)
        self.assertNotEqual(fit["crash"]["coef"], SX._twocause_crash_part(live_ers)["coef"])
        blk = {"variant": "simcal", "fit": fit}
        probe = [SX._rowx(640.0, 0.3, 0.0)]
        truth = SX.noisy_or_p(T_SIM, *SX._twocause_X(probe))[0]
        self.assertLess(abs(SX._twocause_p_crash(blk, probe)[0] - truth), 0.1)
        # the survivor constant is the seal's training LIVE survivors' mean; the sim survivors' is beside it
        self.assertAlmostEqual(fit["survivor"]["coef"][0],
                               float(np.mean(np.log([r.y for r in live_ers if r.crashed is not True]))), 12)
        self.assertEqual(fit["survivor"]["n_live"], len(live_ers))
        self.assertAlmostEqual(fit["sim_survivor_for_comparison"]["mean_log_rmse"],
                               float(np.mean(np.log([r.y for r in sim_ers if r.crashed is not True]))), 12)
        # the record keeps the seal's training rows (paired rule) and says where the fit rows came from
        self.assertEqual(rec["train_run_ids"], self.sealed["train_run_ids"])
        self.assertIn("simcal's own rows", rec["fit_rows_source"])
        self.assertIn("not on the seal's training rows", rec["note"])
        self.assertEqual(rec["run_ids"], self.committed["run_ids"])
        self.assertIs(rec["exploratory"], True)
        self.assertIs(rec["post_hoc"], True)
        for k in ("brier_ref_budget", "brier_skill_vs_budget_rate"):
            self.assertIn(k, rec["crash"])
        self.assertEqual(rec["crash"]["brier_ref_budget_levels"]["n"],      # the reference is the sim rows' budget rate
                         SX._budget_rate_crash_part(sim_ers)["n"])

    def test_refused_everywhere_and_needs_live_rows(self):
        for st in ("v1", "esc2"):
            self.assertIn("retrodict", SX.refusal("simcal", st))
            self.assertNotIn("simcal", SX.default_variants(st))
        with mock.patch.dict(SX.STAGES, {"esc2": stand_in_esc2()}):
            with self.assertRaises(ValueError) as cm:
                SX.seal(self.before, "rtx5070", variant="simcal", describe=(), stage="esc2")
            self.assertIn("never sealed", str(cm.exception))
        sim_ers, _, _ = P._fa(self.sim)
        with self.assertRaises(ValueError):
            SX._simcal_fit(sim_ers, "base")

    def test_retrodict_cli_writes_one_post_hoc_file_per_variant_and_records_the_ridge(self):
        with mock.patch.dict(SX.STAGES, {"esc2": stand_in_esc2()}), tempfile.TemporaryDirectory() as d:
            sp = Path(d) / "a6_esc2_rtx5070_hurdle_sealed.json"
            sp.write_text(json.dumps(self.sealed, indent=1) + "\n", encoding="utf-8")
            (Path(d) / "a6_esc2_rtx5070_hurdle_score.json").write_text(
                json.dumps(self.committed, indent=1, sort_keys=True) + "\n")
            man = Path(d) / "m.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(self.rows[0]))
                w.writeheader()
                w.writerows(self.rows)
            out = Path(d) / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                for v in ("twocause", "budget_rate", "simcal"):
                    self.assertEqual(SX.main(["retrodict", "--sealed", str(sp), "--manifest", str(man),
                                              "--variant", v, "--out-dir", str(out)]), 0)
                self.assertEqual(SX.main(["retrodict", "--sealed", str(sp), "--manifest", str(man), "--variant",
                                          "simcal", "--ridge", "0.001", "--out-dir", str(out / "ridge")]), 0)
                self.assertEqual(SX.main(["retrodict", "--sealed", str(sp), "--manifest", str(man), "--ridge",
                                          "0.001", "--out-dir", str(out / "ridge")]), 0)
                with self.assertRaises(ValueError) as cm:                    # budget_rate has no ridge
                    SX.main(["retrodict", "--sealed", str(sp), "--manifest", str(man), "--variant", "budget_rate",
                             "--ridge", "0.001", "--out-dir", str(out / "ridge")])
                self.assertIn("no ridge", str(cm.exception))
            self.assertEqual(sorted(p.name for p in out.glob("*.json")),
                             [f"a6_esc2_rtx5070_hurdle_{v}_retro.json" for v in ("budget_rate", "simcal", "twocause")])
            recs = {v: json.loads((out / f"a6_esc2_rtx5070_hurdle_{v}_retro.json").read_text())
                    for v in ("budget_rate", "simcal", "twocause")}
            by_id = {r["run_id"]: r for r in self.before}
            tr, _, _ = P._fa([by_id[i] for i in self.sealed["train_run_ids"]])     # the seal's order, as retrodict
            for v, rec in recs.items():
                with self.subTest(variant=v):
                    self.assertEqual(rec["variant"], v)
                    self.assertIs(rec["exploratory"], True)
                    self.assertIs(rec["post_hoc"], True)
                    self.assertTrue(rec["committed_score_same_rows"])
                    self.assertEqual(rec["source_seal_sha256"], hashlib.sha256(sp.read_bytes()).hexdigest())
                    self.assertEqual(rec["train_run_ids"], self.sealed["train_run_ids"])
                    self.assertEqual(rec["test"]["sigma_pair"], self.committed["test"]["sigma_pair"])
                    self.assertIn("post hoc", rec["verdict"])
                    self.assertTrue(all("p_crash_mean" in c for c in rec["cells"]))
                    c = rec["crash"]
                    self.assertIsNotNone(c["brier_ref_budget"])
                    self.assertAlmostEqual(c["brier_skill_vs_budget_rate"], 1 - c["brier"] / c["brier_ref_budget"], 12)
            # the budget_rate baseline's skill against itself is 0; its reference is its own crash part
            self.assertAlmostEqual(recs["budget_rate"]["crash"]["brier_skill_vs_budget_rate"], 0.0, 12)
            self.assertEqual(recs["budget_rate"]["crash"]["brier_ref_budget_levels"]["p"],
                             recs["budget_rate"]["fit"]["crash"]["p"])
            self.assertEqual(recs["budget_rate"]["fit"]["crash"]["levels_B"], [640, 1280, 2560, 5120])
            # twocause without --ridge: the fallback rule, the same fit as before (and the same reference rows)
            tc = recs["twocause"]
            self.assertEqual(tc["fit"]["crash"]["ridge_mode"], "fallback")
            direct = SX._twocause_fit(tr, "base")["crash"]
            np.testing.assert_allclose(tc["fit"]["crash"]["coef"], direct["coef"], rtol=0, atol=1e-9)
            self.assertEqual(tc["fit"]["crash"]["ridge"], direct["ridge"])
            self.assertEqual(tc["fit_rows_source"], "the seal's train_run_ids")
            self.assertEqual(tc["crash"]["brier_ref_budget_levels"]["n"], recs["budget_rate"]["fit"]["crash"]["n"])
            # --ridge: fixed, recorded, used
            for v in ("simcal", "twocause"):
                rr = json.loads((out / "ridge" / f"a6_esc2_rtx5070_hurdle_{v}_retro.json").read_text())
                self.assertEqual(rr["fit"]["crash"]["ridge_mode"], "fixed")
                self.assertEqual(rr["fit"]["crash"]["ridge"], 0.001)
                self.assertNotEqual(rr["fit"]["crash"]["coef"], recs[v]["fit"]["crash"]["coef"])
            # score never carries the retrodiction's keys
            for k in ("brier_ref_budget", "brier_skill_vs_budget_rate"):
                self.assertNotIn(k, self.committed["crash"])
            self.assertNotIn("ridge_mode", self.committed.get("fit", {}).get("crash", {}))
            self.assertNotIn("ridge_mode", self.sealed["fit"]["crash"])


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


class TestOutsideProtocol(unittest.TestCase):
    """D-067: the loaded pilot_laptop_cpu chunk (60 rows of 3cf82b61) is set aside by run ID."""

    @needs("results/prereg/a6_outside_protocol.json")
    def test_file_lists_the_chunk(self):
        from latmpc.analysis.sealed_any import outside_protocol_ids
        ids = outside_protocol_ids()
        self.assertEqual(len(ids), 60)


class TestEsc2Track(unittest.TestCase):
    """A6's line of 2026-11-24: the A5 track's training grids, laptop grids and training-row selection."""

    def test_registration(self):
        st = SX.STAGES["esc2"]
        self.assertEqual(sorted(st.train_grids.values()), sorted(["esc2_pilot_orin_gpu", "esc2_pilot_orin_cpu",
                                                                  "esc2_pilot_pi5", "esc2_pilot_cloud_live"]))
        self.assertEqual(tuple(st.train_grids.values()), P.stage_grids(P.ESC2, P.L1_GRIDS))   # prereg's L1 grids
        for h, n in st.train_grids.items():
            self.assertEqual(P.ESC2_GRIDS[h], n)
        self.assertFalse(set(st.train_grids.values()) & set(P.stage_grids(P.ESC2, P.L3_GRIDS)))
        self.assertFalse(set(st.train_grids.values()) & set(P.ESC2_REPLAY_GRIDS))
        self.assertEqual(st.a6_units, {"rtx5070": "esc2_pilot_laptop_gpu", "laptop-cpu": "esc2_pilot_laptop_cpu",
                                       "rtx5080": "esc2_pilot_rtx5080"})
        self.assertEqual(set(st.a6_grids.values()), set(st.a6_units.values()))
        self.assertEqual(st.a6_grids["903eba868730"], "esc2_pilot_rtx5080")
        self.assertEqual(st.trace_mode["rtx5070"], "default-perf")
        self.assertEqual(st.trace_mode["laptop-cpu"], "default-perf")
        self.assertEqual({n: SX.A6_GRID_JOBS[n] for n in st.a6_units.values()},
                         {"esc2_pilot_laptop_gpu": 120, "esc2_pilot_laptop_cpu": 60, "esc2_pilot_rtx5080": 90})
        self.assertFalse(set(st.a6_grids) & (set(P.GRIDS) | set(P.ESC_GRIDS) | set(P.ESC2_GRIDS) | set(SX.A6_GRIDS)))
        self.assertEqual(SX.default_variants("esc2"), ["frozen", "hinge", "hurdle"])
        self.assertEqual(SX.held_out_units("esc2")[-3:], ("rtx5070", "laptop-cpu", "rtx5080"))

    def test_a7_rtx5080_is_an_esc2_unit_only(self):
        """A7 (D-071 a): the RTX 5080 is held out on the A5 track with its own grid; the v1 track does not change."""
        self.assertIn("rtx5080", SX.held_out_units("esc2"))
        self.assertNotIn("rtx5080", SX.held_out_units("v1"))
        self.assertNotIn("rtx5080", SX.HELD_OUT_UNITS)
        self.assertNotIn("rtx5080", SX.A6_UNITS)
        self.assertNotIn("rtx5080", SX.TRACE_MODE)
        self.assertNotIn("rtx5080", SX.TRAIN_UNITS)                      # never a training unit
        with self.assertRaises(ValueError):
            SX._check_units("rtx5080", None, "v1")
        self.assertEqual(SX._check_units("rtx5080", None, "esc2"), tuple(SX.TRAIN_UNITS))
        # per-model trace mode: jepa_p2 was timed with CUDA graphs, exact (no graphs variant) in default
        self.assertEqual(SX.trace_mode_of("esc2", "rtx5080", "jepa_p2"), "default+cudagraphs")
        self.assertEqual(SX.trace_mode_of("esc2", "rtx5080", "exact"), "default")
        self.assertIsNone(SX.trace_mode_of("esc2", "rtx5080", "pred"))
        self.assertEqual(SX.trace_mode_of("esc2", "rtx5070", "exact"), "default-perf")   # unchanged: one mode
        self.assertIsNone(SX.trace_mode_of("v1", "rtx5080", "jepa_p2"))
        self.assertEqual(SX.discover_traces("rtx5080", "jepa_p2", LM, "v1"), [])
        with tempfile.TemporaryDirectory() as d:
            for mode, model in (("default+cudagraphs", "jepa_p2"), ("default", "exact"), ("default", "jepa_p2")):
                folder = Path(d) / "traces" / "rtx5080" / mode / "timing" / model
                folder.mkdir(parents=True)
                for S in SX.TRACE_S:
                    (folder / f"timing_plan_torch-cuda_fp32_S{S}_U10_x.csv").write_text("")
                    (folder / f"timing_plan_torch-cuda_fp32_S{S}_U20_x.csv").write_text("")   # wrong U: skipped
            for model, mode in (("jepa_p2", "default+cudagraphs"), ("exact", "default")):
                hits = SX.discover_traces("rtx5080", model, d, "esc2")
                self.assertEqual(len(hits), len(SX.TRACE_S), model)
                self.assertTrue(all(h.parts[-4] == mode and h.parts[-2] == model and "_U10_" in h.name for h in hits))

    @needs("traces/rtx5080")
    def test_a7_rtx5080_traces_in_the_repository(self):
        """The repository's traces: one fp32 U10 file per S for both models (the seal's timing-only predictions)."""
        for model in (P.PRIMARY_MODEL,) + tuple(SX.DESCRIPTION_MODELS):
            hits = SX.discover_traces("rtx5080", model, LM, "esc2")
            self.assertEqual([int(h.name.split("_S")[1].split("_")[0]) for h in hits], list(SX.TRACE_S), model)

    def _rows(self):
        """esc2 L1 rows of the four v1 units (planted hurdle) and everything the rule must leave out."""
        base = [r for r in hurdle_rows(seed=3, n_seeds=3, refs=("gp0", "gp1")) if r["device"] != "rtx5070"]
        e2 = [to_esc2(r) for r in base]
        on = next(r for r in base if r["device"] == "orin-nano")
        cl = next(r for r in base if r["device"] == "cloud-x86")
        noise = [
            dict(to_esc2(on, "esc2_pilot_l3_orin_gpu"), run_id="l3o", notes=to_esc2(on, "esc2_pilot_l3_orin_gpu")[
                "notes"] + "; plant=table1; plant_draw=0"),                       # A5's L3 arm (A1 plant)
            dict(to_esc2(cl, "esc2_pilot_l3_cloud_live"), run_id="l3c",
                 notes=to_esc2(cl, "esc2_pilot_l3_cloud_live")["notes"] + "; plant=table1; plant_draw=1"),
            dict(to_esc2(on, "esc2_replay_orin_nano"), run_id="rep", clock="REPLAY"),   # A5's REPLAY grid
            dict(on, run_id="v1row"),                                                    # a v1 row
            dict(to_esc2(on), run_id="dirty", dirty="true"),                             # dirty tree
            dict(to_esc2(on), run_id="exact", model="exact"),                            # other model
            dict(to_esc2(on), run_id="untagged",
                 notes=to_esc2(on)["notes"].replace("prereg=v1", "prereg=v0")),         # not confirmatory
            to_esc2(a6_row("lapgpu", "rtx5070", S=256)),                                 # the laptop's A5 rows
            to_esc2(a6_row("lapcpu", "laptop-cpu", S=256)),
            dict(to_esc2(on), run_id="rtx-on-orin", device="rtx5070"),                   # a unit outside the units
        ]
        return e2, noise

    def test_training_rows_are_a5s_l1_rows_of_the_v1_units(self):
        e2, noise = self._rows()
        got = SX.training_rows(e2 + noise, "jepa_p2", SX.TRAIN_UNITS, stage="esc2")
        self.assertEqual(sorted(r["run_id"] for r in got), sorted(r["run_id"] for r in e2))
        self.assertEqual({r["device"] for r in got}, set(SX.TRAIN_UNITS))
        self.assertEqual(len(got), 4 * 4 * 2 * 3)
        v1 = SX.training_rows(e2 + noise, "jepa_p2", SX.TRAIN_UNITS, stage="v1")   # tracks never mix
        self.assertEqual([r["run_id"] for r in v1], ["v1row"])

    def test_seal_selects_the_v1_units_and_not_the_laptop(self):
        e2, noise = self._rows()
        raw = e2 + [r for r in noise if r["run_id"] not in ("e2-lapgpu", "rtx-on-orin")]
        rec = SX.seal(raw, "rtx5070", variant="hurdle", stage="esc2", describe=())
        self.assertEqual(sorted(rec["train_run_ids"]), sorted(r["run_id"] for r in e2))
        self.assertEqual(rec["test_grid"]["name"], "esc2_pilot_laptop_gpu")
        self.assertEqual(rec["test_grid"]["hash"], [ESC2_HASH["esc2_pilot_laptop_gpu"]])
        with self.assertRaises(ValueError):                      # the unit's own A5-track row: too late
            SX.seal(e2 + noise, "rtx5070", variant="hurdle", stage="esc2", describe=())
        with self.assertRaises(ValueError):                      # also an untagged row of its A5-track grid
            lap = to_esc2(a6_row("lapgpu2", "rtx5070", S=256))
            SX.seal(e2 + [dict(lap, notes=lap["notes"].replace("prereg=v1", "prereg=v0"))], "rtx5070",
                    variant="hurdle", stage="esc2", describe=())
        got, _ = SX.heldout_rows(e2 + noise, "rtx5070", "jepa_p2", stage="esc2")
        self.assertEqual([r["run_id"] for r in got], ["e2-lapgpu"])
        got, _ = SX.heldout_rows(e2 + noise, "laptop-cpu", "jepa_p2", stage="esc2")
        self.assertEqual([r["run_id"] for r in got], ["e2-lapcpu"])

    def test_v1_laptop_rows_are_seen_not_fitted(self):
        e2, _ = self._rows()
        v1lap = a6_row("v1lap", "laptop-cpu", S=256)
        rec = SX.seal(e2 + [v1lap], "laptop-cpu", variant="frozen", stage="esc2", describe=())
        self.assertEqual(rec["seen_other_track_rows"], ["v1lap"])
        self.assertNotIn("v1lap", rec["train_run_ids"])

    def test_cli_seals_three_variants_on_esc2(self):
        e2, _ = self._rows()
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "m.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(e2[0]))
                w.writeheader()
                w.writerows(e2)
            argv = ["seal", "--stage", "esc2", "--manifest", str(man), "--held-out", "rtx5070", "--no-traces",
                    "--out-dir", d]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(SX.main(argv), 0)
            self.assertEqual(sorted(p.name for p in Path(d).glob("a6_*")),
                             [f"a6_esc2_rtx5070_{v}_sealed.json" for v in ("frozen", "hinge", "hurdle")])
            for p in Path(d).glob("a6_*"):
                rec = json.loads(p.read_text())
                self.assertEqual((rec["stage"], rec["held_out"]), ("esc2", "rtx5070"))
                self.assertEqual(rec["n_train"], len(e2))


ESC2_SOURCES = {"esc2_pilot_laptop_gpu": ("esc2_pilot_orin_gpu", "pilot_laptop_gpu"),
                "esc2_pilot_laptop_cpu": ("esc2_pilot_pi5", "pilot_laptop_cpu")}


class TestEsc2Grids(unittest.TestCase):
    """A6's A5-track grids: device-swapped copies of A5's Orin GPU and Pi grids, listed in PREREG.md."""

    @staticmethod
    def _body(name):
        lines = (LM / "configs" / "prereg" / f"{name}.yaml").read_text().split("\n")
        start = lines.index(f"name: {name}")
        return lines[:start], lines[start:]

    def test_table_hash_jobs_and_byte_copies(self):
        from latmpc.config import config_hash
        from latmpc.sweep import load_grid
        from tests.test_prereg_configs import hash_table
        table = hash_table()
        for h, name in SX.ESC2_A6_GRIDS.items():
            p = LM / "configs" / "prereg" / f"{name}.yaml"
            with self.subTest(grid=name):
                g = load_grid(p)
                self.assertEqual((g.hash, config_hash(yaml.safe_load(p.read_text())), len(g.jobs)),
                                 (h, h, SX.A6_GRID_JOBS[name]))
                self.assertEqual(table[f"{name}.yaml"],
                                 (h, hashlib.sha256(p.read_bytes()).hexdigest(), SX.A6_GRID_JOBS[name]))
                self.assertEqual((LM / "configs" / "sweep" / f"{name}.yaml").read_bytes(), p.read_bytes())
                self.assertEqual(g.base.resolve(), (LM / "configs/prereg/base_episode.yaml").resolve())
                if name in ESC2_SOURCES:        # the laptop's device-swapped copies; the rtx5080 grid is its own
                    self.assertFalse({j.key for j in g.jobs} & {j.key for j in load_grid(
                        LM / "configs" / "prereg" / f"{ESC2_SOURCES[name][0]}.yaml").jobs})

    def test_a7_rtx5080_grid(self):
        """A7's grid: the RTX 5080 alone, jepa_p2 with CUDA graphs and eager plus exact, no vit30, 90 jobs."""
        raw = yaml.safe_load((LM / "configs/prereg/esc2_pilot_rtx5080.yaml").read_text())
        self.assertEqual([d["id"] for d in raw["axes"]["device"]], ["rtx5080"])
        self.assertEqual(raw["axes"]["device"][0]["set"]["device_name"], "rtx5080")
        models = {m["id"]: m for m in raw["axes"]["model"]}
        self.assertEqual(set(models), {"jepa_p2", "jepa_p2_eager", "exact"})
        self.assertTrue(models["jepa_p2"]["set"]["mppi.use_cuda_graphs"])
        self.assertFalse(models["jepa_p2_eager"]["set"]["mppi.use_cuda_graphs"])
        self.assertEqual((models["jepa_p2"]["row_model"], models["jepa_p2_eager"]["row_model"]), ("jepa_p2", "jepa_p2"))
        self.assertEqual([c["id"] for c in raw["axes"]["contention"]], ["none"])
        self.assertEqual([c["id"] for c in raw["axes"]["clock"]], ["LIVE"])

    def test_only_the_name_and_device_lines_differ_from_a5(self):
        for name, (src, v1) in ESC2_SOURCES.items():
            head, body = self._body(name)
            _, sbody = self._body(src)
            _, vbody = self._body(v1)
            with self.subTest(grid=name):
                self.assertTrue(head and all(l.startswith("# ") for l in head))
                text = " ".join(head)
                self.assertIn("A6", text)
                self.assertIn("frozen", text)
                self.assertNotIn("DRAFT", text.upper())
                self.assertEqual(len(body), len(sbody))
                diff = [(i, a, b) for i, (a, b) in enumerate(zip(sbody, body)) if a != b]
                self.assertEqual(len(diff), 2, diff)
                self.assertEqual(diff[0][1:], (f"name: {src}", f"name: {name}"))
                dev_v1 = [l for l in vbody if "device_name:" in l]
                self.assertEqual(len(dev_v1), 1)
                self.assertEqual(diff[1][2], dev_v1[0])                 # the v1 laptop grid's device line
                self.assertIn("device_name:", diff[1][1])
                raw, sraw = (yaml.safe_load("\n".join(b)) for b in (body, sbody))
                for k in ("base", "set"):
                    self.assertEqual(raw[k], sraw[k], k)
                self.assertEqual({k: v for k, v in raw["axes"].items() if k != "device"},
                                 {k: v for k, v in sraw["axes"].items() if k != "device"})
                self.assertEqual(raw["axes"]["device"], yaml.safe_load("\n".join(vbody))["axes"]["device"])
        gpu = yaml.safe_load((LM / "configs/prereg/esc2_pilot_laptop_gpu.yaml").read_text())
        self.assertEqual([e["id"] for e in gpu["axes"]["contention"]], ["none", "vit30"])
        self.assertTrue(gpu["axes"]["model"][0]["set"]["mppi.use_cuda_graphs"])           # jepa_p2 with graphs
        cpu = yaml.safe_load((LM / "configs/prereg/esc2_pilot_laptop_cpu.yaml").read_text())
        self.assertEqual([e["id"] for e in cpu["axes"]["contention"]], ["none"])

    def test_vit30_neighbour_on_the_laptop_gpu_pinned_to_ctrl_cpus(self):
        """A4's placement rule on the rtx5070 grid: CUDA when the host has it, 1 torch thread, the cell's ctrl_cpus."""
        import torch
        from latmpc.runtime.loop import apply_overrides
        from latmpc.sweep import load_grid, make_neighbour
        g = load_grid(LM / "configs/prereg/esc2_pilot_laptop_gpu.yaml")
        vit = [j for j in g.jobs if 'contention="vit30"' in j.overrides]
        self.assertEqual(len(vit), 60)
        res = apply_overrides(yaml.safe_load(g.base.read_text()), list(vit[0].overrides))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(torch.cuda, "is_available", return_value=True):
            nb = make_neighbour(res, d, "t")
        self.assertEqual((nb.kw["device"], nb.kw["threads"], nb.kw["cpus"], nb.kw["rate"]),
                         ("cuda", 1, [0, 1, 2, 3], 30.0))
