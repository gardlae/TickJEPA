"""L-16a: envelope fit core on synthetic manifest rows with a planted envelope."""

import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc.analysis import envelope as env
from latmpc.manifest import COLUMNS

BETA = (-2.0, -0.30, 0.40, 1.50)    # intercept, log B, log Lambda, m (planted)
DEVICES = ("d0", "d1", "d2", "d3", "d4")
NOISE = 0.05


def synth_rows(seed=0, device_offset=None, collinear=False, n_cells=6, n_seeds=5):
    """Manifest-shaped dicts (strings) with log rmse_pos = BETA . (1, log B, log L, m) + noise."""
    rng = np.random.default_rng(seed)
    off = device_offset or {}
    rows = []
    for d in DEVICES:
        for c in range(n_cells):
            lb = rng.uniform(math.log(64), math.log(4096))
            ll = rng.uniform(math.log(0.1), math.log(3.0))
            m0 = rng.uniform(0.0, 0.5)
            for s in range(n_seeds):
                lbj, llj = lb + rng.normal(0, 0.05), ll + rng.normal(0, 0.05)
                m = (0.25 + 0.1 * llj + rng.normal(0, 0.003)) if collinear else m0 + rng.normal(0, 0.01)
                m = min(max(m, 0.0), 1.0)
                y = BETA[0] + BETA[1] * lbj + BETA[2] * llj + BETA[3] * m + off.get(d, 0.0) \
                    + rng.normal(0, NOISE)
                r = {k: "" for k in COLUMNS}
                r.update(run_id=f"{d}-c{c}-s{s}", kind="episode", seed=str(s), device=d,
                         device_mode="", model="exact", policy="fixed", clock="REPLAY",
                         contention="none", S=str(c), U="20", B=repr(math.exp(lbj)),
                         miss_rate=repr(m), rmse_pos=repr(math.exp(y)))
                r["lambda"] = repr(math.exp(llj))
                rows.append(r)
    return rows


def load(rows):
    out, skipped = env.load_episode_rows(rows)
    return out, skipped


class TestFit(unittest.TestCase):
    def test_recovers_planted_coefficients(self):
        rows, skipped = load(synth_rows())
        self.assertEqual(skipped, [])
        f = env.fit(rows)
        self.assertEqual(f.names, ("intercept", "log_B", "log_lambda", "m"))
        np.testing.assert_allclose(f.coef, BETA, atol=0.1)
        err = np.abs(f.coef - np.array(BETA))
        self.assertTrue(np.all(err < 4 * f.se), (err, f.se))   # within 4 standard errors
        self.assertGreater(f.r2, 0.95)
        self.assertAlmostEqual(f.resid_std, NOISE, delta=0.015)
        self.assertEqual(f.n, 150)
        pred = env.predict(f, rows)
        self.assertEqual(pred.shape, (150,))

    def test_interaction_feature_near_zero_when_not_planted(self):
        rows, _ = load(synth_rows())
        f = env.fit(rows, "interaction")
        self.assertEqual(f.names[-1], "log_lambda_x_m")
        self.assertLess(abs(f.coef[-1]), 0.15)

    def test_rank_deficient_and_too_few_rows_raise_clearly(self):
        rows, _ = load(synth_rows())
        const = [env.EpisodeRow(r.run_id, r.device, r.seed, r.cell, 100.0, r.lam, r.m, r.y)
                 for r in rows]
        with self.assertRaisesRegex(env.EnvelopeError, "rank-deficient"):
            env.fit(const)
        with self.assertRaisesRegex(env.EnvelopeError, "need n > p"):
            env.fit(rows[:3])
        self.assertTrue(math.isnan(env.vif(const)["log_B"]))

    def test_zero_lambda_is_floored_and_noted(self):
        rows, _ = load(synth_rows())
        rows[0] = env.EpisodeRow(rows[0].run_id, rows[0].device, rows[0].seed, rows[0].cell,
                                 rows[0].B, 0.0, rows[0].m, rows[0].y)
        f = env.fit(rows)
        self.assertTrue(any("floored" in n for n in f.notes))


class TestDevice(unittest.TestCase):
    def test_lodo_small_without_device_effect(self):
        rows, _ = load(synth_rows())
        lodo = env.leave_one_device_out(rows)
        self.assertEqual(sorted(lodo), list(DEVICES))
        for d, r in lodo.items():
            self.assertEqual(r["n"], 30)
            self.assertEqual(r["n_train"], 120)
            self.assertLess(abs(r["bias_z"]), 4.0, d)
            self.assertEqual(r["n_cells"], 6)
            self.assertLess(r["ratio"], 2.0, d)
        dv = env.device_variance(rows)
        self.assertLess(dv["partial_r2_device"], 0.15)
        self.assertGreater(dv["r2_envelope"], 0.95)
        self.assertEqual(dv["df"], [4, 150 - 8])

    def test_lodo_large_with_planted_device_offset(self):
        rows, _ = load(synth_rows(device_offset={"d4": 0.5}))
        lodo = env.leave_one_device_out(rows)
        self.assertGreater(lodo["d4"]["ratio"], 4.0)
        self.assertAlmostEqual(lodo["d4"]["bias_log"], 0.5, delta=0.1)
        self.assertGreater(lodo["d4"]["bias_z"], 10)
        self.assertAlmostEqual(lodo["d4"]["bias_se"],
                               lodo["d4"]["seed_spread"] / math.sqrt(5), places=12)
        for d in DEVICES[:4]:
            self.assertLess(lodo[d]["ratio"], lodo["d4"]["ratio"] / 2)
        clean = env.device_variance(load(synth_rows())[0])
        dv = env.device_variance(rows)
        self.assertGreater(dv["partial_r2_device"], 0.5)
        self.assertGreater(dv["partial_r2_device"], clean["partial_r2_device"] + 0.4)
        self.assertGreater(dv["r2_envelope_plus_device"], dv["r2_envelope"])

    def test_degenerate_device_cases(self):
        rows, _ = load(synth_rows())
        one = [r for r in rows if r.device == "d0"]
        lodo = env.leave_one_device_out(one + [rows[-1]])        # d4 has a single row
        self.assertIn("fewer than 2 rows", lodo["d4"]["note"])
        self.assertTrue(math.isnan(lodo["d4"]["seed_spread"]))
        self.assertTrue(math.isnan(lodo["d4"]["ratio"]))
        self.assertIn("training fit failed", lodo["d0"]["note"])   # train = 1 row
        self.assertIn("one device", env.leave_one_device_out(one)["d0"]["note"])
        self.assertEqual(env.device_variance(one)["partial_r2_device"], 0.0)


class TestCellKey(unittest.TestCase):
    def test_named_refs_are_separate_cells(self):
        # Same config, two named trajectories with different planted offsets: pooling them into
        # one cell would inflate the seed spread to about half the offset gap.
        rng = np.random.default_rng(3)
        rows = []
        for ref, off in (("fig8", 0.0), ("lemniscate_fast", 0.8)):
            for s in range(6):
                r = {k: "" for k in COLUMNS}
                r.update(run_id=f"{ref}-{s}", kind="episode", seed=str(s), device="d0",
                         model="exact", policy="fixed", clock="REPLAY", S="64", U="20",
                         ref_id=ref, B="1280", miss_rate="0.1",
                         rmse_pos=repr(math.exp(-1.0 + off + rng.normal(0, NOISE))))
                r["lambda"] = "0.5"
                rows.append(r)
        got, _ = env.load_episode_rows(rows)
        spread, cells = env.seed_spread(got)
        self.assertEqual(cells, 2)
        self.assertLess(spread, 2 * NOISE)
        # Default per-seed ids gp<seed> stay pooled (they vary with the seed by construction).
        for i, r in enumerate(rows):
            r["ref_id"] = f"gp{i}"
        got, _ = env.load_episode_rows(rows)
        self.assertEqual(env.seed_spread(got)[1], 1)


class TestCollinearity(unittest.TestCase):
    def test_vif_high_when_m_follows_lambda(self):
        rows, _ = load(synth_rows(collinear=True))
        v = env.vif(rows)
        self.assertGreater(v["m"], 20)
        self.assertGreater(v["log_lambda"], 20)
        self.assertLess(v["log_B"], 2)
        loro = env.leave_one_regressor_out(rows)
        # Either of the collinear pair can stand in for the other: small individual drops.
        self.assertLess(loro["m"]["delta_r2"], 0.02)
        self.assertLess(loro["log_lambda"]["delta_r2"], 0.02)

    def test_vif_near_one_when_independent(self):
        rows, _ = load(synth_rows())
        for k, v in env.vif(rows).items():
            self.assertLess(v, 1.5, k)
        loro = env.leave_one_regressor_out(rows)
        self.assertEqual(set(loro), {"log_B", "log_lambda", "m"})
        for r in loro.values():
            self.assertGreater(r["delta_r2"], 0.01)


class TestFiltering(unittest.TestCase):
    def test_non_episode_and_missing_rows_skipped_and_reported(self):
        rows = synth_rows(n_cells=2, n_seeds=2)
        extra = []
        for rid, kind, col in (("t1", "timing", None), ("tr1", "train", None),
                               ("e-noB", "episode", "B"), ("e-nolam", "episode", "lambda"),
                               ("e-nom", "episode", "miss_rate"), ("e-noy", "episode", "rmse_pos")):
            r = dict(rows[0], run_id=rid, kind=kind)
            if col:
                r[col] = ""
            extra.append(r)
        zero_b = dict(rows[0], run_id="e-B0", B="0")
        got, skipped = env.load_episode_rows(rows + extra + [zero_b])
        self.assertEqual(len(got), len(rows))
        reasons = {s["run_id"]: s["reason"] for s in skipped}
        self.assertEqual(set(reasons), {"t1", "tr1", "e-noB", "e-nolam", "e-nom", "e-noy", "e-B0"})
        self.assertEqual(reasons["t1"], "kind=timing")
        self.assertEqual(reasons["e-nolam"], "missing lambda")
        self.assertIn("B<=0", reasons["e-B0"])

    def test_model_and_policy_filters(self):
        rows = synth_rows(n_cells=2, n_seeds=2)
        rows[0]["model"] = "jepa"
        rows[1]["policy"] = "anytime"
        got, skipped = env.load_episode_rows(rows, model="exact", policy="fixed")
        self.assertEqual(len(got), len(rows) - 2)
        self.assertEqual(len(skipped), 2)
        got, _ = env.load_episode_rows(rows, target="rmse_att")      # empty everywhere
        self.assertEqual(got, [])


class TestPoolingAndRobustness(unittest.TestCase):
    def test_clock_filter_and_pooling_warning(self):
        rows = synth_rows()
        for r in rows[::2]:
            r["clock"] = "CONSTANT"
        got, skipped = env.load_episode_rows(rows, clock="REPLAY")
        self.assertEqual(len(got), 75)
        self.assertTrue(all(s["reason"] == "clock=CONSTANT filtered" for s in skipped))
        rep = env.analyse(got, skipped)
        self.assertFalse(any("pooled" in n for n in rep["notes"]))
        allrows, _ = env.load_episode_rows(rows)
        rep = env.analyse(allrows)
        self.assertEqual(rep["present"]["clock"], ["CONSTANT", "REPLAY"])
        self.assertTrue(any("pooled across clock (CONSTANT, REPLAY)" in n for n in rep["notes"]))

    def test_secondary_check_failure_keeps_fit(self):
        rows, _ = load(synth_rows())
        orig = env.device_variance
        def boom(*a, **k):
            raise env.EnvelopeError("planted failure")
        env.device_variance = boom
        try:
            rep = env.analyse(rows)
        finally:
            env.device_variance = orig
        self.assertIsNotNone(rep["fit"])
        self.assertIn("vif", rep)
        self.assertNotIn("device_variance", rep)
        self.assertTrue(any("device_variance failed: planted failure" in n for n in rep["notes"]))
        md = env.to_markdown(rep)
        self.assertIn("| log_B |", md)


class TestCli(unittest.TestCase):
    def test_cli_writes_reports_and_leaves_manifest_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "manifest.csv"
            rows = synth_rows()
            rows.append(dict(rows[0], run_id="tr1", kind="train"))
            with open(man, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                w.writeheader()
                w.writerows(rows)
            before = hashlib.sha256(man.read_bytes()).hexdigest()
            out = Path(td) / "out"
            rc = env.main(["--manifest", str(man), "--out", str(out), "--clock", "REPLAY"])
            self.assertEqual(rc, 0)
            self.assertEqual(hashlib.sha256(man.read_bytes()).hexdigest(), before)
            rep = json.loads((out / "envelope.json").read_text())
            self.assertEqual(rep["n_rows"], 150)
            self.assertEqual([s["run_id"] for s in rep["skipped"]], ["tr1"])
            self.assertEqual(sorted(rep["leave_one_device_out"]), list(DEVICES))
            self.assertIn("log_lambda", rep["vif"])
            md = (out / "envelope.md").read_text()
            self.assertIn("Leave-one-device-out", md)
            self.assertIn("| d4 |", md)

    def test_cli_empty_manifest_reports_failure_without_crash(self):
        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "manifest.csv"
            man.write_text(",".join(COLUMNS) + "\n", encoding="utf-8")
            rc = env.main(["--manifest", str(man), "--out", str(Path(td) / "o")])
            self.assertEqual(rc, 1)
            rep = json.loads((Path(td) / "o" / "envelope.json").read_text())
            self.assertIsNone(rep["fit"])
            self.assertTrue(rep["notes"])


if __name__ == "__main__":
    unittest.main()
