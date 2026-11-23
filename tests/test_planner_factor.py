"""L-10h: the planner stack (``python`` | ``cpp``) as a harness factor (D-026 b, step 3).

* config parsing: ``planner:`` absent / python / cpp / bad; cpp refused before the model is built for a learned
  model, and by ``make_planner`` for fast_step, a CUDA device and a non-physics model (no silent fallback);
* rows: a default (python) row's notes end with ``planner=python`` and its config hash is unchanged by an
  explicit ``planner: python``; a cpp row says ``planner=cpp`` and has another hash;
* a LIVE smoke episode with planner=cpp on the CPU (exact model, 0.3 s), and a CONSTANT-clock pair of python
  and cpp episodes that track alike (paired noise);
* envelope: a fit over both planners is refused unless ``planner_cpp`` is a feature; with it the indicator's
  coefficient recovers a synthetic offset; single-planner fits are unchanged; cells and the crash table split;
* timing: ``record_grid(planner="cpp")`` smoke rows, the CLI refusals, the timing-card cell key;
* runner: ``job:timing_card --planner`` validation.

Tests that need ``latmpc_cpp`` skip with ``cpp.UNAVAILABLE_REASON`` when it is not built.
"""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from latmpc.analysis import envelope as env
from latmpc.analysis import timing_card as tc
from latmpc.plan import cpp as cppw
from latmpc.plan.mppi import ExactQuadModel, MPPIConfig
from latmpc.runtime import loop
from latmpc.sim import load_nominal
from tests._release import needs, needs_run_log  # noqa: E402

LM = Path(__file__).resolve().parents[1]
SMOKE = LM / "configs" / "episode_smoke.yaml"
CONST = 'clock={"mode": "CONSTANT", "synth": {"n": 50, "lam": 0.8, "m": 0.0, "mean_run": 1.0}}'
SHORT = ["T_s=0.3", CONST]

needs_cpp = unittest.skipIf(cppw.latmpc_cpp is None, cppw.UNAVAILABLE_REASON or "latmpc_cpp not available")


def _notes(row) -> dict:
    return tc.parse_notes(row.get("notes", ""))


class TestConfigAndRows(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.m = Path(self.td.name) / "m.csv"

    def run_cfg(self, *ov):
        return loop.run_from_config(SMOKE, self.m, overrides=list(SHORT) + list(ov))

    def test_default_rows_say_python_and_keep_the_hash(self):
        a = self.run_cfg()
        b = self.run_cfg("planner=python")
        self.assertTrue(a.manifest_row["notes"].endswith("; planner=python"), a.manifest_row["notes"])
        self.assertEqual(a.info["planner"], "python")
        self.assertEqual(a.manifest_row["config_hash"], b.manifest_row["config_hash"])
        self.assertEqual(a.metrics["rmse_pos"], b.metrics["rmse_pos"])
        self.assertEqual(loop.planner_of_notes("config=x; crashed=0"), "python")   # pre-L-10h rows
        self.assertEqual(env.planner_of({"notes": "a=1"}), "python")

    def test_bad_planner_refused(self):
        with self.assertRaisesRegex(ValueError, "planner must be one of"):
            self.run_cfg("planner=fortran")

    def test_cpp_with_a_learned_model_refused_before_build(self):
        from latmpc.runtime import model_factory
        with mock.patch.object(model_factory, "build", side_effect=AssertionError("built")):
            for m in ('model={"kind": "jepa"}', 'model={"kind": "pred_gru"}',
                      'model={"kind": "nominal", "backend": "onnxruntime"}'):
                with self.subTest(m=m), self.assertRaisesRegex(ValueError, "L-10g"):
                    self.run_cfg("planner=cpp", m)

    @needs_cpp
    def test_make_planner_refusals(self):
        model = ExactQuadModel(load_nominal(), dt_sim=0.025)
        cfg = MPPIConfig(S=16, U=5)
        self.assertIsInstance(loop.make_planner("cpp", model, cfg), cppw.CppMPPI)
        with self.assertRaisesRegex(ValueError, "fast step"):
            loop.make_planner("cpp", model, MPPIConfig(S=16, U=5, fast_step=True))
        with self.assertRaisesRegex(ValueError, "CPU only"):
            loop.make_planner("cpp", model, cfg, device="cuda")

        class Learned:
            name = "jepa_p2"
            action_bounds = (0.0, 12.0)

            def rollout(self, *a):
                raise AssertionError

        with self.assertRaisesRegex(ValueError, "exact and nominal models only.*L-10g"):
            loop.make_planner("cpp", Learned(), cfg)

    def test_cpp_unavailable_is_an_error_not_a_fallback(self):
        model = ExactQuadModel(load_nominal(), dt_sim=0.025)
        with mock.patch.object(cppw, "latmpc_cpp", None), mock.patch.object(cppw, "UNAVAILABLE_REASON", "not built"):
            with self.assertRaisesRegex(RuntimeError, "not built"):
                loop.make_planner("cpp", model, MPPIConfig(S=16, U=5))

    @needs_cpp
    def test_cpp_pair_on_a_constant_clock(self):
        py = self.run_cfg()
        cc = self.run_cfg("planner=cpp")
        self.assertEqual(_notes(cc.manifest_row)["planner"], "cpp")
        self.assertNotEqual(cc.manifest_row["config_hash"], py.manifest_row["config_hash"])
        self.assertEqual(py.metrics["n_calls"], cc.metrics["n_calls"])
        # paired noise, same latencies charged: the two stacks fly the same episode up to the parity tolerance
        np.testing.assert_allclose(cc.x, py.x, atol=1e-4)

    @needs_cpp
    def test_live_smoke_episode_cpp_on_cpu(self):
        res = self.run_cfg("planner=cpp", 'clock={"mode": "LIVE"}')
        row = res.manifest_row
        self.assertEqual(row["clock"], "LIVE")
        self.assertEqual(_notes(row)["planner"], "cpp")
        self.assertTrue(row["notes"].endswith("; planner=cpp"))
        self.assertGreater(res.metrics["n_calls"], 0)
        self.assertTrue(res.metrics["finite"])
        self.assertNotIn("st_n", _notes(row))          # the C++ core has no stage timers
        with open(self.m, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(rows[-1]["run_id"], row["run_id"])


# --------------------------------------------------------------------------- envelope


def _rows(planners=("python",), n=24, offset=0.4, seed=0, notes_python=True):
    """Synthetic episode rows: log y = 0.2 + 0.5 log B - 0.1 log lam + 2 m + offset * [cpp] + noise."""
    g = np.random.default_rng(seed)
    out = []
    for p in planners:
        for i in range(n):
            B, lam, m = 10 ** g.uniform(2, 4), 10 ** g.uniform(-1, 1), g.uniform(0, 0.5)
            y = math.exp(0.2 + 0.5 * math.log(B) - 0.1 * math.log(lam) + 2 * m
                         + (offset if p == "cpp" else 0.0) + g.normal(0, 0.01))
            note = "crashed=0; crash_rule=L-37" + (f"; planner={p}" if (p != "python" or notes_python) else "")
            out.append({"run_id": f"{p}-{i}", "kind": "episode", "device": f"d{i % 3}", "seed": str(i % 4),
                        "model": "exact", "policy": "fixed/shift", "clock": "REPLAY", "S": "64", "U": "10",
                        "B": str(B), "lambda": str(lam), "miss_rate": str(m), "rmse_pos": str(y),
                        "notes": note})
    return out


class TestEnvelopePlanner(unittest.TestCase):
    def test_single_planner_fit_unchanged(self):
        with_note, _ = env.load_episode_rows(_rows(notes_python=True))
        without, _ = env.load_episode_rows(_rows(notes_python=False))
        a, b = env.fit(with_note), env.fit(without)
        np.testing.assert_array_equal(a.coef, b.coef)
        self.assertEqual([r.cell for r in with_note], [r.cell for r in without])
        self.assertEqual({r.planner for r in without}, {"python"})

    def test_mixed_planners_refused_without_the_factor(self):
        rows, _ = env.load_episode_rows(_rows(("python", "cpp")))
        for feats in ("base", "interaction", ("log_B", "m")):
            with self.subTest(feats=feats), self.assertRaisesRegex(ValueError, "more than one planner"):
                env.fit(rows, feats)
        self.assertTrue(issubclass(env.MixedPlannerError, ValueError))
        rep = env.analyse(rows, features="base")
        self.assertIsNone(rep["fit"])
        self.assertTrue(any("more than one planner" in n for n in rep["notes"]))

    def test_mixed_planners_accepted_with_the_factor(self):
        rows, _ = env.load_episode_rows(_rows(("python", "cpp")))
        for feats in ("base+planner", ("log_B", "log_lambda", "m", "planner_cpp")):
            f = env.fit(rows, feats)
            k = f.names.index("planner_cpp")
            self.assertAlmostEqual(float(f.coef[k]), 0.4, delta=0.02)
        self.assertIsNotNone(env.analyse(rows, features="interaction+planner")["fit"])

    def test_filter_cells_and_crash_table(self):
        raw = _rows(("python", "cpp"))
        rows, skipped = env.load_episode_rows(raw, planner="cpp")
        self.assertEqual({r.planner for r in rows}, {"cpp"})
        self.assertEqual(len(skipped), 24)
        env.fit(rows)                                     # one planner: the base features are enough
        fa, _ = env.failure_aware_rows(raw, planner="python")
        self.assertEqual({r.planner for r in fa}, {"python"})
        both, _ = env.load_episode_rows(raw)
        py_cells = {r.cell for r in both if r.planner == "python"}
        cpp_cells = {r.cell for r in both if r.planner == "cpp"}
        self.assertFalse(py_cells & cpp_cells)
        ct = env.crash_table(raw, sensitivity_pos_err_m=None)
        self.assertEqual({c["cell"].get("planner", "python") for c in ct["cells"]}, {"python", "cpp"})
        self.assertEqual(env.crash_table(raw, planner="cpp", sensitivity_pos_err_m=None)["n"], 24)

    def test_cli_planner_option(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "m.csv"
            raw = _rows(("python", "cpp"))
            with open(p, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(raw[0]))
                w.writeheader()
                w.writerows(raw)
            with mock.patch("builtins.print"):
                self.assertEqual(env.main(["--manifest", str(p), "--features", "base"]), 1)   # refused
                self.assertEqual(env.main(["--manifest", str(p), "--features", "base+planner"]), 0)
                self.assertEqual(env.main(["--manifest", str(p), "--planner", "cpp"]), 0)


# --------------------------------------------------------------------------- timing card


class TestTiming(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.d = Path(self.td.name)

    def grid(self, what, planner, **kw):
        from latmpc.timing.recorder import record_grid
        model = ExactQuadModel(load_nominal(), dt_sim=0.025)
        return record_grid("torch-cpu", model, [16], [5], 1, 3, what=what, device="cpu", device_mode="",
                           out_dir=self.d, manifest_path=self.d / "m.csv", sampler=_NoPower(), planner=planner,
                           **kw)

    @needs_cpp
    def test_record_grid_cpp_smoke(self):
        cc = self.grid("plan", "cpp")[0]
        py = self.grid("plan", "python")[0]
        ro = self.grid("rollout", "python")[0]
        self.assertEqual(_notes(cc)["planner"], "cpp")
        self.assertEqual(_notes(py)["planner"], "python")
        self.assertNotIn("planner", _notes(ro))
        self.assertNotEqual(cc["config_hash"], py["config_hash"])
        self.assertIn("timing_plan_cpp_torch-cpu", cc["trace_path"])
        self.assertTrue(Path(cc["trace_path"]).is_file())
        self.assertNotIn("st_other_p50_s", _notes(cc))
        self.assertEqual(tc.cell_key(cc)[2], "torch-cpu+cpp")
        self.assertEqual(tc.cell_key(py)[2], "torch-cpu")
        self.assertEqual(len(tc.build_table([cc, py])), 2)    # never one cell

    def test_record_grid_cpp_refusals(self):
        for what, kw in (("rollout", {}), ("plan", {"use_cuda_graphs": True}), ("plan", {"fast_step": True})):
            with self.subTest(what=what, kw=kw), self.assertRaisesRegex(ValueError, "planner='cpp'"):
                self.grid(what, "cpp", **kw)
        with self.assertRaisesRegex(ValueError, "planner must be"):
            self.grid("plan", "fortran")

    def test_cli_planner_flag(self):
        from latmpc.timing import cli
        self.assertEqual(cli.build_parser().parse_args(["--backend", "torch-cpu"]).planner, "python")
        base = ["--backend", "torch-cpu", "--out-dir", str(self.d), "--manifest", str(self.d / "m.csv")]
        for extra in (["--what", "rollout", "--model", "exact"], ["--what", "plan"],
                      ["--what", "plan", "--model", "exact", "--fast-step"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit) as cm:
                cli.main(base + ["--planner", "cpp"] + extra)
            self.assertIn("--planner cpp", str(cm.exception.code))
        self.assertFalse((self.d / "m.csv").exists())

    @needs_cpp
    def test_cli_cpp_smoke(self):
        from latmpc.timing import cli
        with mock.patch("builtins.print"):
            rc = cli.main(["--backend", "torch-cpu", "--model", "exact", "--what", "plan", "--planner", "cpp",
                           "--S", "16", "--U", "5", "--n-warmup", "1", "--n-reps", "3", "--power", "none",
                           "--exact-dt-sim", "0.025", "--out-dir", str(self.d), "--manifest", str(self.d / "m.csv")])
        self.assertEqual(rc, 0)
        with open(self.d / "m.csv", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual([_notes(r)["planner"] for r in rows], ["cpp"])


class _NoPower:
    active = False
    source = "none"

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@needs("runner")
class TestRunnerJob(unittest.TestCase):
    def test_timing_card_planner_validation(self):
        from runner import jobs
        call, why = jobs.parse(["job:timing_card", "--planner", "cpp"], "orin")
        self.assertIsNone(why)
        self.assertEqual(call.parsed["--planner"], "cpp")
        for bad in (["--planner", "fortran"], ["--planner"], ["--planner", "cpp", "--planner", "cpp"]):
            with self.subTest(bad=bad):
                call, why = jobs.parse(["job:timing_card", *bad], "orin")
                self.assertIsNone(call)
                self.assertTrue(why)


if __name__ == "__main__":
    unittest.main()
