"""L-10c: the Orin bring-up kit, tested off-device (CPU). No sudo, no tracked manifest.csv.

Doctor, calibration CLI, idle baseline no-op, timing-card summary and its LaTeX generator, the
model factory (exact / nominal / untrained jepa / onnxruntime), the episode CLI with a `model:`
block, and `bash -n` plus `--dry-run` of both scripts (a fake `sudo` on PATH proves none is run).
"""

import csv
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from latmpc import manifest as mf
from latmpc.analysis import timing_card as tc
from latmpc.export.calib import make_calibration
from latmpc.timing import doctor, idle
from latmpc.timing.tegrastats import PowerSampler
from tests._release import needs

EXP = Path(__file__).resolve().parents[1]

try:
    import onnx  # noqa: F401
    import onnxruntime  # noqa: F401
    HAVE_ONNX = True
except Exception:  # noqa: BLE001  (the optional `onnx` extra, as in test_export_cli.py)
    HAVE_ONNX = False


def tmpdir():
    d = tempfile.TemporaryDirectory()
    return d, Path(d.name)


class TestDoctor(unittest.TestCase):
    def test_parsers(self):
        conf = "< POWER_MODEL ID=0 NAME=15W >\n< POWER_MODEL ID=2 NAME=MAXN_SUPER >\n"
        self.assertEqual(doctor.parse_nvpmodel_conf(conf),
                         [{"id": 0, "name": "15W"}, {"id": 2, "name": "MAXN_SUPER"}])
        self.assertEqual(doctor.parse_nvpmodel_query("NV Power Mode: MAXN_SUPER\n2\n"),
                         {"name": "MAXN_SUPER", "id": 2})
        self.assertEqual(doctor.parse_l4t("# R36 (release), REVISION: 4.3, GCID: 1, BOARD: x"),
                         {"major": 36, "revision": "4.3"})

    def test_off_device_never_crashes(self):
        d, p = tmpdir()
        with d:
            rc = doctor.main(["--out-dir", str(p), "--inventory"])
            files = list(p.glob("*.json"))
            self.assertEqual(len(files), 1)
            import json
            blob = json.loads(files[0].read_text())
            names = {c["name"] for c in blob["checks"]}
            for n in ("Python", "torch", "tegrastats", "nvpmodel modes", "jetson_clocks", "trtexec"):
                self.assertIn(n, names)
            if not blob["on_jetson"]:
                self.assertEqual(rc, 0)
                self.assertFalse(any(c["status"] == "FAIL" for c in blob["checks"]))

    def test_inventory_block(self):
        rep = doctor.Report(False)
        rep.add("Python", doctor.PASS, "x", version="3.10", machine="aarch64")
        self.assertIn("aarch64", doctor.inventory_block(rep))


def tiny_h5(path: Path) -> Path:
    from latmpc.data.gen import DataGenConfig, generate
    from latmpc.plan.mppi import MPPIConfig
    cfg = DataGenConfig(name="kit", seed=3, n_episodes=6, episode_s=2.0, p_mppi=0.0,
                        mppi=MPPIConfig(S=8, lam=100.0, use_cuda_graphs=False, cost_norm=False))
    return generate(cfg, path, manifest_path=path.with_suffix(".manifest.csv"))


class TestCalib(unittest.TestCase):
    def test_cli_writes_npy(self):
        from latmpc.export import calib
        d, p = tmpdir()
        with d:
            h5 = tiny_h5(p / "d.h5")
            rc = calib.main(["--h5", str(h5), "--U", "10", "5", "--n", "16", "--seed", "0",
                             "--out", str(p / "calib" / "t")])
            self.assertEqual(rc, 0)
            for U in (10, 5):
                arrs = {n: np.load(p / "calib" / f"t_U{U}.{n}.npy") for n in ("x_hist", "a_hist", "a_fut")}
                self.assertEqual(arrs["x_hist"].shape[1:], (10, 18))
                self.assertEqual(arrs["a_hist"].shape[1:], (10, 4))
                self.assertEqual(arrs["a_fut"].shape[1:], (U, 4))
                self.assertEqual(arrs["x_hist"].dtype, np.float32)
                self.assertTrue(len(arrs["x_hist"]) <= 16)
            a = make_calibration(h5, 10, 16, 0, p / "again")
            b = np.load(f"{a}.x_hist.npy")
            self.assertTrue(np.array_equal(b, np.load(p / "calib" / "t_U10.x_hist.npy")))  # seeded


class TestIdle(unittest.TestCase):
    def test_noop_off_jetson(self):
        d, p = tmpdir()
        with d:
            r = idle.record_idle(0.01, device="orin-nano", out_dir=p / "o", manifest_path=p / "m.csv",
                                 sampler=PowerSampler(exe=None), sleep=lambda s: None)
            self.assertIsNone(r)
            self.assertFalse((p / "m.csv").exists())
            self.assertFalse((p / "o").exists())

    def test_row_with_fake_samples(self):
        d, p = tmpdir()
        with d:
            now = time.perf_counter()
            s = PowerSampler(exe=None, samples=[(now - 2.0, 5000.0), (now - 1.0, 5000.0)])
            r = idle.record_idle(0.01, device="orin-nano", device_mode="15W", out_dir=p / "o",
                                 manifest_path=p / "m.csv", sampler=s, sleep=lambda x: time.sleep(0.01))
            self.assertEqual((r["kind"], r["policy"], r["device_mode"]), ("timing", "idle", "15W"))
            self.assertAlmostEqual(float(r["j_per_s"]), 5.0, places=3)
            self.assertTrue(Path(r["trace_path"]).exists())
            self.assertEqual(len(mf.read_manifest(p / "m.csv")), 1)


def timing_row(mf_path, mode, backend, prec, what, S, U, p95, jpc=None, run_id=None):
    notes = f"L-10a timing; backend={backend}; what={what}; precision={prec}; j_per_call={'' if jpc is None else jpc}"
    return mf.append_row({"kind": "timing", "seed": 0, "device": "orin-nano", "device_mode": mode,
                          "model": "jepa", "policy": f"fixed-{what}", "S": S, "U": U, "p50": p95 * 0.8,
                          "p95": p95, "p99": p95 * 1.2, "notes": notes, "run_id": run_id},
                         mf_path, cfg={"k": [backend, prec, what, S, U, mode, run_id]})


class TestTimingCard(unittest.TestCase):
    def setUp(self):
        self.d, self.p = tmpdir()
        self.m = self.p / "m.csv"
        timing_row(self.m, "15W", "torch-cuda", "fp32", "plan", 256, 10, 0.012, 0.05, "20260101-000000-a")
        timing_row(self.m, "15W", "torch-cuda", "fp32", "plan", 256, 10, 0.008, 0.04, "20260102-000000-b")  # re-run
        timing_row(self.m, "15W", "tensorrt", "fp16", "rollout", 128, 20, 0.002, None, "20260101-000000-c")
        timing_row(self.m, "MAXN", "tensorrt", "fp16", "rollout", 128, 20, 0.001, 0.01, "20260101-000000-d")
        mf.append_row({"kind": "timing", "seed": 0, "device": "orin-nano", "device_mode": "15W",
                       "model": "none", "policy": "idle", "j_per_s": 3.5, "notes": "idle"},
                      self.m, cfg={"idle": 1}, )
        mf.append_row({"kind": "timing", "seed": 0, "device": "other", "device_mode": "15W",
                       "model": "jepa", "policy": "fixed-plan", "S": 1, "U": 1, "p50": 1, "p95": 1, "p99": 1,
                       "notes": "backend=torch-cpu; what=plan; precision=fp32"}, self.m, cfg={"o": 1})

    def tearDown(self):
        self.d.cleanup()

    def test_table(self):
        rows = [r for r in mf.read_manifest(self.m) if r["device"] == "orin-nano"]
        t = tc.build_table(rows)
        self.assertEqual(len(t), 3)             # the re-run replaced the first plan cell; idle is not a row
        plan = next(c for c in t if c["what"] == "plan")
        self.assertEqual(plan["run_id"], "20260102-000000-b")      # latest wins
        self.assertAlmostEqual(plan["lambda_100hz"], 0.8)           # p95 8 ms / 10 ms
        self.assertAlmostEqual(plan["p95_ms"], 8.0)
        self.assertAlmostEqual(plan["j_per_call"], 0.04)
        self.assertEqual(plan["idle_w"], 3.5)
        maxn = next(c for c in t if c["mode"] == "MAXN")
        self.assertIsNone(maxn["idle_w"])                           # no idle baseline for that mode
        self.assertIsNone(next(c for c in t if c["backend"] == "tensorrt" and c["mode"] == "15W")["j_per_call"])

    def test_outputs_and_latex(self):
        out = self.p / "card"
        rc = tc.main(["--manifest", str(self.m), "--device", "orin-nano", "--out", str(out)])
        self.assertEqual(rc, 0)
        with open(out / "timing_card.csv") as fh:
            self.assertEqual(len(list(csv.DictReader(fh))), 3)
        self.assertIn("| mode | backend", (out / "timing_card.md").read_text())

    @needs("latmpc/analysis/paper.py")
    def test_latex(self):
        from latmpc.analysis import paper
        rows = [r for r in mf.read_manifest(self.m) if r["device"] == "orin-nano"]
        tex = self.p / "tab.tex"
        ids = paper.timing_card_table(rows, "tab_timing_card", tex)
        s = tex.read_text()
        for tok in (r"\toprule", r"\midrule", r"\bottomrule", r"torch-cuda", r"$\Lambda_{100}$"):
            self.assertIn(tok, s)
        self.assertIn("20260102-000000-b", ids)
        self.assertNotIn("20260101-000000-a", ids)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(any(i for i in ids if i not in {r["run_id"] for r in rows if r["policy"] != "idle"}))  # idle run id
        with self.assertRaises(ValueError):
            paper.timing_card_table([], "x", self.p / "e.tex")

    def test_live_table(self):
        mf.append_row({"kind": "episode", "seed": 0, "device": "orin-nano", "device_mode": "15W", "model": "exact",
                       "clock": "LIVE", "S": 256, "U": 10, "miss_rate": 0.1, "lambda": 1.2, "rmse_pos": 0.05,
                       "rmse_att": 2.0, "p95": 0.012, "trace_path": "traces/orin-nano/mode0/live/x.csv",
                       "notes": "stale_frac=0.250"}, self.m, cfg={"ep": 1})
        rows = mf.read_manifest(self.m)
        cells = tc.build_live_table(rows, "traces/orin-nano/")
        self.assertEqual(len(cells), 1)
        self.assertIn("0.250", cells[0])
        self.assertEqual(tc.build_live_table(rows, "elsewhere/"), [])


class TestModelFactory(unittest.TestCase):
    S, U = 8, 5

    def inputs(self):
        from latmpc.export.onnx_export import sample_inputs
        return sample_inputs(self.S, self.U, torch.Generator().manual_seed(0))

    def check(self, m):
        out = m.rollout(*self.inputs())
        self.assertEqual(tuple(out.shape), (self.S, self.U, 18))
        self.assertTrue(bool(torch.isfinite(out).all()))

    def test_exact_nominal(self):
        from latmpc.runtime import model_factory as mfac
        for kind in ("exact", "nominal"):
            m = mfac.build({"kind": kind, "dt_sim": 0.025}, "cpu")
            self.assertEqual(m.name, kind)
            self.check(m)
        self.assertEqual(mfac.build(None).name, "exact")

    def test_untrained_jepa_warns(self):
        from latmpc.runtime import model_factory as mfac
        with self.assertWarns(UserWarning):
            m = mfac.build({"kind": "jepa"}, "cpu")
        self.check(m)

    @unittest.skipUnless(HAVE_ONNX, "onnx/onnxruntime not installed")
    def test_onnxruntime(self):
        from latmpc.runtime import model_factory as mfac
        d, p = tmpdir()
        with d:
            with self.assertWarns(UserWarning):
                m = mfac.build({"kind": "jepa", "backend": "onnxruntime", "U": self.U,
                                "work_dir": str(p)}, "cpu")
            self.check(m)
            self.assertTrue(list(p.glob("*.onnx")))

    def test_errors(self):
        from latmpc.runtime import model_factory as mfac
        for bad in ({"kind": "x"}, {"kind": "exact", "backend": "onnxruntime", "U": 5},
                    {"kind": "jepa", "backend": "tensorrt", "precision": "int8", "U": 5},
                    {"kind": "jepa", "backend": "onnxruntime"}, {"kind": "jepa", "ckpt": "/nonexistent.pt"}):
            with self.assertRaises((ValueError, FileNotFoundError)):
                mfac.build(bad, "cpu")


class TestEpisodeCli(unittest.TestCase):
    def test_model_block_and_default(self):
        d, p = tmpdir()
        with d:
            cfg = yaml.safe_load((EXP / "configs" / "episode_smoke.yaml").read_text())
            cfg.update(T_s=0.6, name="kit_ep", model={"kind": "nominal", "dt_sim": 0.025},
                       mppi={**cfg["mppi"], "S": 16, "U": 5}, policy={"kind": "fixed", "S": 16, "U": 5})
            cfg["clock"] = {"mode": "CONSTANT", "synth": cfg["clock"]["synth"]}
            (p / "c.yaml").write_text(yaml.safe_dump(cfg))
            r = subprocess.run([sys.executable, "-m", "latmpc.runtime.loop", "--config", str(p / "c.yaml"),
                                "--manifest", str(p / "m.csv"), "--set", "policy.S=8", "--set", "mppi.S=8",
                                "--set", 'device_mode="test"'],
                               cwd=EXP, capture_output=True, text=True, timeout=120)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            rows = mf.read_manifest(p / "m.csv")
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["model"], rows[0]["device_mode"], rows[0]["kind"]),
                             ("nominal", "test", "episode"))
            self.assertEqual(float(rows[0]["S"]), 8.0)
            # no `model:` block: the exact model, as before
            cfg.pop("model")
            (p / "d.yaml").write_text(yaml.safe_dump(cfg))
            from latmpc.runtime.loop import run_from_config
            res = run_from_config(p / "d.yaml", p / "m2.csv")
            self.assertEqual(mf.read_manifest(p / "m2.csv")[0]["model"], "exact")
            self.assertTrue(res.metrics["finite"])


class TestScripts(unittest.TestCase):
    SCRIPTS = ("run_timing_card.sh", "run_live_check.sh")

    def test_syntax(self):
        for s in self.SCRIPTS:
            r = subprocess.run(["bash", "-n", str(EXP / "scripts" / s)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("set -euo pipefail", (EXP / "scripts" / s).read_text())

    def test_dry_run_runs_no_sudo(self):
        d, p = tmpdir()
        with d:
            bin_ = p / "bin"
            bin_.mkdir()
            marker = p / "sudo_called"
            for name in ("sudo", "nvpmodel", "jetson_clocks"):
                f = bin_ / name
                f.write_text(f"#!/bin/sh\necho {name} >> {marker}\n")
                f.chmod(0o755)
            env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}"}
            for s, extra in (("run_timing_card.sh", ["--S", "128", "--U", "10", "--jetson-clocks"]),
                             ("run_live_check.sh", ["--S", "128 256"])):
                r = subprocess.run(["bash", str(EXP / "scripts" / s), "--dry-run", "--modes", "3 0",
                                    "--manifest", str(p / "m.csv"), "--traces-dir", str(p / "tr"), *extra],
                                   cwd=p, env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 0, r.stdout[-500:] + r.stderr[-500:])
                self.assertIn("+ sudo nvpmodel -m 3", r.stdout)
                self.assertIn("+ sudo nvpmodel -m 0", r.stdout)
                self.assertNotIn("git commit -m", "\n".join(ln for ln in r.stdout.splitlines() if ln.startswith("+")))
                self.assertIn("git push", r.stdout)           # printed, not run
            self.assertFalse(marker.exists(), "a privileged command ran during --dry-run")
            self.assertFalse((p / "m.csv").exists())
            self.assertFalse((p / "tr").exists())
        out = subprocess.run(["bash", str(EXP / "scripts" / "run_timing_card.sh"), "--dry-run", "--modes", "3",
                              "--S", "128", "--U", "10", "--precisions", "fp32"],
                             capture_output=True, text=True).stdout
        self.assertIn("--backend torch-cuda", out)
        self.assertIn("--backend tensorrt --precision fp32", out)
        self.assertNotIn("--precision int8", out)
        self.assertNotIn("jetson_clocks", out.replace("jetson_clocks=0", ""))   # off unless asked


    def _fake_board(self, p, query_output=None):
        """Stateful fake `nvpmodel` + pass-through `sudo` + a failing `python` (every step fails)."""
        bin_ = p / "bin"; bin_.mkdir()
        state = p / "mode"; state.write_text("1")
        log = p / "nvpmodel.log"
        q = query_output or 'echo "NV Power Mode: MODE_$(cat {s})"; cat {s}'.format(s=state)
        (bin_ / "nvpmodel").write_text(
            "#!/bin/sh\n"
            f'if [ "$1" = -q ]; then {q}; exit 0; fi\n'
            f'if [ "$1" = -m ]; then echo "$2" > {state}; echo "m $2" >> {log}; exit 0; fi\nexit 1\n')
        (bin_ / "sudo").write_text('#!/bin/sh\nexec "$@"\n')
        seen = p / "seen"   # the board's mode at each measurement step
        (bin_ / "fakepy").write_text(f"#!/bin/sh\ncat {state} >> {seen}\nexit 1\n")
        for f in bin_.iterdir():
            f.chmod(0o755)
        env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "PY": str(bin_ / "fakepy")}
        return env, state, log

    def test_real_run_restores_mode_after_failures(self):
        """Not a dry run: steps fail, yet the board ends in its original mode (L-10c critic)."""
        for s in self.SCRIPTS:
            d, p = tmpdir()
            with d:
                env, state, log = self._fake_board(p)
                own = (["--skip-doctor", "--U", "10"] if s == "run_timing_card.sh" else [])
                r = subprocess.run(["bash", str(EXP / "scripts" / s), "--modes", "0 1", "--settle", "0", "--S", "128", *own,
                                    "--manifest", str(p / "m.csv"), "--traces-dir", str(p / "tr")],
                                   cwd=p, env=env, capture_output=True, text=True, timeout=120)
                out = r.stdout + r.stderr
                self.assertEqual(state.read_text().strip(), "1", s + out[-600:])   # back to the original
                # mode 1 is the ORIGINAL mode but not the CURRENT one after switching to 0: must switch back
                # every step of the "mode 1" block must really run in mode 1: the original mode is
                # not the current one after switching to 0 (the exit trap cannot hide this bug)
                seen = (p / "seen").read_text().split()
                self.assertIn("0", seen, s + out[-600:])
                self.assertEqual(seen[-1], "1", s + out[-600:])
                self.assertEqual(seen[:seen.index("1")] if "1" in seen else seen, ["0"] * seen.index("1"))

    def test_unknown_original_mode_refuses_to_switch(self):
        for s in self.SCRIPTS:
            d, p = tmpdir()
            with d:
                env, state, log = self._fake_board(p, query_output='echo "garbled"')
                own = (["--skip-doctor", "--U", "10"] if s == "run_timing_card.sh" else [])
                r = subprocess.run(["bash", str(EXP / "scripts" / s), "--modes", "0", "--settle", "0", "--S", "128", *own,
                                    "--manifest", str(p / "m.csv"), "--traces-dir", str(p / "tr")],
                                   cwd=p, env=env, capture_output=True, text=True, timeout=60)
                self.assertEqual(r.returncode, 2, s + (r.stdout + r.stderr)[-400:])
                self.assertFalse(log.exists(), "switched modes without a known way back")
                self.assertEqual(state.read_text().strip(), "1")

if __name__ == "__main__":
    unittest.main()
