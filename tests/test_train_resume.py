"""L-20a: resumable, time-sliced training (train.py --time-budget-min / --resume-dir / RUNNER_DEADLINE),
the g1long config (D-031, D-035) and the paper generators on g1long eval rows.

Tiny in-test dataset (10 episodes x 2.5 s, 160 train windows, 2 batches of 64 per epoch) and a few steps;
stops are placed by step count (``stop_hook``), not wall time. Everything goes to temp dirs and a temp
manifest; nothing touches manifest.csv, runs/ or weights/.
"""

import contextlib
import dataclasses
import io
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

from latmpc import manifest as mf
from latmpc.config import load_yaml
from latmpc.data.gen import DataGenConfig, generate
from latmpc.train import EXIT_RESUME, RESUME_FILE, TrainConfig, train
from latmpc.train import main as train_main
from tests._release import needs

EXP = Path(__file__).resolve().parents[1]
LONG = EXP / "configs" / "train_g1_cpu_long.yaml"
CPU = EXP / "configs" / "train_g1_cpu.yaml"
# notes keys whose values differ between an uninterrupted and a resumed run by construction
RUN_SPECIFIC = {"ckpt", "chunks", "resume_chain", "chunk_wall_s"}


def _notes(row):
    return dict(kv.split("=", 1) for kv in row["notes"].split("; ") if "=" in kv)


def _cfg(model):
    return TrainConfig(name="t", model=model, batch=64, steps=12, warmup=3, total=12, prober_steps=8, n_proj=16)


def _max_diff(a, b):
    out = 0.0
    for part in a["state"]:
        for k, v in a["state"][part].items():
            out = max(out, (v.double() - b["state"][part][k].double()).abs().max().item())
    return out


class TestResume(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        cls.h5 = generate(DataGenConfig(name="t", n_episodes=10, episode_s=2.5, p_mppi=0.0),
                          cls.d / "data.h5", manifest_path=cls.d / "data-manifest.csv")
        cls.ref = {}
        for m in ("jepa", "pred"):
            man = cls.d / f"ref-{m}.csv"
            ck = cls.d / f"ref-{m}.pt"
            train(_cfg(m), cls.h5, manifest_path=man, ckpt_path=ck)
            cls.ref[m] = (torch.load(ck, weights_only=False), mf.read_manifest(man)[-1])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _chunks(self, model, stops, tag):
        """Run chunks until done; chunk i stops at stops[i] = (stage, step). Returns (ckpt blob, rows, results)."""
        man, ck, rdir = self.d / f"{tag}.csv", self.d / f"{tag}.pt", self.d / f"resume-{tag}"
        results = []
        for i in range(len(stops) + 1):
            hook = (lambda st, n, want=stops[i]: (st, n) == want) if i < len(stops) else None
            s = train(_cfg(model), self.h5, manifest_path=man, ckpt_path=ck, resume_dir=rdir, stop_hook=hook)
            results.append(s)
            if i < len(stops):
                self.assertTrue(s["stopped"], (tag, i))
                self.assertEqual((s["stage"], s["step"]), stops[i])
                self.assertTrue((rdir / RESUME_FILE).exists())
                self.assertFalse(ck.exists())                          # checkpoint only on completion
                self.assertFalse(man.exists() and mf.read_manifest(man))   # and no row before it
        self.assertFalse(results[-1]["stopped"])
        self.assertFalse((rdir / RESUME_FILE).exists())               # a finished state is not resumed again
        return torch.load(ck, weights_only=False), mf.read_manifest(man), results

    def _check(self, model, stops, tag):
        blob, rows, results = self._chunks(model, stops, tag)
        ref_blob, ref_row = self.ref[model]
        self.assertLessEqual(_max_diff(ref_blob, blob), 1e-6)
        self.assertEqual(blob["loss_hist"], ref_blob["loss_hist"])
        self.assertEqual(blob["prober_loss_hist"], ref_blob["prober_loss_hist"])
        self.assertEqual(len(rows), 1)                                 # one train row, from the last chunk
        row = rows[0]
        self.assertEqual(row["kind"], "train")
        n, rn = _notes(row), _notes(ref_row)
        self.assertEqual(set(n), set(rn))                              # same keys as an uninterrupted run
        self.assertEqual({k: v for k, v in n.items() if k not in RUN_SPECIFIC},
                         {k: v for k, v in rn.items() if k not in RUN_SPECIFIC})
        chain = n["resume_chain"].split(",")
        self.assertEqual(len(chain), len(stops) + 1)
        self.assertEqual(int(n["chunks"]), len(stops) + 1)
        self.assertEqual(chain[0], row["run_id"])
        self.assertEqual(chain, results[-1]["chain"])
        self.assertEqual(len(n["chunk_wall_s"].split(",")), len(stops) + 1)
        self.assertEqual(row["config_hash"], ref_row["config_hash"])
        return n

    def test_jepa_stop_in_stage1(self):
        n = self._check("jepa", [("stage1", 9)], "j1")                # mid-epoch (2 batches per epoch)
        self.assertIn("lam_sig", n)

    def test_jepa_stops_in_stage1_and_prober(self):
        """Chunk 1 stops at an epoch boundary (8 = four epochs) in stage 1, chunk 2 in the prober, so the
        last chunk starts in the prober stage: lam_sig and the stage-1 pred_/sigreg_ terms come from the
        resume state."""
        n = self._check("jepa", [("stage1", 8), ("prober", 5)], "j2")
        for k in ("lam_sig", "pred_first", "pred_final", "sigreg_first", "sigreg_final",
                  "prober_loss_first", "prober_loss_final"):
            self.assertIn(k, n)
        self.assertEqual(n["lam_sig"], _notes(self.ref["jepa"][1])["lam_sig"])

    def test_pred_stop(self):
        self._check("pred", [("stage1", 7)], "p1")

    def test_data_identity_in_notes(self):
        n = _notes(self.ref["pred"][1])
        import h5py
        with h5py.File(self.h5, "r") as f:
            meta = dict(f["meta"].attrs)
        self.assertEqual(n["data_config_hash"], str(meta["config_hash"]))
        self.assertEqual(n["data_shards"], str(meta["run_id"]))       # unsharded file: its own single shard
        self.assertEqual(n["chunks"], "1")
        self.assertEqual(n["resume_chain"], self.ref["pred"][1]["run_id"])

    def test_mismatched_state_refused(self):
        rdir = self.d / "resume-mm"
        s = train(_cfg("pred"), self.h5, manifest_path=self.d / "mm.csv", ckpt_path=self.d / "mm.pt",
                  resume_dir=rdir, stop_hook=lambda st, n: n == 3)
        self.assertTrue(s["stopped"])
        other = dataclasses.replace(_cfg("pred"), seed=1)
        with self.assertRaisesRegex(ValueError, "config hash"):
            train(other, self.h5, manifest_path=self.d / "mm.csv", ckpt_path=self.d / "mm.pt", resume_dir=rdir)
        with self.assertRaises(ValueError):                            # a budget needs somewhere to save
            train(_cfg("pred"), self.h5, manifest_path=self.d / "mm.csv", time_budget_min=1.0)

    def test_cli_budget_deadline_exit_75(self):
        """--time-budget-min 0 and RUNNER_DEADLINE (already within 5 min) each stop after one step and
        exit 75; the run without either finishes; one train row; the chain has three chunks."""
        cfg = self.d / "cli.yaml"
        cfg.write_text("name: t\nbatch: 64\nsteps: 6\nwarmup: 2\ntotal: 6\n", encoding="utf-8")
        man, ck, rdir = self.d / "cli.csv", self.d / "cli.pt", self.d / "resume-cli"
        base = ["--config", str(cfg), "--data", str(self.h5), "--model", "pred", "--ckpt", str(ck),
                "--manifest", str(man), "--resume-dir", str(rdir)]
        with mock.patch.dict(os.environ, {}, clear=False), contextlib.redirect_stderr(io.StringIO()):
            os.environ.pop("RUNNER_DEADLINE", None)
            self.assertEqual(train_main(base + ["--time-budget-min", "0"]), EXIT_RESUME)
            os.environ["RUNNER_DEADLINE"] = str(int(time.time()) + 60)
            self.assertEqual(train_main(base + ["--time-budget-min", "100"]), EXIT_RESUME)
            os.environ.pop("RUNNER_DEADLINE")
            self.assertEqual(train_main(base), 0)
        rows = mf.read_manifest(man)
        self.assertEqual(len(rows), 1)
        self.assertEqual(_notes(rows[0])["chunks"], "3")
        self.assertTrue(ck.exists())
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train_main(base[:-2] + ["--time-budget-min", "1"])      # argparse: budget without resume dir

    def test_train_never_imports_runner(self):
        src = (EXP / "latmpc" / "train.py").read_text(encoding="utf-8")
        self.assertNotRegex(src, r"(?m)^\s*(from|import)\s+runner\b")


class TestLongConfig(unittest.TestCase):
    def test_recipe(self):
        c = load_yaml(LONG, TrainConfig)
        self.assertEqual((c.name, c.batch, c.steps, c.prober_steps), ("g1long", 512, 10000, 5000))
        self.assertEqual(c.total, c.steps)
        self.assertEqual(c.warmup, 4000 * c.steps // 20000)            # the recipe's warm-up fraction

    def test_d035_lambda_times_batch(self):
        """D-035: reduced-batch configs keep the G1 recipe's lam_sig * batch = 0.02 * 2048."""
        for path in (LONG, CPU):
            c = load_yaml(path, TrainConfig)
            self.assertAlmostEqual(c.lam_sig * c.batch, 0.02 * 2048, places=9, msg=path.name)
        self.assertAlmostEqual(load_yaml(LONG, TrainConfig).lam_sig, 0.08)


def _synth(d, man, model, seed, pos60, ckpt):
    rid = mf.new_run_id()
    ks = range(1, 61)
    curves = {"pos_rmse": [pos60 * k / 60 for k in ks], "att_rms_deg": [2.0 * k / 60 for k in ks],
              "CR": [1.0 + k / 60 for k in ks], "ER": [0.01 * k for k in ks]}
    p = d / f"{model}-{seed}-{rid}.json"
    p.write_text(json.dumps({"run_id": rid, "model": model, "train_run_id": "", "n_windows": 100,
                             "config": {"ckpt": ckpt, "data": "d.h5", "split": "test"}, "curves": curves}),
                 encoding="utf-8")
    mf.append_row({"run_id": rid, "kind": "eval", "seed": seed, "model": model, "U": 60, "rmse_pos": pos60,
                   "rmse_att": 2.0, "notes": f"K=60; results={p}; rmse_att in degrees"}, man)
    return rid


class TestPaperOnG1Long(unittest.TestCase):
    @needs("latmpc/analysis/paper.py")
    def test_tab_openloop_and_pos_k60(self):
        from latmpc.analysis import paper
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            man = d / "m.csv"
            # D-056 (a), L-42b: the paper's open-loop numbers cite the g1gpu recipe; g1long (CPU recipe, G1
            # evidence) and the g1cpu preview are excluded.
            keep = {(m, s): _synth(d, man, m, s, p, f"weights/ckpt/g1gpu-{m}-s{s}.pt")
                    for m, s, p in [("jepa", 0, 1.0), ("jepa", 1, 1.2), ("jepa", 2, 1.1), ("pred", 0, 2.0)]}
            drop = [_synth(d, man, m, 0, 99.0, f"weights/ckpt/{r}-{m}-s0.pt")
                    for m in ("jepa", "pred") for r in ("g1cpu", "g1long")]
            rows = [r for r in mf.read_manifest(man) if r["kind"] == "eval"]
            tex = d / "gen" / "tab_openloop.tex"
            used = paper.openloop_table(rows, "tab_openloop", tex)
            self.assertEqual(set(used), set(keep.values()))
            self.assertTrue(set(drop).isdisjoint(used))
            txt = tex.read_text()
            self.assertIn("\\texttt{jepa} & 3 &", txt)
            self.assertNotIn("99", txt)
            v, runs = paper.openloop_pos_k60([r for r in rows if r["model"] == "jepa"], "openloop_jepa_pos_k60")
            self.assertEqual(set(runs), {keep[("jepa", s)] for s in range(3)})
            self.assertTrue(v.startswith("$1.1 \\pm"), v)


if __name__ == "__main__":
    unittest.main()
