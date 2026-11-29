"""L-01: manifest writer (DESIGN §3.6 and §4 'Manifest' invariants)."""

import csv
import math
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc import manifest as mf
from latmpc.config import BaseConfig, config_hash
from tests._release import needs  # noqa: E402

DESIGN_COLUMNS = (
    "run_id, kind, git_commit, dirty, config_hash, seed, device, device_mode, model, "
    "policy, clock, contention, ref_id, S, U, B, lambda, miss_rate, rmse_pos, rmse_att, "
    "j_per_s, p50, p95, p99, wall_s, trace_path, notes"
)


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                   cwd=cwd, check=True, capture_output=True)


class _TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)
        self.path = self.dir / "manifest.csv"
        self.nogit = self.dir / "nogit"
        self.nogit.mkdir()

    def tearDown(self):
        self._td.cleanup()


class TestHeader(_TmpCase):
    def test_columns_match_design(self):
        self.assertEqual(mf.COLUMNS, tuple(c.strip() for c in DESIGN_COLUMNS.split(",")))

    @needs("manifest.csv")
    def test_tracked_manifest_header(self):
        with open(mf.DEFAULT_MANIFEST, newline="") as fh:
            header = next(csv.reader(fh))
        self.assertEqual(tuple(header), mf.COLUMNS)

    def test_creates_header_and_rejects_mismatch(self):
        mf.init_manifest(self.path)
        self.assertEqual(self.path.read_text(), ",".join(mf.COLUMNS) + "\n")
        mf.init_manifest(self.path)  # idempotent
        self.assertEqual(self.path.read_text().count("\n"), 1)
        bad = self.dir / "bad.csv"
        bad.write_text("run_id,kind\n")
        with self.assertRaises(ValueError):
            mf.init_manifest(bad)
        with self.assertRaises(ValueError):
            mf.append_row({"kind": "eval"}, bad, git_cwd=self.nogit)


class TestAppend(_TmpCase):
    def test_append_parse_and_missing_empty(self):
        cfg = BaseConfig(name="x", seed=3)
        out = mf.append_row(
            {"kind": "episode", "seed": 3, "S": 512, "U": 20, "miss_rate": 0.0,
             "rmse_pos": np.float64(0.125), "notes": 'has, comma and "quotes"\nnewline'},
            self.path, cfg=cfg, git_cwd=self.nogit)
        rows = mf.read_manifest(self.path)
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r, out)
        self.assertEqual(tuple(r), mf.COLUMNS)
        self.assertEqual(r["config_hash"], config_hash(cfg))
        self.assertEqual((r["S"], r["U"], r["miss_rate"], r["rmse_pos"]),
                         ("512", "20", "0.0", "0.125"))
        self.assertEqual(r["notes"], 'has, comma and "quotes"\nnewline')
        for c in ("device", "B", "lambda", "p95", "j_per_s", "trace_path", "rmse_att"):
            self.assertEqual(r[c], "", c)  # missing -> empty, never zero
        self.assertEqual((r["git_commit"], r["dirty"]), ("", ""))  # no git here
        self.assertTrue(r["run_id"])

    def test_none_empty_nan_explicit_bool(self):
        mf.append_row({"kind": "eval", "p95": None, "rmse_att": math.nan, "notes": True},
                      self.path, git_cwd=self.nogit)
        r = mf.read_manifest(self.path)[0]
        self.assertEqual((r["p95"], r["rmse_att"], r["notes"]), ("", "nan", "true"))

    def test_appends_never_rewrite(self):
        a = mf.append_row({"kind": "train"}, self.path, git_cwd=self.nogit)
        before = self.path.read_bytes()
        b = mf.append_row({"kind": "eval"}, self.path, git_cwd=self.nogit)
        self.assertTrue(self.path.read_bytes().startswith(before))
        self.assertEqual([r["run_id"] for r in mf.read_manifest(self.path)],
                         [a["run_id"], b["run_id"]])

    def test_rejections(self):
        cases = [
            {"kind": "eval", "rmse": 1.0},           # unknown column
            {"kind": "nonsense"},                     # bad kind
            {"seed": 1},                              # kind missing
            {"kind": "eval", "git_commit": "abc"},    # writer-only column
            {"kind": "eval", "dirty": "false"},       # writer-only column
        ]
        for row in cases:
            with self.subTest(row=row), self.assertRaises(ValueError):
                mf.append_row(row, self.path, git_cwd=self.nogit)
        with self.assertRaises(ValueError):
            mf.append_row({"kind": "eval", "config_hash": "deadbeef0000"}, self.path,
                          cfg=BaseConfig(), git_cwd=self.nogit)
        mf.append_row({"kind": "eval", "run_id": "r1"}, self.path, git_cwd=self.nogit)
        with self.assertRaises(ValueError):  # duplicate run_id
            mf.append_row({"kind": "eval", "run_id": "r1"}, self.path, git_cwd=self.nogit)
        self.assertEqual(len(mf.read_manifest(self.path)), 1)

    def test_no_editing_api(self):
        public = {n for n in dir(mf) if not n.startswith("_") and callable(getattr(mf, n))}
        writers = {n for n in public if any(w in n.lower() for w in
                   ("update", "edit", "delete", "remove", "rewrite", "set_", "replace"))}
        self.assertEqual(writers, set())
        r = mf.append_row({"kind": "eval"}, self.path, git_cwd=self.nogit)
        rows = mf.read_manifest(self.path)
        rows[0]["kind"] = "train"  # mutating a read result must not touch the file
        self.assertEqual(mf.read_manifest(self.path)[0]["kind"], r["kind"])


class TestGitDirty(_TmpCase):
    def setUp(self):
        super().setUp()
        self.repo = self.dir / "repo"
        exp = self.repo / "exp"
        (exp / "latmpc").mkdir(parents=True)
        (exp / "latmpc" / "a.py").write_text("x = 1\n")
        (self.repo / "other.txt").write_text("o\n")
        _git(self.repo, "init", "-q")
        _git(self.repo, "add", ".")
        _git(self.repo, "commit", "-q", "-m", "init")
        self.exp = exp
        self.head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, check=True,
                                   capture_output=True, text=True).stdout.strip()

    def _append(self):
        return mf.append_row({"kind": "eval"}, self.exp / "manifest.csv", git_cwd=self.exp)

    def test_clean_then_dirty(self):
        r = self._append()
        self.assertEqual((r["git_commit"], r["dirty"]), (self.head, "false"))
        # The manifest itself (untracked, outside scope) and edits elsewhere do not count.
        (self.repo / "other.txt").write_text("changed\n")
        self.assertEqual(self._append()["dirty"], "false")
        # A modified tracked file in scope does.
        (self.exp / "latmpc" / "a.py").write_text("x = 2\n")
        self.assertEqual(self._append()["dirty"], "true")
        _git(self.repo, "checkout", "--", ".")
        self.assertEqual(self._append()["dirty"], "false")
        # So does an untracked file in scope (e.g. a new config).
        (self.exp / "configs").mkdir()
        (self.exp / "configs" / "new.yaml").write_text("seed: 1\n")
        self.assertEqual(self._append()["dirty"], "true")
        dirty_col = [r["dirty"] for r in mf.read_manifest(self.exp / "manifest.csv")]
        self.assertEqual(dirty_col, ["false", "false", "true", "false", "true"])

    def _rev(self):
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.repo, check=True,
                              capture_output=True, text=True).stdout.strip()

    def test_start_snapshot_kept_when_head_moves(self):
        """A run snapshots git_state at its start; HEAD moves (a commit) before the row is
        appended: the row records the start commit and notes git_moved=<start>..<end>."""
        start = mf.git_state(self.exp)
        self.assertEqual(start, (self.head, "false"))
        (self.repo / "other.txt").write_text("moved\n")            # someone commits mid-run
        _git(self.repo, "commit", "-qam", "moved")
        end = self._rev()
        self.assertNotEqual(end, self.head)
        man = self.exp / "manifest.csv"
        r = mf.append_row({"kind": "train", "notes": "K=60"}, man, git_cwd=self.exp, git_start=start)
        self.assertEqual((r["git_commit"], r["dirty"]), (self.head, "false"))
        self.assertEqual(r["notes"], f"K=60; git_moved={self.head}..{end}")
        self.assertEqual(mf.read_manifest(man)[-1], r)
        # no snapshot: the state at append time (old behaviour), no note
        r2 = mf.append_row({"kind": "train", "notes": "K=60"}, man, git_cwd=self.exp)
        self.assertEqual((r2["git_commit"], r2["notes"]), (end, "K=60"))
        # nothing moved: no note; empty notes get the bare key
        r3 = mf.append_row({"kind": "eval"}, man, git_cwd=self.exp, git_start=mf.git_state(self.exp))
        self.assertEqual((r3["git_commit"], r3["notes"]), (end, ""))
        r4 = mf.append_row({"kind": "eval"}, man, git_cwd=self.exp, git_start=start)
        self.assertEqual(r4["notes"], f"git_moved={self.head}..{end}")

    def test_start_snapshot_dirty_change(self):
        """Same commit, but code in scope was edited during the run: the start's clean state is
        kept and the move is noted with git's '-dirty' suffix."""
        start = mf.git_state(self.exp)
        (self.exp / "latmpc" / "a.py").write_text("x = 3\n")
        r = mf.append_row({"kind": "eval"}, self.exp / "manifest.csv", git_cwd=self.exp, git_start=start)
        self.assertEqual((r["git_commit"], r["dirty"]), (self.head, "false"))
        self.assertEqual(r["notes"], f"git_moved={self.head}..{self.head}-dirty")

    def test_start_snapshot_validated(self):
        for bad in ("abc", ("abc",), ("abc", "yes"), (None, "false")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mf.append_row({"kind": "eval"}, self.exp / "manifest.csv", git_cwd=self.exp, git_start=bad)
        self.assertFalse((self.exp / "manifest.csv").exists())


class _MovingHead:
    """Fake ``git_state``: START until the run reaches the wrapped mid-run function, END after
    (HEAD moved and the tree became dirty while the run was going)."""

    START = ("a" * 40, "false")
    END = ("b" * 40, "true")
    NOTE = f"git_moved={'a' * 40}..{'b' * 40}-dirty"

    def __init__(self):
        self.moved = False

    def __call__(self, *args, **kwargs):
        return self.END if self.moved else self.START

    def wrap(self, fn):
        def mid_run(*args, **kwargs):
            self.moved = True
            return fn(*args, **kwargs)
        return mid_run


class TestRunStartProvenance(unittest.TestCase):
    """train, eval, data.gen and data.merge record the commit their run STARTED on (git_start)."""

    @classmethod
    def setUpClass(cls):
        from latmpc.data import gen
        from latmpc.data.gen import DataGenConfig
        cls._td = tempfile.TemporaryDirectory()
        cls.dir = Path(cls._td.name)
        cls.man = cls.dir / "m.csv"
        cls.cfg = DataGenConfig(name="prov", n_episodes=10, episode_s=2.0, p_mppi=0.0)
        cls.shards = [gen.generate(cls.cfg, cls.dir / f"s{i}.h5", manifest_path=cls.man, shard=(i, 2))
                      for i in range(2)]
        cls.h5 = cls.shards[0]

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def _check(self, head, row):
        self.assertTrue(head.moved, "the mid-run hook never ran")
        self.assertEqual((row["git_commit"], row["dirty"]), _MovingHead.START)
        self.assertTrue(row["notes"].endswith("; " + _MovingHead.NOTE), row["notes"])

    def test_gen(self):
        import json
        from unittest import mock
        from latmpc.data import gen
        head = _MovingHead()
        out = self.dir / "gen.h5"
        with mock.patch.object(mf, "git_state", head), \
                mock.patch.object(gen, "make_splits", head.wrap(gen.make_splits)):
            gen.generate(self.cfg, out, manifest_path=self.man, shard=(0, 5))
        self._check(head, mf.read_manifest(self.man)[-1])
        self.assertEqual(json.loads(out.with_suffix(".json").read_text())["git_commit"], "a" * 40)

    def test_merge(self):
        import json
        from unittest import mock
        from latmpc.data import merge
        head = _MovingHead()
        out = self.dir / "merged.h5"
        with mock.patch.object(mf, "git_state", head), \
                mock.patch.object(merge, "make_splits", head.wrap(merge.make_splits)):
            merge.merge(self.shards, out, manifest_path=self.man)
        self._check(head, mf.read_manifest(self.man)[-1])
        self.assertEqual(json.loads(out.with_suffix(".json").read_text())["git_commit"], "a" * 40)

    def test_train_and_eval(self):
        from unittest import mock
        import latmpc.eval as ev
        import latmpc.train as tr
        man = self.dir / "te.csv"
        cfg = tr.TrainConfig(name="prov", model="pred", batch=16, steps=2, warmup=1, total=2)
        head = _MovingHead()
        with mock.patch.object(mf, "git_state", head), \
                mock.patch.object(tr, "windows", head.wrap(tr.windows)):
            s = tr.train(cfg, self.h5, manifest_path=man, out_dir=self.dir / "ck")
        self._check(head, mf.read_manifest(man)[-1])
        head = _MovingHead()
        ecfg = ev.EvalConfig(ckpt=s["ckpt"], data=str(self.h5), split="train", K=5, max_windows=8)
        with mock.patch.object(mf, "git_state", head), \
                mock.patch.object(ev, "windows", head.wrap(ev.windows)):
            ev.evaluate(ecfg, manifest_path=man, out_dir=self.dir / "ev")
        self._check(head, mf.read_manifest(man)[-1])


if __name__ == "__main__":
    unittest.main()


def _append_many(path, worker, n):
    """Worker: append n rows, with the header check slowed down to widen the race window
    (two writers both seeing an empty file, one truncating the other's rows)."""
    import time
    from latmpc import manifest as mf
    orig = mf._read_header

    def slow_read_header(p):
        h = orig(p)
        time.sleep(0.02)
        return h

    mf._read_header = slow_read_header
    for i in range(n):
        mf.append_row({"kind": "eval", "notes": f"w{worker}-{i}"}, path)


def _append_one(path):
    from latmpc import manifest as mf
    mf.append_row({"kind": "eval", "notes": "after-lock"}, path)


class TestConcurrentAppend(unittest.TestCase):
    """Parallel shards append to one manifest: rows must never interleave (L-04b review)."""

    def test_writer_waits_for_the_lock(self):
        """Deterministic: while the lock is held, another process's append blocks; it lands after release."""
        import multiprocessing as mp
        import tempfile
        import time
        from latmpc import manifest as mf
        if mf.fcntl is None:                                     # pragma: no cover (Windows)
            self.skipTest("no fcntl")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.csv"
            mf.init_manifest(path)
            ctx = mp.get_context("fork")
            child = ctx.Process(target=_append_one, args=(path,))
            with mf._exclusive(path):
                child.start()
                time.sleep(0.5)
                self.assertEqual(len(mf.read_manifest(path)), 0, "append did not wait for the lock")
            child.join(30)
            self.assertEqual(child.exitcode, 0)
            self.assertEqual([r["notes"] for r in mf.read_manifest(path)], ["after-lock"])

    def test_parallel_writers_keep_every_row_whole(self):
        import multiprocessing as mp
        import tempfile
        from latmpc import manifest as mf
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.csv"
            ctx = mp.get_context("fork")
            procs = [ctx.Process(target=_append_many, args=(path, w, 15)) for w in range(4)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(60)
                self.assertEqual(p.exitcode, 0)
            rows = mf.read_manifest(path)
            self.assertEqual(len(rows), 60)
            self.assertEqual(len({r["run_id"] for r in rows}), 60)
            self.assertEqual(sorted(r["notes"] for r in rows),
                             sorted(f"w{w}-{i}" for w in range(4) for i in range(15)))

