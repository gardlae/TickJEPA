"""L-04: data generator, HDF5 schema, splits, manifest row, determinism, windows (CPU).

DESIGN §4 data invariants: splits are disjoint by episode; HDF5 round-trips;
config hash recorded. Every dataset and manifest row here goes to a temp dir,
never to runs/ or the tracked manifest.csv.
"""

import dataclasses
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from latmpc import manifest as mf
from latmpc.config import config_hash, from_dict, save_yaml
from latmpc.data import gen, merge
from latmpc.data.dataset import windows
from latmpc.data.gen import DataGenConfig, cubic_spline_resample, generate
from latmpc.plan.mppi import MPPIConfig
from latmpc.sim.refgen import CALIBRATED_KERNELS, DEFAULT_KERNELS
from unittest import mock

H, U = 10, 20


def small_cfg(**kw) -> DataGenConfig:
    base = dict(name="test", seed=7, n_episodes=10, episode_s=2.0,
                mppi=MPPIConfig(S=32, U=20, lam=100.0, use_cuda_graphs=False, noise_space="motor",
                                cost_norm=False, sigma_scale=1.0))
    base.update(kw)
    return DataGenConfig(**base)


def read_all(path):
    out = {}
    with h5py.File(path, "r") as f:
        for k, g in f["episodes"].items():
            out[k] = {n: g[n][()] for n in ("t", "x", "a", "x_ref")}
            out[k]["attrs"] = {a: np.asarray(v).tolist() if not isinstance(v, str) else v
                               for a, v in g.attrs.items()}
        out["_splits"] = {s: f["splits"][s][()] for s in gen.SPLITS}
    return out


class TestSpline(unittest.TestCase):
    def test_knots_and_smooth_function(self):
        t = np.linspace(0.0, 2.0, 201)
        y = np.stack((np.sin(3 * t), np.cos(2 * t)), -1)
        np.testing.assert_allclose(cubic_spline_resample(t, y, t), y, atol=1e-12)
        td = np.linspace(0.1, 1.9, 37) + 0.003
        ref = np.stack((np.sin(3 * td), np.cos(2 * td)), -1)
        np.testing.assert_allclose(cubic_spline_resample(t, y, td), ref, atol=1e-6)


@unittest.skipUnless(os.environ.get("LATMPC_SLOW") == "1", "slow; set LATMPC_SLOW=1")
class TestGenerate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="latmpc_data_"))
        cls.manifest = cls.tmp / "manifest.csv"
        cls.cfg = small_cfg()
        cls.h5a = generate(cls.cfg, cls.tmp / "a.h5", manifest_path=cls.manifest)
        cls.h5b = generate(cls.cfg, cls.tmp / "b.h5", manifest_path=cls.manifest)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_schema(self):
        T = int(round(self.cfg.episode_s / self.cfg.dt))
        with h5py.File(self.h5a, "r") as f:
            self.assertEqual(set(f.keys()), {"episodes", "meta", "splits"})
            for key in ("config_yaml", "config_hash", "git_commit", "seed", "generator_version"):
                self.assertIn(key, f["meta"].attrs)
            self.assertEqual(len(f["episodes"]), self.cfg.n_episodes)
            ctrl = []
            for k, g in f["episodes"].items():
                Tk = int(g.attrs["T"])
                self.assertEqual(Tk, T if not g.attrs["diverged"] else Tk)
                for name, shape in (("t", (Tk,)), ("x", (Tk, 18)), ("a", (Tk, 4)),
                                    ("x_ref", (Tk, 18))):
                    self.assertEqual(g[name].shape, shape, f"{k}/{name}")
                    self.assertEqual(g[name].dtype, np.float64)
                for p in ("mass", "inertia", "arm", "kf", "km", "motor_tau", "drag", "a_min", "a_max"):
                    self.assertIn(p, g.attrs)
                np.testing.assert_allclose(g["t"][()], self.cfg.dt * np.arange(Tk), rtol=0, atol=1e-12)
                R = g["x"][()][:, 6:15].reshape(-1, 3, 3)
                err = np.abs(np.swapaxes(R, 1, 2) @ R - np.eye(3)).max()
                self.assertLess(err, 1e-9)
                a = g["a"][()]
                self.assertTrue(np.all(a >= g.attrs["a_min"]) and np.all(a <= g.attrs["a_max"]))
                ctrl.append(str(g.attrs["controller"]))
            self.assertEqual(ctrl.count("mppi"), round(self.cfg.p_mppi * self.cfg.n_episodes))

    def test_config_hash_recorded_and_round_trips(self):
        with h5py.File(self.h5a, "r") as f:
            meta = dict(f["meta"].attrs)
        self.assertEqual(meta["config_hash"], config_hash(self.cfg))
        back = from_dict(DataGenConfig, yaml.safe_load(meta["config_yaml"]))
        self.assertEqual(config_hash(back), config_hash(self.cfg))
        self.assertEqual(int(meta["seed"]), self.cfg.seed)
        self.assertEqual(meta["generator_version"], gen.GENERATOR_VERSION)

    def test_sidecar(self):
        side = json.loads(self.h5a.with_suffix(".json").read_text())
        self.assertEqual(side["config_hash"], config_hash(self.cfg))
        self.assertEqual(side["sha256"], hashlib.sha256(self.h5a.read_bytes()).hexdigest())
        self.assertIn("excitation", side)

    def test_manifest_rows(self):
        rows = mf.read_manifest(self.manifest)
        self.assertEqual(len(rows), 2)
        for r, p in zip(rows, (self.h5a, self.h5b)):
            self.assertEqual(r["kind"], "data")
            self.assertEqual(r["config_hash"], config_hash(self.cfg))
            self.assertEqual(r["seed"], str(self.cfg.seed))
            self.assertTrue(r["trace_path"].endswith(p.name))
            self.assertNotEqual(r["wall_s"], "")
        with h5py.File(self.h5a, "r") as f:
            self.assertEqual(f["meta"].attrs["run_id"], rows[0]["run_id"])

    def test_splits_disjoint_by_episode(self):
        with h5py.File(self.h5a, "r") as f:
            sp = {s: set(f["splits"][s][()].tolist()) for s in gen.SPLITS}
        self.assertEqual([len(sp[s]) for s in gen.SPLITS], [8, 1, 1])
        self.assertFalse(sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"])
        self.assertEqual(sp["train"] | sp["val"] | sp["test"], set(range(self.cfg.n_episodes)))

    def test_deterministic_bitwise(self):
        A, B = read_all(self.h5a), read_all(self.h5b)
        self.assertEqual(sorted(A), sorted(B))
        for k in A:
            if k == "_splits":
                for s in gen.SPLITS:
                    np.testing.assert_array_equal(A[k][s], B[k][s])
                continue
            for n in ("t", "x", "a", "x_ref"):
                self.assertTrue(np.array_equal(A[k][n], B[k][n]), f"{k}/{n} differs")
            self.assertEqual(A[k]["attrs"], B[k]["attrs"])

    def test_other_seed_differs(self):
        c = dataclasses.replace(small_cfg(n_episodes=2, p_mppi=0.0), seed=8)
        p = generate(c, self.tmp / "c.h5", manifest_path=self.tmp / "m2.csv")
        A, C = read_all(self.h5a), read_all(p)
        self.assertFalse(np.array_equal(A["00000"]["x"], C["00000"]["x"]))

    def test_never_overwrites(self):
        with self.assertRaises(FileExistsError):
            generate(self.cfg, self.h5a, manifest_path=self.tmp / "m3.csv")

    def test_windows_shapes(self):
        ds = windows(self.h5a, H, U)
        T = int(round(self.cfg.episode_s / self.cfg.dt))
        self.assertEqual(len(ds), self.cfg.n_episodes * (T - H - U))
        xh, ah, af, xf = next(iter(DataLoader(ds, batch_size=7, shuffle=False)))
        self.assertEqual(tuple(xh.shape), (7, H, 18))
        self.assertEqual(tuple(ah.shape), (7, H, 4))
        self.assertEqual(tuple(af.shape), (7, U, 4))
        self.assertEqual(tuple(xf.shape), (7, U, 18))
        self.assertEqual(xh.dtype, torch.float32)

    def test_windows_stay_inside_episode_and_split(self):
        with h5py.File(self.h5a, "r") as f:
            data = {k: (g["x"][()], g["a"][()]) for k, g in f["episodes"].items()}
            sp = {s: f["splits"][s][()] for s in gen.SPLITS}
        seen = {}
        for s in gen.SPLITS:
            ds = windows(self.h5a, H, U, split=s, dtype=torch.float64)
            self.assertEqual(sorted(int(k) for k in ds.episode_keys), sorted(sp[s].tolist()))
            seen[s] = set(ds.episode_keys)
            for n in range(len(ds)):
                e, i = ds.index[n]
                key = ds.episode_keys[e]
                x, a = data[key]
                xh, ah, af, xf = ds[n]
                self.assertTrue(H <= i <= x.shape[0] - 1 - U)
                np.testing.assert_array_equal(xh.numpy(), x[i - H + 1:i + 1])
                np.testing.assert_array_equal(ah.numpy(), a[i - H:i])
                np.testing.assert_array_equal(af.numpy(), a[i:i + U])
                np.testing.assert_array_equal(xf.numpy(), x[i + 1:i + U + 1])
                if n + 1 < len(ds) and ds.index[n + 1][0] == e:
                    nxt = ds[n + 1]
                    np.testing.assert_array_equal(nxt[0][-1].numpy(), xf[0].numpy())
                    np.testing.assert_array_equal(nxt[1][-1].numpy(), af[0].numpy())
        self.assertFalse(seen["train"] & seen["val"] or seen["train"] & seen["test"]
                         or seen["val"] & seen["test"])


class TestDivergenceAndCli(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="latmpc_data_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_divergence_guard_truncates(self):
        cfg = small_cfg(n_episodes=4, episode_s=1.0, p_mppi=0.0, x0_pos=0.5, max_pos_err=0.3)
        p = generate(cfg, self.tmp / "d.h5", manifest_path=self.tmp / "m.csv")
        with h5py.File(p, "r") as f:
            flags = []
            for g in f["episodes"].values():
                T = int(g.attrs["T"])
                self.assertEqual(g["x"].shape[0], T)
                flags.append(bool(g.attrs["diverged"]))
                if g.attrs["diverged"]:
                    self.assertLess(T, 20)
                if T:
                    e = np.linalg.norm(g["x"][()][:, :3] - g["x_ref"][()][:, :3], axis=-1)
                    self.assertTrue(np.all(e <= cfg.max_pos_err))
        self.assertTrue(any(flags))
        self.assertGreaterEqual(len(windows(p, 2, 3)), 0)

    def test_cli(self):
        cfg = small_cfg(n_episodes=2, episode_s=1.0, p_mppi=0.0)
        y = save_yaml(cfg, self.tmp / "c.yaml")
        out = self.tmp / "cli.h5"
        rc = gen.main(["--config", str(y), "--out", str(out), "--manifest", str(self.tmp / "m.csv")])
        self.assertEqual(rc, 0)
        self.assertTrue(out.exists() and out.with_suffix(".json").exists())
        self.assertEqual(len(mf.read_manifest(self.tmp / "m.csv")), 1)


def tiny_cfg(**kw) -> DataGenConfig:
    """6 episodes x 2 s, half MPPI (S = 8): seconds on CPU."""
    base = dict(name="tiny", seed=3, n_episodes=6, episode_s=2.0, p_mppi=0.5,
                mppi_expert="true_params", inertia_triangle=True,
                mppi=MPPIConfig(S=8, U=15, lam=100.0, noise_space="motor", cost_norm=False,
                                use_cuda_graphs=False))
    base.update(kw)
    return DataGenConfig(**base)


class TestL04b(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="latmpc_l04b_"))
        cls.man = cls.tmp / "m.csv"
        cls.cfg = tiny_cfg()
        cls.full = generate(cls.cfg, cls.tmp / "full.h5", manifest_path=cls.man)
        cls.shards = [generate(cls.cfg, cls.tmp / f"s{i}.h5", manifest_path=cls.man, shard=(i, 2))
                      for i in range(2)]
        cls.merged = merge.merge(cls.shards, cls.tmp / "merged.h5", manifest_path=cls.man)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_parse_shard(self):
        self.assertEqual(gen.parse_shard("3/10"), (3, 10))
        for bad in ("10/10", "-1/4", "a/b", "1", "0/0"):
            with self.assertRaises(ValueError):
                gen.parse_shard(bad)

    def test_empty_shard_is_refused_before_any_file(self):
        out = self.tmp / "empty.h5"
        with self.assertRaisesRegex(ValueError, "no episodes"):
            generate(tiny_cfg(n_episodes=3), out, manifest_path=self.man, shard=(3, 5))
        self.assertFalse(out.exists())

    def test_shards_cover_and_each_has_own_files_and_row(self):
        keys = []
        for i, p in enumerate(self.shards):
            with h5py.File(p, "r") as f:
                keys += list(f["episodes"].keys())
                self.assertEqual((int(f["meta"].attrs["shard_i"]), int(f["meta"].attrs["shard_n"])), (i, 2))
                self.assertEqual(int(f["meta"].attrs["n_episodes"]), 6)
            self.assertTrue(p.with_suffix(".json").exists())
        self.assertEqual(sorted(keys), [f"{k:05d}" for k in range(6)])
        self.assertEqual(len(mf.read_manifest(self.man)), 4)   # full + 2 shards + merge

    def test_sharded_equals_unsharded(self):
        # Bitwise. Shard 1 holds one geometric episode (k = 1; 0 and 4 are in shard 0). It failed
        # here on x86 (MKL) until gen._run_geometric stopped simulating a lone vehicle alone (2026-11-14).
        ref = read_all(self.full)
        got = {}
        for p in self.shards:
            r = read_all(p)
            for k, v in r.items():
                if k != "_splits":
                    got[k] = v
        self.assertEqual(set(got), {k for k in ref if k != "_splits"})
        for k, v in got.items():
            for name in ("t", "x", "a", "x_ref"):
                np.testing.assert_array_equal(v[name], ref[k][name], err_msg=f"{k}/{name}")
            self.assertEqual(v["attrs"], ref[k]["attrs"])

    def test_merged_equals_unsharded_and_splits_recomputed(self):
        ref, mer = read_all(self.full), read_all(self.merged)
        self.assertEqual(set(ref), set(mer))
        for k in ref:
            if k == "_splits":
                for s in gen.SPLITS:
                    np.testing.assert_array_equal(mer[k][s], ref[k][s])
                continue
            for name in ("t", "x", "a", "x_ref"):
                np.testing.assert_array_equal(mer[k][name], ref[k][name])
        exp = gen.make_splits(6, self.cfg.split_fracs, self.cfg.seed)
        for s in gen.SPLITS:
            np.testing.assert_array_equal(mer["_splits"][s], exp[s])
        side = json.loads(self.merged.with_suffix(".json").read_text())
        self.assertEqual(side["sha256"], hashlib.sha256(self.merged.read_bytes()).hexdigest())
        self.assertEqual(side["config_hash"], config_hash(self.cfg))

    def test_geo_batch_does_not_change_episodes(self):
        """geo_batch = 1 simulates every geometric episode alone; bitwise equal to one batch of 4."""
        lone, batch = (read_all(generate(tiny_cfg(n_episodes=4, episode_s=1.0, p_mppi=0.0, geo_batch=b),
                                         self.tmp / f"geo{b}.h5", manifest_path=self.tmp / "m_geo.csv"))
                       for b in (1, 4))
        for k in (f"{i:05d}" for i in range(4)):
            for name in ("x", "a"):
                np.testing.assert_array_equal(lone[k][name], batch[k][name], err_msg=f"{k}/{name}")

    def test_merged_loads_with_windows(self):
        full, mer = windows(self.full, H, U), windows(self.merged, H, U)
        self.assertGreater(len(mer), 0)
        self.assertEqual(len(mer), len(full))
        for split in gen.SPLITS:
            self.assertEqual(len(windows(self.merged, H, U, split=split)),
                             len(windows(self.full, H, U, split=split)))
        xh, ah, af, xf = next(iter(DataLoader(mer, batch_size=4)))
        self.assertEqual((xh.shape[1:], ah.shape[1:], af.shape[1:], xf.shape[1:]),
                         ((H, 18), (H, 4), (U, 4), (U, 18)))

    def test_merge_rejects_incomplete_and_existing(self):
        with self.assertRaises(ValueError):
            merge.merge(self.shards[:1], self.tmp / "bad.h5", manifest_path=self.man)
        with self.assertRaises(FileExistsError):
            merge.merge(self.shards, self.merged, manifest_path=self.man)

    def test_inertia_valid_in_data_and_logged(self):
        side = json.loads(self.full.with_suffix(".json").read_text())
        self.assertTrue(side["inertia"]["triangle"])
        total = 0
        with h5py.File(self.full, "r") as f:
            for g in f["episodes"].values():
                J = g.attrs["inertia"]
                self.assertTrue(all(J[i] <= J[(i + 1) % 3] + J[(i + 2) % 3] for i in range(3)))
                total += int(g.attrs["inertia_rejected"])
        self.assertEqual(total, side["inertia"]["rejected"])

    def test_true_params_expert_uses_episode_params(self):
        seen = []
        real = gen.ExactQuadModel

        def spy(params, *a, **k):
            seen.append(params)
            return real(params, *a, **k)

        for mode, cfg in (("true_params", tiny_cfg(n_episodes=3, episode_s=1.0, p_mppi=1.0)),
                          ("nominal", tiny_cfg(n_episodes=3, episode_s=1.0, p_mppi=1.0,
                                               mppi_expert="nominal"))):
            seen.clear()
            with mock.patch.object(gen, "ExactQuadModel", spy):
                p = generate(cfg, self.tmp / f"spy_{mode}.h5", manifest_path=self.man)
            nominal = gen._platform(cfg)
            with h5py.File(p, "r") as f:
                eps = [{n: tuple(np.atleast_1d(g.attrs[n]).tolist()) for n in ("mass", "inertia", "drag")}
                       for _, g in sorted(f["episodes"].items())]
            self.assertEqual(len(seen), 3)
            for m, e in zip(seen, eps):
                if mode == "true_params":
                    self.assertEqual((m.mass,), e["mass"])
                    self.assertEqual(tuple(m.inertia), e["inertia"])
                    self.assertNotEqual(m.mass, nominal.mass)
                else:
                    self.assertEqual(m, nominal)

    def test_configs(self):
        from latmpc.config import load_yaml
        root = gen.EXPERIMENT_DIR / "configs"
        c5 = load_yaml(root / "data_5k.yaml", DataGenConfig)
        c5.validate()
        self.assertEqual((c5.n_episodes, c5.episode_s, c5.p_mppi), (5000, 10.0, 0.3))
        self.assertEqual(c5.mppi_expert, "true_params")
        self.assertTrue(c5.inertia_triangle)
        self.assertEqual((c5.mppi.noise_space, c5.mppi.lam, c5.mppi.cost_norm), ("motor", 100.0, False))
        for ax in "xyz":
            self.assertEqual([tuple(k) for k in c5.kernels[ax]], [tuple(k) for k in CALIBRATED_KERNELS[ax]], ax)
        old = load_yaml(root / "data_smoke.yaml", DataGenConfig)       # old dataset's meaning
        self.assertEqual((old.mppi.noise_space, old.mppi.cost_norm, old.mppi.U, old.mppi.lam),
                         ("motor", False, 20, 100.0))   # the Nov 6 L-04 smoke run predates wrench noise (L-12)
        self.assertEqual((old.mppi_expert, old.inertia_triangle), ("nominal", False))
        self.assertEqual({a: [tuple(k) for k in ks] for a, ks in old.kernels.items()},
                         {a: [tuple(k) for k in ks] for a, ks in DEFAULT_KERNELS.items()})



class TestTiltGuard(unittest.TestCase):
    """max_tilt_deg truncates and flags tumbling episodes the 5 m guard misses (review 2026-11-09)."""

    def test_guard_truncates_and_flags(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tight = read_all(generate(small_cfg(max_tilt_deg=1.0, p_mppi=0.0, n_episodes=4), d / "t.h5",
                                      manifest_path=d / "m.csv"))   # starts tilt up to 15 deg
            off = read_all(generate(small_cfg(max_tilt_deg=180.0, p_mppi=0.0, n_episodes=4), d / "o.h5",
                                    manifest_path=d / "m.csv"))
            eps_t = {k: v for k, v in tight.items() if not k.startswith("_")}
            eps_o = {k: v for k, v in off.items() if not k.startswith("_")}
            self.assertTrue(all(e["attrs"]["diverged"] for e in eps_t.values()))
            self.assertFalse(any(e["attrs"]["diverged"] for e in eps_o.values()))
            for k, e in eps_t.items():
                self.assertLess(e["x"].shape[0], eps_o[k]["x"].shape[0])            # truncated
                tilt = np.degrees(np.arccos(np.clip(e["x"][:, 14], -1, 1)))
                self.assertTrue((tilt <= 1.0).all())                                 # nothing past the limit kept


if __name__ == "__main__":
    unittest.main()
