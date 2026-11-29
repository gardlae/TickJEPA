"""L-27 (PREREG amendment A4 draft, escalation; D-059 a): lemniscate reference, perception neighbour, A4 grids.

* off by default: GP references, an existing config's row (config hash, notes, ref_id, metrics) and every
  frozen grid's run keys are as recorded on the code before L-27 (git 48d7c2c0, 2026-11-22, clean tree);
* ``lemniscate_reference``: start at rest, steady peak speed, exact jets (finite differences), the figure-eight
  geometry, seeded parameters, actuator limits on the nominal plant and on Table I draws;
* the loop's ``reference:`` key and neighbour contract (refusals, notes, stop on error);
* the sweep's ``vit30`` neighbour (tiny ViT, real processes, placement) and the timing CLI's ``--neighbour``;
* the escalation stage of ``latmpc.analysis.prereg`` (same rules, own grids). The six A4 grids and
  ``tools/esc_replay_grids.py`` are in test_escalation_private.py.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from tests._release import needs, needs_run_log  # noqa: E402

LM = Path(__file__).resolve().parents[1]
FROZEN = LM / "configs" / "prereg"
BASE = FROZEN / "base_episode.yaml"
CONST = 'clock={"mode": "CONSTANT", "synth": {"n": 50, "lam": 0.8, "m": 0.0, "mean_run": 1.0}}'
LEM = 'reference={"kind": "lemniscate"}'
ESC = ("esc_pilot_orin_gpu", "esc_pilot_orin_cpu", "esc_pilot_pi5", "esc_pilot_cloud_live",
       "esc_pilot_l3_orin_gpu", "esc_pilot_l3_cloud_live")
ESC_REPLAY = ("esc_replay_pi5", "esc_replay_cloud_x86",       # A4: frozen with the amendment (2026-11-22)
              "esc_replay_orin_nano")                         # and from the Orin's 15W-jc traces (dated A4 line)

# Recorded 2026-11-22 on git 48d7c2c0 (clean tree), before any L-27 change. sha256[:16] of the float64 bytes of
# (x_ref, a_ref, a_cmd, p, v, a, j, s) of gp_reference(seed, 200, CALIBRATED_KERNELS, params=nominal, dt=0.01).
PIN_GP = {0: "4b21d1af52c6a4e4", 1: "8d91746b10ae9ed7"}
# run_from_config(base_episode.yaml, T_s=0.3, CONST, model nominal, ref_seed=1), same code and date.
PIN_ROW = {"config_hash": "84f0e7734fcb", "ref_id": "gp1", "contention": "",
           "notes": "config=base_episode.yaml; prereg=v1; action_bounds=0..12.753; ref_kernels=calibrated; "
                    "rmse_att in deg; run_hist={}; stale_frac=0.033; crashed=0; crash_rule=L-37; planner=python",
           "rmse_pos": "0.007475898669239414", "rmse_att": "0.2712060403102778"}
PIN_ROW_OV = ["T_s=0.3", CONST, 'model={"kind": "nominal"}', "ref_seed=1"]
# sha256[:16] over "<file>:<grid hash>:<sorted run keys>\n" of every frozen grid before A4 (same code and date).
PIN_FROZEN_KEYS = "6d9868a10f4e6aea"


def _sha(*arrs) -> str:
    h = hashlib.sha256()
    for a in arrs:
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


def _run(ov, td, cfg=BASE, neighbour=None):
    """run_from_config with the manifest cfg captured."""
    from latmpc.runtime import loop
    cap = {}
    real = loop._manifest.append_row

    def append(row, path, cfg=None, **k):
        cap["cfg"] = cfg
        return real(row, path, cfg=cfg, **k)

    with mock.patch.object(loop._manifest, "append_row", append):
        res = loop.run_from_config(cfg, Path(td) / "m.csv", overrides=list(ov), neighbour=neighbour)
    return res, cap


def v1_grid_files():
    from latmpc.analysis.sealed_any import A6_GRID_JOBS      # A6 grids are not v1 grids
    return sorted(p for p in FROZEN.glob("*.yaml") if p.name != "base_episode.yaml"
                  and not p.name.startswith(("esc_", "esc2_")) and p.stem not in A6_GRID_JOBS)   # A4, A5, A6 files


# --------------------------------------------------------------------------- off by default

class TestOffByDefault(unittest.TestCase):
    def test_gp_references_bit_identical(self):
        from latmpc.sim.quad import load_nominal
        from latmpc.sim.refgen import CALIBRATED_KERNELS, gp_reference
        for seed, pin in PIN_GP.items():
            r = gp_reference(seed, 200, CALIBRATED_KERNELS, params=load_nominal(), dt=0.01)
            self.assertEqual(_sha(r.x_ref, r.a_ref, r.a_cmd, r.p, r.v, r.a, r.j, r.s), pin)

    # repr of a float sum is bit-exact only on the CPU that recorded it (CI runners differ in the last digit)
    @needs("traces", "results/devpoint")
    def test_existing_row_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            for extra in ([], ["reference=null"]):
                with self.subTest(extra=extra):
                    res, cap = _run(PIN_ROW_OV + extra, td)
                    row = res.manifest_row
                    for k in ("config_hash", "ref_id", "contention", "notes"):
                        self.assertEqual(row[k], PIN_ROW[k], k)
                    self.assertEqual(repr(res.metrics["rmse_pos"]), PIN_ROW["rmse_pos"])
                    self.assertEqual(repr(res.metrics["rmse_att"]), PIN_ROW["rmse_att"])
                    self.assertNotIn("reference", cap["cfg"])
                    self.assertNotIn("neighbour", row["notes"])

    @needs("traces", "results/devpoint")
    def test_frozen_grid_keys_unchanged(self):
        from latmpc.sweep import load_grid
        h = hashlib.sha256()
        for p in v1_grid_files():
            g = load_grid(p)
            h.update((p.name + ":" + g.hash + ":" + ",".join(j.key for j in g.jobs) + "\n").encode())
        self.assertEqual(h.hexdigest()[:16], PIN_FROZEN_KEYS)

    @needs("traces", "results/devpoint")
    def test_no_v1_grid_sets_the_new_keys_or_a_neighbour(self):
        from latmpc.sweep import NEIGHBOURS, load_grid, make_neighbour
        from latmpc.runtime.loop import apply_overrides
        base = yaml.safe_load(BASE.read_text())
        self.assertNotIn("reference", base)
        for p in v1_grid_files():
            c = yaml.safe_load(p.read_text())
            with self.subTest(file=p.name):
                self.assertNotIn("reference", c.get("set") or {})
                labels = {e["set"].get("contention") for e in c["axes"].get("contention", [])}
                self.assertFalse(labels & set(NEIGHBOURS))
                g = load_grid(p)
                resolved = apply_overrides(copy.deepcopy(base), list(g.jobs[0].overrides))
                self.assertIsNone(make_neighbour(resolved, "unused", "t"))

    def test_neighbour_defaults_unchanged(self):
        from latmpc.runtime.stress import GpuNeighbour
        nb = GpuNeighbour("unused")
        self.assertEqual(nb.kw, {"rate": 30.0, "seed": 0, "device": "cuda", "fp16": False, "size": "s"})

    def test_timing_cli_default_has_no_neighbour(self):
        from latmpc.timing.cli import build_parser
        a = build_parser().parse_args(["--backend", "torch-cpu"])
        self.assertIsNone(a.neighbour)
        self.assertIsNone(a.neighbour_cpus)


# --------------------------------------------------------------------------- lemniscate

class TestLemniscate(unittest.TestCase):
    H = 1e-3

    @classmethod
    def setUpClass(cls):
        from latmpc.sim.quad import load_nominal
        from latmpc.sim.refgen import lemniscate_reference
        cls.nom = load_nominal()
        cls.refs = {s: lemniscate_reference(s, 9001, params=cls.nom, dt=cls.H) for s in (0, 1, 2)}

    def test_defaults_match_the_design(self):
        import inspect
        from latmpc.sim.refgen import LEMNISCATE_DEFAULTS, lemniscate_reference
        sig = inspect.signature(lemniscate_reference).parameters
        self.assertEqual(LEMNISCATE_DEFAULTS, {"speed": 7.0, "period": 6.0, "ramp_s": 1.5})
        for k, v in LEMNISCATE_DEFAULTS.items():
            self.assertEqual(sig[k].default, v)

    def test_starts_at_rest_level_at_p0(self):
        from latmpc.sim.refgen import lemniscate_reference
        for s in range(5):
            r = lemniscate_reference(s, 50, params=self.nom, dt=0.01, p0=(1.0, -2.0, 3.0))
            np.testing.assert_allclose(r.p[0], (1.0, -2.0, 3.0), atol=1e-12)
            for name in ("v", "a", "j", "s"):
                self.assertLess(np.abs(getattr(r, name)[0]).max(), 1e-12, (s, name))
            np.testing.assert_allclose(r.x_ref[0, 6:15].reshape(3, 3), np.eye(3), atol=1e-12)   # level, yaw 0
            self.assertLess(np.abs(r.x_ref[0, 15:18]).max(), 1e-12)
            np.testing.assert_allclose(r.p[:, 2], 3.0, atol=1e-12)                            # start altitude
            self.assertTrue((r.yaw == 0).all())

    def test_steady_peak_speed(self):
        from latmpc.sim.refgen import lemniscate_reference
        for speed in (7.0, 3.0):
            for s, r in ((s, lemniscate_reference(s, 9001, speed=speed, params=self.nom, dt=self.H)) for s in (0, 1)):
                sp = np.linalg.norm(r.v, axis=1)
                steady = sp[r.t >= 1.5]
                with self.subTest(speed=speed, seed=s):
                    self.assertLess(abs(steady.max() - speed), 0.01 * speed)
                    self.assertLessEqual(steady.max(), speed * (1 + 1e-9))
                    self.assertLessEqual(sp.max(), speed * (1 + 1e-9))     # the ramp never overshoots

    def test_jets_match_finite_differences(self):
        h = self.H
        for s, r in self.refs.items():
            R = r.x_ref[:, 6:15].reshape(-1, 3, 3)
            om = r.x_ref[:, 15:18]
            dR = (R[2:] - R[:-2]) / (2 * h)
            W = np.swapaxes(R[1:-1], 1, 2) @ dR
            om_fd = 0.5 * np.stack((W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]), -1)
            pairs = (("p", r.p, r.v), ("v", r.v, r.a), ("a", r.a, r.j), ("j", r.j, r.s), ("omega", om, r.omega_dot))
            for name, x, dx in pairs:
                fd = (x[2:] - x[:-2]) / (2 * h)
                with self.subTest(seed=s, of=name):
                    self.assertLess(np.abs(fd - dx[1:-1]).max(), 1e-4 * max(1.0, np.abs(dx).max()))
            self.assertLess(np.abs(om_fd - om[1:-1]).max(), 1e-4 * max(1.0, np.abs(om).max()))

    def test_figure_eight_geometry_and_period(self):
        from latmpc.sim.refgen import lemniscate_params
        for s, r in self.refs.items():
            theta, u0, direction = lemniscate_params(s)
            A = 7.0 / (math.sqrt(2.0) * 2.0 * math.pi / 6.0)
            c, sn = math.cos(theta), math.sin(theta)
            q = r.p[:, :2] - r.p[0, :2]
            x0, y0 = A * math.sin(u0), 0.5 * A * math.sin(2 * u0)
            xb = c * q[:, 0] + sn * q[:, 1] + x0                      # back to the curve's own frame
            yb = -sn * q[:, 0] + c * q[:, 1] + y0
            # Gerono: y^2 = x^2 (1 - x^2 / A^2), extents A and A / 2
            np.testing.assert_allclose(yb ** 2, xb ** 2 * (1 - xb ** 2 / A ** 2), atol=1e-9)
            steady = r.t >= 1.5
            self.assertAlmostEqual(np.abs(xb[steady]).max(), A, delta=1e-3)
            self.assertAlmostEqual(np.abs(yb[steady]).max(), A / 2, delta=1e-3)
            k = int(round(6.0 / self.H))                               # one lap after the ramp
            i = np.where(steady)[0][:100]
            np.testing.assert_allclose(r.p[i + k], r.p[i], atol=1e-9)

    def test_seeded_and_isolated(self):
        from latmpc.sim.refgen import lemniscate_params, lemniscate_reference
        st = np.random.get_state()
        a, b, c = (lemniscate_reference(s, 300, params=self.nom, dt=0.01) for s in (4, 4, 5))
        self.assertEqual(st[1].tobytes(), np.random.get_state()[1].tobytes())   # no global RNG use
        np.testing.assert_array_equal(a.x_ref, b.x_ref)
        self.assertFalse(np.array_equal(a.x_ref, c.x_ref))
        ps = [lemniscate_params(s) for s in range(20)]
        self.assertTrue(all(0 <= t < 2 * math.pi and 0 <= u < 2 * math.pi and d in (-1.0, 1.0) for t, u, d in ps))
        self.assertEqual({d for _, _, d in ps}, {-1.0, 1.0})
        self.assertEqual(a.seed, 4)

    def test_bad_inputs(self):
        from latmpc.sim.refgen import lemniscate_reference
        for kw in ({"speed": 0}, {"period": -1}, {"ramp_s": -0.1}, {"dt": 0}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                lemniscate_reference(0, 10, **kw)
        with self.assertRaises(ValueError):
            lemniscate_reference(-1, 10)
        with self.assertRaises(ValueError):
            lemniscate_reference(0, 0)

    def test_within_limits_nominal(self):
        """The pilot's refs lem0 and lem1 on the nominal plant, a_ref and a_cmd; a_ref for lem0-lem8.
        Measured 2026-11-22: lem9 needs negative thrust in the ramp (t 0.72-0.79 s) on the nominal plant."""
        from latmpc.sim.refgen import lemniscate_reference
        for s in range(9):
            r = lemniscate_reference(s, 1301, params=self.nom, dt=0.01)
            with self.subTest(ref=s):
                self.assertTrue(r.within_limits(self.nom, "a_ref"))
                if s in (0, 1):
                    self.assertTrue(r.within_limits(self.nom, "a_cmd"))

    def test_within_limits_table1_draws(self):
        """20 Table I draws (tune.draw_plant 0-19) on lem0 and lem1, flat-mapped with each draw's parameters.
        Measured 2026-11-22 at the A4 design (7 m/s, 6 s, ramp 1.5 s): draw 11 (mass x0.52, motor lag x6.9)
        leaves the a_ref bounds and draws 11 and 18 the a_cmd bounds, inside the ramp (11's a_cmd also after
        it); the others stay inside. The pilot's draws 0-2 stay inside on both."""
        from latmpc.plan.tune import draw_plant
        from latmpc.sim.refgen import lemniscate_reference
        bad_ref, bad_cmd = set(), set()
        for d in range(20):
            P = draw_plant(d, self.nom)
            for s in (0, 1):
                r = lemniscate_reference(s, 1301, params=P, dt=0.01)
                if not r.within_limits(P, "a_ref"):
                    bad_ref.add(d)
                if not r.within_limits(P, "a_cmd"):
                    bad_cmd.add(d)
        self.assertLessEqual(bad_ref, {11})
        self.assertLessEqual(bad_cmd, {11, 18})
        self.assertFalse((bad_ref | bad_cmd) & {0, 1, 2})

    @staticmethod
    def _out(r, P, which):
        a = getattr(r, which)
        return (a.min(1) < P.a_min) | (a.max(1) > P.a_max)

    def test_ramp_rule_keeps_1_5_s(self):
        """Coordinator rule (2026-11-22): use the smallest ramp_s in {2.0, 2.5, 3.0} at which a_ref and a_cmd stay
        within [a_min, a_max] for the nominal plant x lem0-lem9 and Table I draws 0-19 x lem0-lem4; if none does,
        keep 1.5 s. Measured 2026-11-22 (a_ref / a_cmd out): ramp 1.5: nominal lem9; draws {11, 13, 18} /
        {0, 3, 11, 13, 18}. 2.0 and 2.5: nominal inside; draws {11, 18} / {11, 18}. 3.0: nominal inside; draws
        {11} / {11}. Draw 11 (mass x0.52, motor lag x6.9) leaves the a_cmd bounds in steady flight, a full lap after
        the ramp, so no ramp length satisfies the rule: 1.5 s stays (LEMNISCATE_DEFAULTS)."""
        from latmpc.plan.tune import draw_plant
        from latmpc.sim.refgen import LEMNISCATE_DEFAULTS, lemniscate_reference
        draws = {d: draw_plant(d, self.nom) for d in range(20)}

        def fails(ramp, plant_ids):
            out = set()
            for s in range(10):
                r = lemniscate_reference(s, 1301, params=self.nom, dt=0.01, ramp_s=ramp)
                if any(self._out(r, self.nom, w).any() for w in ("a_ref", "a_cmd")):
                    out.add(("nominal", s))
            for d in plant_ids:
                for s in range(5):
                    r = lemniscate_reference(s, 1301, params=draws[d], dt=0.01, ramp_s=ramp)
                    for w in ("a_ref", "a_cmd"):
                        if self._out(r, draws[d], w).any():
                            out.add((w, d))
            return out
        for ramp in (2.0, 2.5):        # one failing draw is enough to reject a ramp
            self.assertTrue(fails(ramp, (11,)), ramp)
        self.assertEqual(fails(3.0, range(20)), {("a_ref", 11), ("a_cmd", 11)})     # the full rule at 3.0 s
        r = lemniscate_reference(0, 1301, params=draws[11], dt=0.01, ramp_s=3.0)
        self.assertTrue(self._out(r, draws[11], "a_cmd")[r.t >= 3.0 + 6.0].any())    # steady state, a lap later
        self.assertEqual(LEMNISCATE_DEFAULTS["ramp_s"], 1.5)


# --------------------------------------------------------------------------- loop: reference key, neighbour contract

class _FakeNeighbour:
    label = "vit30"

    def __init__(self, summaries=None):
        self.n_stop = 0
        self.summaries = [{"device": "cpu", "achieved_hz": 29.5, "p50_latency_s": 0.0123, "cpus": [0, 1],
                           "size": "s"}] if summaries is None else summaries

    def stop(self):
        self.n_stop += 1
        return self.summaries


class TestLoopReference(unittest.TestCase):
    def test_lemniscate_row(self):
        with tempfile.TemporaryDirectory() as td:
            res, cap = _run(PIN_ROW_OV + [LEM], td)
        row = res.manifest_row
        self.assertEqual(row["ref_id"], "lem1")
        self.assertIn("; ref_kernels=lemniscate;", row["notes"])
        self.assertEqual(cap["cfg"]["reference"], {"kind": "lemniscate", "speed": 7.0, "period": 6.0, "ramp_s": 1.5})
        self.assertNotEqual(row["config_hash"], PIN_ROW["config_hash"])
        self.assertLess(np.abs(res.x[0, 3:6]).max(), 1e-12)                  # starts at rest

    def test_partial_block_takes_defaults_and_bad_blocks_raise(self):
        from latmpc.runtime.loop import reference_spec, run_from_config
        self.assertEqual(reference_spec({"reference": {"kind": "lemniscate", "speed": 5}}),
                         {"kind": "lemniscate", "speed": 5.0, "period": 6.0, "ramp_s": 1.5})
        self.assertIsNone(reference_spec({}))
        self.assertIsNone(reference_spec({"reference": None}))
        for bad in ('reference={"kind": "circle"}', 'reference={"kind": "lemniscate", "amp": 1}', 'reference="x"'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_from_config(BASE, None, overrides=["T_s=0.1", CONST, bad])
        with self.assertRaises(ValueError):
            run_from_config(BASE, None, overrides=["T_s=0.1", CONST, LEM, "kernels=default"])

    def test_neighbour_contract_refusals(self):
        from latmpc.runtime.loop import run_from_config
        with self.assertRaises(ValueError):       # a LIVE vit30 cell without its neighbour
            run_from_config(BASE, None, overrides=["T_s=0.1", 'clock={"mode": "LIVE"}', 'contention="vit30"'])
        with self.assertRaises(ValueError):       # a neighbour beside a non-LIVE cell
            run_from_config(BASE, None, overrides=["T_s=0.1", CONST, 'contention="vit30"'], neighbour=_FakeNeighbour())
        with self.assertRaises(ValueError):       # a neighbour beside an unlabelled LIVE cell
            run_from_config(BASE, None, overrides=["T_s=0.1", 'clock={"mode": "LIVE"}'], neighbour=_FakeNeighbour())

    def test_run_episode_stops_neighbour_and_writes_its_notes(self):
        from latmpc.plan import ExactQuadModel, MPPIConfig
        from latmpc.runtime import clock as ck
        from latmpc.runtime.loop import run_episode
        from latmpc.sim.refgen import lemniscate_reference
        nom = self._nom()
        ref = lemniscate_reference(0, 160, params=nom, dt=0.01)
        cfg = MPPIConfig(S=16, U=4, lam=100.0, chunk=8, use_cuda_graphs=False, cost_norm=False)
        with tempfile.TemporaryDirectory() as td:
            nb = _FakeNeighbour()
            res = run_episode(ExactQuadModel(nom, dt_sim=0.025), cfg, None, ck.ConstantClock(ck.Trace.zeros(1)), ref,
                              nom, T_s=0.3, dt_sim=5e-3, manifest_path=Path(td) / "m.csv", contention="vit30",
                              neighbour=nb, ref_id="lem0")
            self.assertEqual(nb.n_stop, 1)
            self.assertRegex(res.manifest_row["notes"], r"; neighbour=vit30; neighbour_device=cpu; neighbour_hz=29\.50; "
                                                         r"neighbour_p50_s=0\.01230; neighbour_cpus=0,1; planner=python$")
            dead = _FakeNeighbour(summaries=[])
            with self.assertRaises(RuntimeError):     # it died: no row claims contention that did not run
                run_episode(ExactQuadModel(nom, dt_sim=0.025), cfg, None, ck.ConstantClock(ck.Trace.zeros(1)), ref,
                            nom, T_s=0.3, dt_sim=5e-3, manifest_path=Path(td) / "m2.csv", neighbour=dead)
            self.assertEqual(dead.n_stop, 1)
            self.assertFalse((Path(td) / "m2.csv").exists())

    @staticmethod
    def _nom():
        from latmpc.sim.quad import load_nominal
        return load_nominal()


# --------------------------------------------------------------------------- sweep neighbour and timing CLI

def _tiny_live_grid(contention="vit30", ctrl_cpus=(0,)):
    return {"name": "esc_tiny", "base": "configs/prereg/base_episode.yaml",
            "set": {"T_s": 0.3, "mppi.S": 16, "mppi.U": 5, "mppi.chunk": 16, "reference": {"kind": "lemniscate"},
                    "policy": {"kind": "fixed", "S": 16, "U": 5}, "model": {"kind": "nominal"},
                    "device_name": "test-cpu", "ctrl_cpus": list(ctrl_cpus), "sim_cpus": None},
            "axes": {"model": [{"id": "nominal", "set": {}}],
                     "clock": [{"id": "LIVE", "set": {"clock": {"mode": "LIVE"}}}],
                     "contention": [{"id": contention or "none", "set": {"contention": contention}}],
                     "ref": [{"id": "lem0", "set": {"ref_seed": 0}}], "seed": [1]}}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


class TestSweepNeighbour(unittest.TestCase):
    def test_labels_agree(self):
        from latmpc import sweep
        from latmpc.runtime import loop, stress
        from latmpc.timing import cli
        self.assertEqual(sweep.NEIGHBOURS, {"vit30": 30.0})
        self.assertIs(sweep.NEIGHBOURS, stress.NEIGHBOURS)
        self.assertEqual(tuple(sweep.NEIGHBOURS), loop.NEIGHBOUR_LABELS)
        self.assertEqual(tuple(sweep.NEIGHBOURS), cli.NEIGHBOUR_CHOICES)

    def test_placement(self):
        from latmpc import sweep
        from latmpc.runtime.loop import apply_overrides
        g = sweep.load_grid(FROZEN / "esc_pilot_orin_cpu.yaml")
        base = yaml.safe_load(BASE.read_text())
        by_c = {}
        for j in g.jobs:
            by_c.setdefault(dict(j.ids)["contention"], j)
        res_v = apply_overrides(copy.deepcopy(base), list(by_c["vit30"].overrides))
        res_n = apply_overrides(copy.deepcopy(base), list(by_c["none"].overrides))
        self.assertIsNone(sweep.make_neighbour(res_n, "x", "t"))
        for cuda, dev in ((False, "cpu"), (True, "cuda")):
            with mock.patch("torch.cuda.is_available", return_value=cuda):
                nb = sweep.make_neighbour(res_v, "x", "t")
            with self.subTest(cuda=cuda):
                self.assertEqual(nb.kw["device"], dev)
                self.assertEqual(nb.kw["rate"], 30.0)
                self.assertEqual(nb.kw["threads"], 1)
                self.assertEqual(nb.kw["cpus"], [0, 1, 2, 3])       # the Orin CPU cell's ctrl_cpus
                self.assertEqual(nb.kw["seed"], int(res_v["seed"]))
                self.assertEqual(nb.label, "vit30")
        res_r = dict(res_v, clock={"mode": "REPLAY"})
        self.assertIsNone(sweep.make_neighbour(res_r, "x", "t"))   # non-LIVE: latency from the trace

    def test_live_cell_runs_inside_a_tiny_neighbour(self):
        from latmpc import manifest as M
        from latmpc import sweep
        g = sweep.load_grid(_tiny_live_grid())
        self.assertEqual(len(g.jobs), 1)
        with tempfile.TemporaryDirectory() as d:
            m, logd = Path(d) / "m.csv", Path(d) / "logs"
            started = []
            real_make = sweep.make_neighbour

            def spy(*a, **k):
                nb = real_make(*a, **k)
                started.append(nb)
                return nb
            with mock.patch.object(sweep, "make_neighbour", spy), mock.patch("torch.cuda.is_available", return_value=False), \
                    open(os.devnull, "w") as dn:
                c = sweep.run_share(g, g.jobs, m, logd, out=dn, neighbour_size="tiny")
            self.assertEqual(c["ran"], 1, c)
            row = M.read_manifest(m)[0]
            n = row["notes"]
            self.assertEqual(row["contention"], "vit30")
            self.assertEqual(row["ref_id"], "lem0")
            self.assertRegex(n, r"; neighbour=vit30; neighbour_device=cpu; neighbour_hz=[0-9.]+; "
                                r"neighbour_p50_s=[0-9.]+; neighbour_cpus=0; neighbour_size=tiny; planner=python$")
            self.assertGreater(float(n.split("neighbour_hz=")[1].split(";")[0]), 0)
            self.assertTrue((logd / "neighbour" / f"esc_tiny-{g.jobs[0].key}_gpu.csv").is_file())
            summ = json.loads((logd / "neighbour" / f"esc_tiny-{g.jobs[0].key}_gpu.json").read_text())
            self.assertEqual(summ["cpus"], [0])
            self.assertEqual(summ["threads"], 1)
            self.assertFalse(_alive(int(summ["pid"])))
            self.assertEqual(started[0].procs, [])

    def test_a_neighbour_that_does_not_start_fails_the_episode(self):
        from latmpc import sweep
        from latmpc.runtime import stress
        g = sweep.load_grid(_tiny_live_grid())

        def boom(self, wait=True):
            raise RuntimeError("stress worker did not start")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(stress.GpuNeighbour, "start", boom), \
                open(os.devnull, "w") as dn:
            m = Path(d) / "m.csv"
            c = sweep.run_share(g, g.jobs, m, None, out=dn, neighbour_size="tiny")
            self.assertEqual((c["ran"], c["failed"]), (0, 1))
            self.assertFalse(m.exists())

    def test_bad_cpu_fails_the_start_for_real(self):
        """A real worker whose affinity cannot be set exits before it is ready: start(wait=True) raises."""
        from latmpc.runtime.stress import GpuNeighbour
        with tempfile.TemporaryDirectory() as d:
            nb = GpuNeighbour(d, device="cpu", size="tiny", threads=1, cpus=[100000], label="vit30")
            with self.assertRaises(RuntimeError):
                nb.start(wait=True)
            self.assertEqual(nb.procs, [])


class TestTimingCliNeighbour(unittest.TestCase):
    def _args(self, d, out_dir):
        return ["--backend", "torch-cpu", "--model", "exact", "--what", "plan", "--S", "16", "--U", "5",
                "--n-warmup", "2", "--n-reps", "5", "--device", "test-cpu", "--device-mode", "m", "--power", "none",
                "--out-dir", str(out_dir), "--manifest", str(Path(d) / "m.csv"), "--neighbour", "vit30",
                "--neighbour-size", "tiny", "--neighbour-cpus", "0"]

    def test_refuses_a_folder_without_the_suffix(self):
        from latmpc.timing import cli
        with tempfile.TemporaryDirectory() as d, self.assertRaises(SystemExit):
            cli.main(self._args(d, Path(d) / "u" / "m" / "timing" / "exact"))
        with self.assertRaises(SystemExit):
            cli.main(["--backend", "torch-cpu", "--neighbour-cpus", "0"])     # needs --neighbour

    def test_records_under_vit30(self):
        from latmpc import manifest as M
        from latmpc.timing import cli
        with tempfile.TemporaryDirectory() as d, mock.patch("torch.cuda.is_available", return_value=False):
            out = Path(d) / "u" / "m+vit30" / "timing" / "exact"
            with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn):
                self.assertEqual(cli.main(self._args(d, out)), 0)
            row = M.read_manifest(Path(d) / "m.csv")[0]
            self.assertEqual(row["device_mode"], "m+vit30")
            self.assertIn("neighbour=vit30; neighbour_device=cpu; neighbour_cpus=0; neighbour_size=tiny", row["notes"])
            self.assertTrue(Path(row["trace_path"]).is_file())
            self.assertTrue(str(row["trace_path"]).startswith(str(out)))
            js = sorted((out / "neighbour").glob("neighbour_vit30_*_gpu.json"))
            self.assertEqual(len(js), 1)
            summ = json.loads(js[0].read_text())
            self.assertGreater(summ["n"], 0)
            cells = json.loads(js[0].with_name(js[0].name.replace("_gpu.json", "_cells.json")).read_text())  # R1
            self.assertEqual((cells["neighbour"], cells["summary"]), ("vit30", js[0].name))
            [c] = cells["cells"]
            self.assertEqual((c["trace"], c["run_id"], c["S"], c["U"]), (Path(row["trace_path"]).name, row["run_id"], 16, 5))
            self.assertEqual(c["sha256"], hashlib.sha256(Path(row["trace_path"]).read_bytes()).hexdigest())
            self.assertTrue(summ["start_time"] <= c["t_start"] < c["t_end"] <= summ["end_time"])
            self.assertGreaterEqual(c["neighbour_n"], 1)

    def _cells(self, d, out, S=("16", "24")):
        a = self._args(d, out)
        a[a.index("--S") + 1:a.index("--S") + 2] = list(S)
        return a

    def _written(self, d, out):
        """(manifest S values, trace files, cells files) the command left behind."""
        from latmpc import manifest as M
        rows = M.read_manifest(Path(d) / "m.csv") if (Path(d) / "m.csv").exists() else []
        return ([int(r["S"]) for r in rows], sorted(p.name for p in out.glob("timing_*.csv")),
                sorted((out / "neighbour").glob("*_cells.json")))

    def test_r1_dead_neighbour_writes_nothing_of_the_grid(self):
        """A4 critic fix R1 and re-check R1-a: alive before and after each cell, and all or nothing: a death at any
        point leaves no trace, row or cells file, so a re-run records the whole grid again."""
        from latmpc.timing import cli
        for alive in ([True, True, True, False],      # dies during the second cell, after the first passed
                      [True, False],                  # dies during the first
                      [True, True, False]):           # dead before the second
            with self.subTest(alive=alive), tempfile.TemporaryDirectory() as d, \
                    mock.patch("torch.cuda.is_available", return_value=False), \
                    mock.patch.object(cli, "_alive", side_effect=alive + [False] * 4):
                out = Path(d) / "u" / "m+vit30" / "timing" / "exact"
                with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn), mock.patch("sys.stderr", dn):
                    self.assertEqual(cli.main(self._cells(d, out)), 1)
                self.assertEqual(self._written(d, out), ([], [], []))

    def _killing(self, cli, kill_at):
        """Patches that SIGKILL the real neighbour right after the ``kill_at``-th cell is recorded (1-based)."""
        import signal
        held, real_start, real_grid = {"n": 0}, cli._start_neighbour, cli._record_grid

        def start(a):
            nb, note = real_start(a)
            held["nb"] = nb
            return nb, note

        def grid(*args, **kw):
            res = real_grid(*args, **kw)
            held["n"] += 1
            if held["n"] == kill_at:
                p = held["nb"].procs[0]
                os.kill(p.pid, signal.SIGKILL)
                p.join(10)
            return res
        return mock.patch.object(cli, "_start_neighbour", start), mock.patch.object(cli, "_record_grid", grid)

    def test_r1_sigkilled_neighbour_writes_nothing_and_a_rerun_completes(self):
        """The critic's reproductions: SIGKILL during the first cell, and (R1-a) during the second of three after the
        first was recorded; nothing is written, exit 1, no summary; re-running records all three."""
        from latmpc.timing import cli
        for kill_at in (1, 2):
            with self.subTest(kill_at=kill_at), tempfile.TemporaryDirectory() as d, \
                    mock.patch("torch.cuda.is_available", return_value=False):
                out = Path(d) / "u" / "m+vit30" / "timing" / "exact"
                p1, p2 = self._killing(cli, kill_at)
                with p1, p2, open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn), mock.patch("sys.stderr", dn):
                    self.assertEqual(cli.main(self._cells(d, out, ("16", "24", "32"))), 1)
                self.assertEqual(self._written(d, out), ([], [], []))
                self.assertEqual(list((out / "neighbour").glob("*_gpu.json")), [])
                with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn):
                    self.assertEqual(cli.main(self._cells(d, out, ("16", "24", "32"))), 0)
                S, traces, cells = self._written(d, out)
                self.assertEqual((S, len(traces), len(cells)), ([16, 24, 32], 3, 1))
                self.assertEqual([c["S"] for c in json.loads(cells[0].read_text())["cells"]], [16, 24, 32])

    def test_r1_no_summary_or_a_stalled_neighbour_writes_nothing(self):
        """A neighbour that leaves no summary when stopped (it died after the last cell), or whose own log shows no
        inference inside a cell (a stall the alive check cannot see), fails the grid as a whole."""
        from latmpc.timing import cli
        real_start = cli._start_neighbour

        def start_nosum(a):
            nb, note = real_start(a)
            real_stop = nb.stop
            nb.stop = lambda *k: (real_stop(*k), [])[1]
            return nb, note
        for patch in (mock.patch.object(cli, "_start_neighbour", start_nosum),
                      mock.patch.object(cli, "_neighbour_starts", return_value=[])):
            with self.subTest(patch=patch.attribute), tempfile.TemporaryDirectory() as d, \
                    mock.patch("torch.cuda.is_available", return_value=False):
                out = Path(d) / "u" / "m+vit30" / "timing" / "exact"
                with patch, open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn), mock.patch("sys.stderr", dn):
                    self.assertEqual(cli.main(self._cells(d, out)), 1)
                self.assertEqual(self._written(d, out), ([], [], []))

    @needs("tools/esc_replay_grids.py")
    def test_r1_cli_output_feeds_the_generator(self):
        """End to end: the CLI's cells file and summary are what tools/esc_replay_grids.py checks (a tiny test ViT
        is refused as not ViT-S; the same record with size 's' passes)."""
        import importlib.util
        from latmpc import manifest as M
        from latmpc.timing import cli
        spec = importlib.util.spec_from_file_location("esc_replay_grids", LM / "tools" / "esc_replay_grids.py")
        gen = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gen)
        with tempfile.TemporaryDirectory() as d, mock.patch("torch.cuda.is_available", return_value=False):
            out = Path(d) / "u" / "m+vit30" / "timing" / "exact"
            with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn):
                self.assertEqual(cli.main(self._cells(d, out)), 0)
            traces = [Path(r["trace_path"]) for r in M.read_manifest(Path(d) / "m.csv")]
            self.assertEqual(len(traces), 2)
            for tr in traces:
                with self.assertRaisesRegex(SystemExit, "size 'tiny'"):
                    gen.check_neighbour(tr, "vit30")
            [sp] = (out / "neighbour").glob("*_gpu.json")
            sp.write_text(json.dumps(dict(json.loads(sp.read_text()), size="s")))
            for tr in traces:
                self.assertEqual(gen.check_neighbour(tr, "vit30"), sp)


# --------------------------------------------------------------------------- prereg escalation stage

class TestPreregEscalation(unittest.TestCase):
    @staticmethod
    def _to_esc(rows, contention=""):
        from latmpc.analysis import prereg as P
        v1 = {n: h for h, n in P.GRIDS.items()}
        esc = {n: h for h, n in P.ESC_GRIDS.items()}
        out = []
        for r in rows:
            r = dict(r)
            g = P.grid_of(r)
            r["notes"] = r["notes"].replace(f"sweep_grid={v1[g]}", f"sweep_grid={esc['esc_' + g]}")
            r["run_id"] = r["run_id"] + (f"-{contention}" if contention else "")
            r["contention"] = contention
            if contention:   # a real sweep key hashes the whole point, contention included: another contention level is
                # another key (prereg.confirmatory keeps the first row per key, D-068)
                r["notes"] = r["notes"].replace("sweep_key=k", f"sweep_key=k{contention}", 1)
            out.append(r)
        return out

    def test_stage_maps_v1_names_to_esc_copies(self):
        from latmpc.analysis import prereg as P
        self.assertEqual(P.stage_grids(P.ESCALATION, P.L1_GRIDS), P.ESC_L1_GRIDS)
        self.assertEqual(P.stage_grids(P.ESCALATION, P.L3_GRIDS), P.ESC_L3_GRIDS)
        self.assertEqual(P.stage_grids(P.ESCALATION, (P.PRECISION_GRID,)), ())
        with self.assertRaises(ValueError):
            P.stage_grids("nope", P.L1_GRIDS)

    def test_stages_never_mix(self):
        from latmpc.analysis import prereg as P
        from tests.test_prereg_scoring import l1_rows
        v1 = l1_rows()
        esc = self._to_esc(v1)
        self.assertEqual(len(P.confirmatory(esc, P.stage_grids("pilot", P.L1_GRIDS))[0]), 0)
        self.assertEqual(len(P.confirmatory(esc, P.stage_grids("sweep", P.L1_GRIDS))[0]), 0)
        self.assertEqual(len(P.confirmatory(v1, P.stage_grids(P.ESCALATION, P.L1_GRIDS))[0]), 0)
        self.assertEqual(len(P.confirmatory(esc, P.stage_grids(P.ESCALATION, P.L1_GRIDS))[0]), len(v1))

    def test_same_rules_on_the_esc_grids(self):
        from latmpc.analysis import prereg as P
        from tests.test_prereg_scoring import l1_rows, l3_rows, l4_rows
        for name, fn, rows in (("L1", P.score_l1, l1_rows()), ("L3", P.score_l3, l3_rows()),
                               ("L4", P.score_l4, l4_rows())):
            kw = {"n_boot": 200} if name != "L4" else {}
            a = fn(rows, "pilot", **kw)
            b = fn(self._to_esc(rows), P.ESCALATION, **kw)
            with self.subTest(bet=name):
                self.assertEqual(a["verdict"], b["verdict"])
                self.assertEqual(json.dumps(a, sort_keys=True, default=str), json.dumps(b, sort_keys=True, default=str))

    def test_contention_levels_are_kept_apart_in_pairs(self):
        from latmpc.analysis import prereg as P
        from tests.test_prereg_scoring import l3_rows, l4_rows
        rows = self._to_esc(l4_rows()) + self._to_esc(l4_rows(), contention="vit30")
        n1 = P.score_l4(self._to_esc(l4_rows()), P.ESCALATION)["cells"]["pi5/jepa_p2"]["n_pairs"]
        self.assertEqual(P.score_l4(rows, P.ESCALATION)["cells"]["pi5/jepa_p2"]["n_pairs"], 2 * n1)
        r3 = self._to_esc(l3_rows()) + self._to_esc(l3_rows(), contention="vit30")
        sec = P.score_l3(r3, P.ESCALATION, n_boot=100)["units"]["cloud-x86"]["anytime_secondary"]
        sec1 = P.score_l3(self._to_esc(l3_rows()), P.ESCALATION, n_boot=100)["units"]["cloud-x86"]["anytime_secondary"]
        self.assertEqual(sec["n_pairs"], 2 * sec1["n_pairs"])

    def test_l5_groups_split_by_contention(self):
        from latmpc.analysis import prereg as P
        from tests.test_prereg_scoring import l1_rows
        rows = [dict(r, j_per_s="7.0") for r in l1_rows() if r["device"] == "orin-nano"]
        esc = self._to_esc(rows) + [dict(r, j_per_s="9.0") for r in self._to_esc(rows, contention="vit30")]
        groups = P.score_l5(esc, P.ESCALATION)["median_j_per_s_per_B"]
        self.assertEqual(sorted(groups), ["orin-nano/MAXN_SUPER-jc", "orin-nano/MAXN_SUPER-jc/vit30"])
        self.assertEqual(sorted(P.score_l5(rows, "pilot")["median_j_per_s_per_B"]), ["orin-nano/MAXN_SUPER-jc"])

    def test_pi_is_an_l2_unit_on_the_escalation_stage_only(self):
        # A4 (PREREG section 10): "the Pi enters L2 only on the escalation stage" (esc_replay_pi5 frozen with A4)
        from latmpc.analysis import prereg as P
        self.assertIn("pi5", P.ESC_L2_UNITS)
        self.assertNotIn("pi5", P.L2_UNITS)
        self.assertEqual(P.ESC_L2_UNITS[:len(P.L2_UNITS)], P.L2_UNITS)

    def test_l2_not_run_until_replay_grids_are_frozen_and_g3_rule(self):
        from latmpc.analysis import prereg as P
        rep = P.score_l2([], P.ESCALATION)
        # A4 froze the Pi's and the cloud's REPLAY grids; with no rows, L2 is not run for want of rows
        self.assertTrue(rep["verdict"].startswith("not run"), rep["verdict"])
        self.assertNotIn("frozen yet", rep["verdict"])
        g = P.g3_outcome({"L1": {"verdict": P.KILL}, "L2": {"verdict": P.INCONC}, "L3": {"verdict": P.OFF}},
                         escalation=True)
        self.assertEqual(g["rule_outcome"], "go wide (L-15)")
        g = P.g3_outcome({b: {"verdict": P.KILL} for b in ("L1", "L2", "L3")},
                         {"grids": {k: {"rows": 0, "jobs": 5} for k in P.ESC_G3_INPUTS}}, escalation=True)
        self.assertEqual(g["rule_outcome"], P.ESC_NO_BET)
        self.assertEqual(len(g["short_grids"]), len(P.ESC_G3_INPUTS))
        self.assertFalse(g["complete"])

    def test_cli_escalation(self):
        from latmpc.analysis import prereg as P
        from latmpc.manifest import COLUMNS
        from tests.test_prereg_scoring import l1_rows
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "manifest.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                w.writeheader()
                w.writerows(self._to_esc(l1_rows()))
            with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn):
                self.assertEqual(P.main(["--manifest", str(man), "--escalation", "--out", d, "--n-boot", "100",
                                         "--no-cost-model"]), 0)
            rep = json.loads((Path(d) / "g3_escalation.json").read_text())
            self.assertEqual(rep["stage"], "escalation")
            self.assertIn("g3", rep)
            self.assertEqual(rep["coverage"]["grids"]["esc_pilot_pi5"]["jobs"], 60)
            self.assertTrue((Path(d) / "g3_escalation.md").read_text().startswith("# G3 after escalation"))
            self.assertFalse((Path(d) / "g3.json").exists())


# --------------------------------------------------------------------------- A5 (in-between track)

MID = tuple("esc2_" + n[len("esc_"):] for n in ESC + ESC_REPLAY)


def _esc2_gen():
    import importlib.util
    spec = importlib.util.spec_from_file_location("esc2_grids", LM / "tools" / "esc2_grids.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _a7_grid_names() -> set:
    """Stems of the frozen grids whose hash rows stand in PREREG.md section 10 under ``### A7`` (up to the next ``### ``
    heading or the end of the file), plus any still in an amendment draft ``configs/PREREG-A*-draft.md``."""
    import re
    row = re.compile(r"^\| `configs/prereg/(esc2_[^`]+)\.yaml` \| `[0-9a-f]{12}` \|", re.M)
    text = (FROZEN.parent / "PREREG.md").read_text(encoding="utf-8")
    m = re.search(r"^### A7\b.*?(?=^### |\Z)", text, re.M | re.S)
    out = set(row.findall(m.group(0))) if m else set()
    for draft in sorted(FROZEN.parent.glob("PREREG-A*-draft.md")):
        out |= set(row.findall(draft.read_text(encoding="utf-8")))
    return out


@needs("tools/esc2_grids.py")
class TestEsc2Grids(unittest.TestCase):
    """A5: each esc2_ grid is its frozen esc_ grid with only the A5 header, the name and the speed changed."""

    @classmethod
    def setUpClass(cls):
        from latmpc.sweep import load_grid
        from tests.test_prereg_configs import hash_table
        cls.gen = _esc2_gen()
        cls.table = hash_table()
        cls.grids = {n: load_grid(FROZEN / f"{n}.yaml") for n in MID}

    def test_generator_regenerates_the_frozen_files(self):
        from latmpc.analysis.sealed_any import A6_GRID_JOBS      # A6's A5-track laptop grids: test_sealed_any.py
        # A7's grids (the replan-period cliff and its robustness runs R1-R10) are frozen by their own hash rows in
        # PREREG.md section 10, "### A7" (moved from configs/PREREG-A7-draft.md on 2026-11-27), not generated from
        # the esc_ grids: the hash rows of that section (and of a draft, while one exists) name them.
        a7 = set(_a7_grid_names())
        self.assertGreaterEqual(len(a7), 16)
        self.assertEqual(sorted(p.stem for p in FROZEN.glob("esc2_*.yaml") if p.stem not in A6_GRID_JOBS and p.stem not in a7),
                         sorted(MID))
        self.assertEqual(tuple(self.gen.esc2_name(n) for n in self.gen.ESC_NAMES), MID)
        with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn):
            self.assertEqual(self.gen.main(["--check"]), 0)

    def test_only_name_and_speed_differ_from_a4(self):
        v = float(self.gen.ESC2_SPEED)
        self.assertTrue(0.0 < v < 7.0)
        for esc in self.gen.ESC_NAMES:
            a = (FROZEN / f"{esc}.yaml").read_text().split("\n")
            b = (FROZEN / f"{self.gen.esc2_name(esc)}.yaml").read_text().split("\n")
            head = [i for i, l in enumerate(b) if not l.startswith("#")][0]   # A5 header: comments, then a blank
            body = b[head + 1:]
            with self.subTest(grid=esc):
                self.assertTrue(all(l.startswith("# ") for l in b[:head]) and b[head] == "")
                self.assertEqual(len(body), len(a))
                diff = [(x, y) for x, y in zip(a, body) if x != y]
                self.assertEqual(len(diff), 2, diff)
                self.assertEqual(diff[0], (f"name: {esc}", f"name: {self.gen.esc2_name(esc)}"))
                self.assertEqual(diff[1][1], diff[1][0].replace("speed: 7.0,", f"speed: {v:.1f},"))
                ga, gb = yaml.safe_load("\n".join(a)), yaml.safe_load("\n".join(body))
                ref = gb["set"].pop("reference")
                self.assertEqual(ref, dict(ga["set"].pop("reference"), speed=v))
                gb["name"] = ga["name"]
                self.assertEqual(gb, ga)

    def test_listed_in_prereg_and_prereg_py(self):
        from latmpc.analysis import prereg as P
        from latmpc.config import config_hash
        self.assertEqual(P.ESC2_GRIDS, {self.table[f"{n}.yaml"][0]: n for n in MID})
        self.assertEqual(P.ESC2_GRID_JOBS, {"esc2_" + n[len("esc_"):]: j for n, j in P.ESC_GRID_JOBS.items()})
        self.assertFalse(set(P.ESC2_GRIDS) & (set(P.GRIDS) | set(P.ESC_GRIDS)))
        for n, g in self.grids.items():
            ch, sha, nj = self.table[f"{n}.yaml"]
            p = FROZEN / f"{n}.yaml"
            with self.subTest(grid=n):
                self.assertEqual(config_hash(yaml.safe_load(p.read_text())), ch)
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), sha)
                self.assertEqual(len(g.jobs), nj)
                self.assertEqual(nj, P.ESC2_GRID_JOBS[n])

    def test_no_key_shared_with_a4_or_v1(self):
        from latmpc.sweep import load_grid
        old = set()
        for p in list(v1_grid_files()) + [FROZEN / f"{n}.yaml" for n in ESC + ESC_REPLAY]:
            old |= {j.key for j in load_grid(p).jobs}
        for n, g in self.grids.items():
            with self.subTest(grid=n):
                self.assertFalse({j.key for j in g.jobs} & old)

    def test_thrust_bounds_hold_on_the_in_between_track(self):
        """A4's ramp-rule plants (nominal x lem0-lem9, Table I draws 0-19 x lem0-lem4) stay inside [a_min, a_max]
        for a_ref and a_cmd at A5's speed (at 7 m/s: nominal lem9, draws 0, 3, 11, 13, 18 leave them)."""
        from latmpc.plan.tune import draw_plant
        from latmpc.sim import load_nominal
        from latmpc.sim.refgen import lemniscate_reference
        nom, v = load_nominal(), float(self.gen.ESC2_SPEED)
        plants = [(nom, range(10))] + [(draw_plant(d, nom), range(5)) for d in range(20)]
        for p, seeds in plants:
            for s in seeds:
                r = lemniscate_reference(s, 1301, params=p, dt=0.01, speed=v)
                for w in ("a_ref", "a_cmd"):
                    a = getattr(r, w)
                    self.assertFalse(((a.min(1) < p.a_min) | (a.max(1) > p.a_max)).any(), (w, s))

    def test_sweep_copies_are_byte_identical(self):
        for n in ("esc2_pilot_orin_gpu", "esc2_pilot_orin_cpu", "esc2_pilot_l3_orin_gpu", "esc2_pilot_pi5"):
            with self.subTest(grid=n):
                self.assertEqual((LM / "configs" / "sweep" / f"{n}.yaml").read_bytes(), (FROZEN / f"{n}.yaml").read_bytes())


class TestPreregEsc2(unittest.TestCase):
    @staticmethod
    def _to_esc2(rows):
        from latmpc.analysis import prereg as P
        v1 = {n: h for h, n in P.GRIDS.items()}
        mid = {n: h for h, n in P.ESC2_GRIDS.items()}
        out = []
        for r in rows:
            r = dict(r)
            g = P.grid_of(r)
            r["notes"] = r["notes"].replace(f"sweep_grid={v1[g]}", f"sweep_grid={mid['esc2_' + g]}")
            r["run_id"] = r["run_id"] + "-esc2"
            out.append(r)
        return out

    def test_stage_maps_and_never_mixes(self):
        from latmpc.analysis import prereg as P
        from tests.test_prereg_scoring import l1_rows
        self.assertEqual(P.stage_grids(P.ESC2, P.L1_GRIDS), tuple("esc2_" + g[4:] for g in P.ESC_L1_GRIDS))
        self.assertEqual(P.stage_grids(P.ESC2, P.L3_GRIDS), tuple("esc2_" + g[4:] for g in P.ESC_L3_GRIDS))
        self.assertEqual(P.ESC2_REPLAY_GRIDS, tuple("esc2_" + g[4:] for g in P.ESC_REPLAY_GRIDS))
        v1 = l1_rows()
        mid = self._to_esc2(v1)
        esc = TestPreregEscalation._to_esc(v1)
        for stage in ("pilot", "sweep", P.ESCALATION):
            self.assertEqual(len(P.confirmatory(mid, P.stage_grids(stage, P.L1_GRIDS))[0]), 0, stage)
        self.assertEqual(len(P.confirmatory(v1 + esc, P.stage_grids(P.ESC2, P.L1_GRIDS))[0]), 0)
        self.assertEqual(len(P.confirmatory(mid, P.stage_grids(P.ESC2, P.L1_GRIDS))[0]), len(v1))

    def test_same_rules_as_a4(self):
        from latmpc.analysis import prereg as P
        from tests.test_prereg_scoring import l1_rows, l3_rows, l4_rows
        for name, fn, rows in (("L1", P.score_l1, l1_rows()), ("L3", P.score_l3, l3_rows()),
                               ("L4", P.score_l4, l4_rows())):
            kw = {"n_boot": 200} if name != "L4" else {}
            a = fn(TestPreregEscalation._to_esc(rows), P.ESCALATION, **kw)
            b = fn(self._to_esc2(rows), P.ESC2, **kw)
            with self.subTest(bet=name):
                strip = lambda d: json.dumps(d, sort_keys=True, default=str).replace("-esc2", "")
                self.assertEqual(strip(a), strip(b))

    def test_g3_rule_and_l2_units(self):
        from latmpc.analysis import prereg as P
        g = P.g3_outcome({b: {"verdict": P.KILL} for b in ("L1", "L2", "L3")},
                         {"grids": {k: {"rows": 0, "jobs": 5} for k in P.ESC2_G3_INPUTS}}, stage=P.ESC2)
        self.assertEqual(g["rule_outcome"], P.ESC2_NO_BET)
        self.assertEqual(len(g["short_grids"]), len(P.ESC2_G3_INPUTS))
        g = P.g3_outcome({"L2": {"verdict": P.OFF}}, stage=P.ESC2)
        self.assertEqual(g["rule_outcome"], "go wide (L-15)")
        self.assertTrue(P.score_l2([], P.ESC2)["verdict"].startswith("not run"))
        # A5: L2's units are those with A4 traces; A4's own unit set is unchanged
        self.assertEqual(set(P.ESC2_L2_UNITS), {"orin-nano", "cloud-x86", "pi5"})
        self.assertIn("orin-nano-cpu", P.ESC_L2_UNITS)

    def test_cli_esc2(self):
        from latmpc.analysis import prereg as P
        from latmpc.manifest import COLUMNS
        from tests.test_prereg_scoring import l1_rows
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "manifest.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                w.writeheader()
                w.writerows(self._to_esc2(l1_rows()) + TestPreregEscalation._to_esc(l1_rows()))
            with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn):
                self.assertEqual(P.main(["--manifest", str(man), "--esc2", "--out", d, "--n-boot", "100",
                                         "--no-cost-model"]), 0)
            rep = json.loads((Path(d) / "g3_esc2.json").read_text())
            self.assertEqual(rep["stage"], "esc2")
            self.assertEqual(rep["coverage"]["grids"]["esc2_pilot_pi5"]["jobs"], 60)
            self.assertNotIn("esc_pilot_pi5", rep["coverage"]["grids"])
            self.assertTrue((Path(d) / "g3_esc2.md").read_text().startswith("# G3 on the in-between track"))
            self.assertFalse((Path(d) / "g3_escalation.json").exists())


if __name__ == "__main__":
    unittest.main()
