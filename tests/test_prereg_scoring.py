"""L-26: PREREG v1 scoring (latmpc.analysis.prereg) on synthetic confirmatory rows with planted answers."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc.analysis import envelope as env
from latmpc.analysis import prereg as P
from latmpc.manifest import COLUMNS

HASH = {name: h for h, name in P.GRIDS.items()}
BETA = (-1.0, -0.20, 0.50, 0.80)          # intercept, log B, log Lambda, m (planted envelope)
UNITS = ("orin-nano", "orin-nano-cpu", "pi5", "cloud-x86")
REFS = ("gp0", "gp1")
SEEDS = (0, 1, 2)


def row(run_id, *, grid, device, model="jepa_p2", policy=P.FIXED, clock="LIVE", S=256, B=None, lam=0.5,
        m=0.0, y=0.5, ref="gp0", seed=0, crashed=0, mode="MAXN_SUPER-jc", extra="", dirty="false"):
    r = {k: "" for k in COLUMNS}
    notes = f"config=base_episode.yaml; prereg=v1; sweep_key=k{run_id}; sweep_grid={HASH[grid]}; crashed={crashed}"
    if extra:
        notes += "; " + extra
    r.update(run_id=run_id, kind="episode", dirty=dirty, seed=str(seed), device=device, device_mode=mode,
             model=model, policy=policy, clock=clock, contention="", ref_id=ref, S=repr(float(S)), U="10.0",
             B=repr(float(B if B is not None else S * 10)), **{"lambda": repr(float(lam))},
             miss_rate=repr(float(m)), rmse_pos=repr(float(y)), notes=notes)
    return r


def envelope_y(B, lam, m, offset=0.0):
    return math.exp(BETA[0] + BETA[1] * math.log(B) + BETA[2] * math.log(max(lam, 0.01)) + BETA[3] * m + offset)


def l1_rows(offsets=None, noise=0.05, seed=0, difficulty=0.12):
    """Pilot L1 rows on four units: paired (ref, seed) difficulty shared across units, planted envelope.

    Difficulty much larger than the noise makes the frozen §6 rule fail even a planted envelope on the most
    extrapolated unit: the OLS fit ignores the pairing, so coefficient error is not in sigma_pair."""
    rng = np.random.default_rng(seed)
    off = offsets or {}
    diff = {(ref, s): rng.normal(0, difficulty) for ref in REFS for s in SEEDS}
    grid = {"orin-nano": "pilot_orin_gpu", "orin-nano-cpu": "pilot_orin_cpu", "pi5": "pilot_pi5",
            "cloud-x86": "pilot_cloud_live"}
    lam_of = {"orin-nano": 0.7, "orin-nano-cpu": 3.0, "pi5": 1.8, "cloud-x86": 1.2}
    out = []
    for u in UNITS:
        for S in (64, 128, 256, 512):
            for ref in REFS:
                for s in SEEDS:
                    lam = lam_of[u] * (S / 256) ** 0.8 * math.exp(rng.normal(0, 0.05))
                    m = min(1.0, max(0.0, 0.3 * math.log(lam) + 0.2 + rng.normal(0, 0.05)))
                    y = envelope_y(S * 10, lam, m, off.get(u, 0.0) + diff[(ref, s)] + rng.normal(0, noise))
                    out.append(row(f"{u}-S{S}-{ref}-{s}", grid=grid[u], device=u, S=S, lam=lam, m=m,
                                   y=min(y, 4.9), ref=ref, seed=s))
    return out


class TestFrozenTable(unittest.TestCase):
    def test_grids_match_prereg_table(self):
        from latmpc.analysis.sealed_any import A6_GRID_JOBS
        from tests.test_prereg_configs import hash_table
        table = {Path(n).stem: (ch, n_jobs) for n, (ch, _, n_jobs) in hash_table().items()
                 if not n.startswith(("esc_", "esc2_"))   # A4, A5: tests/test_escalation.py (P.ESC_GRIDS, P.ESC2_GRIDS)
                 and Path(n).stem not in A6_GRID_JOBS}   # A6: tests/test_sealed_any.py against its A6_GRIDS
        self.assertEqual({n: ch for n, (ch, _) in table.items() if n != "base_episode"},
                         {n: h for h, n in P.GRIDS.items()})
        self.assertEqual({n: j for n, (_, j) in table.items() if n != "base_episode"}, P.GRID_JOBS)


class TestRows(unittest.TestCase):
    def test_notes_and_confirmatory(self):
        a = row("a", grid="pilot_orin_gpu", device="orin-nano")
        b = row("b", grid="pilot_orin_gpu", device="orin-nano", dirty="true")
        c = dict(a, run_id="c", notes=a["notes"].replace("prereg=v1", "prereg=v0"))
        d = row("d", grid="sweep_orin_gpu", device="orin-nano")
        e = dict(a, run_id="e", kind="timing")
        self.assertEqual(P.notes_of(a)["sweep_grid"], HASH["pilot_orin_gpu"])
        keep, excl = P.confirmatory([a, b, c, d, e], P.stage_grids("pilot", P.L1_GRIDS))
        self.assertEqual([r["run_id"] for r in keep], ["a"])
        self.assertEqual(excl, [{"run_id": "b", "reason": "dirty=true"}])
        keep, _ = P.confirmatory([a, b, c, d, e], P.stage_grids("sweep", P.L1_GRIDS))
        self.assertEqual([r["run_id"] for r in keep], ["a", "d"])

    def test_a2_categories_and_sensitivity(self):
        g = "pilot_l3_orin_gpu"
        i = row("i", grid=g, device="orin-nano", model="nominal", crashed=1,
                extra="t_fail_s=1.0; planner_nonfinite_tick=150")          # crash at 1.0 s < 1.5 s
        ii = row("ii", grid=g, device="orin-nano", model="nominal", crashed=1,
                 extra="t_fail_s=2.0; planner_nonfinite_tick=150")        # blow-up first
        iii = row("iii", grid=g, device="orin-nano", model="exact", crashed=0, extra="planner_nonfinite_tick=400")
        plain = row("p", grid=g, device="orin-nano")
        chk = P.a2_check([i, ii, iii, plain])
        self.assertEqual(chk["counts"], {"orin-nano/nominal": {"i": 1, "ii": 1, "iii": 0},
                                         "orin-nano/exact": {"i": 0, "ii": 0, "iii": 1}})
        self.assertTrue(chk["sensitivity_needed"])
        mod = {r["run_id"]: P.notes_of(r) for r in P.a2_counted_crashed([i, ii, iii, plain])}
        self.assertEqual(mod["iii"]["crashed"], "1")
        self.assertEqual(mod["i"].get("a2_counted_crashed"), None)
        self.assertEqual(mod["p"]["crashed"], "0")


class TestPairedLodo(unittest.TestCase):
    def _fa(self, rows):
        ers, _, by_id = P._fa(rows)
        return ers, {k: v["ref_id"] for k, v in by_id.items()}

    def test_planted_envelope_passes(self):
        """A true envelope passes the frozen rule in most held-out groups (not all: the OLS fit ignores the
        pairing, so its coefficient error is not in sigma_pair; see l1_rows)."""
        passed = total = 0
        for s in range(8):
            ers, ref_of = self._fa(l1_rows(seed=s))
            for group in ("unit", "board"):
                for v in P.lodo_paired(ers, group, ref_of=ref_of, n_boot=200)["results"].values():
                    total += 1
                    passed += v["passes"] is True
                    self.assertEqual(v["n_left_out"], 0)
                    self.assertEqual(v["n_pairs"], len(REFS) * len(SEEDS))
        self.assertGreaterEqual(passed / total, 0.85, f"{passed}/{total}")

    def test_device_offset_fails_bias(self):
        ers, ref_of = self._fa(l1_rows(offsets={"pi5": 0.6}))
        res = P.lodo_paired(ers, "unit", ref_of=ref_of, n_boot=400)["results"]
        self.assertFalse(res["pi5"]["passes"])
        self.assertFalse(res["pi5"]["bias_ok"])
        self.assertGreater(res["pi5"]["ci"][0], P.LODO_BIAS)

    def test_pairing_removes_shared_difficulty(self):
        """Large (ref, seed) difficulty shared across units must not fail the test (§6 pairing)."""
        ers, ref_of = self._fa(l1_rows(seed=3))
        v = P.lodo_paired(ers, "unit", ref_of=ref_of, n_boot=400)["results"]["cloud-x86"]
        self.assertLess(v["rms"], v["unpaired_rms"])

    def test_unshared_pairs_are_left_out_and_reported(self):
        rows = l1_rows()
        rows.append(row("odd", grid="pilot_pi5", device="pi5", ref="gp9", seed=7, lam=1.0, y=0.4))
        ers, ref_of = self._fa(rows)
        v = P.lodo_paired(ers, "unit", ref_of=ref_of, n_boot=200)["results"]["pi5"]
        self.assertEqual(v["n_left_out"], 1)

    def test_train_groups(self):
        ers, ref_of = self._fa(l1_rows())
        labels = {r.run_id: ("trt-fp16" if r.device == "pi5" else "torch-fp32") for r in ers}
        lp = P.lodo_paired(ers, "precision", ref_of=ref_of, precision_of=labels, train_groups=("torch-fp32",),
                           n_boot=200)
        self.assertEqual(list(lp["results"]), ["trt-fp16"])
        self.assertEqual(lp["results"]["trt-fp16"]["n_test"], 24)


class TestHandComputedSection6(unittest.TestCase):
    """A balanced design where OLS recovers the planted coefficients exactly, so every §6 number is known:
    training residual = key offset +- a, so delta(key) = offset and sigma_pair = a; held-out rows carry
    offset + c, so e~ = c exactly: bias = c, CI = [c, c], RMS = |c|."""

    POINTS = ((640, 0.5, 0.0), (1280, 1.0, 0.2), (2560, 2.0, 0.1), (5120, 0.7, 0.5), (640, 3.0, 0.9))
    OFFSET = {("gp0", "0"): 0.2, ("gp1", "0"): -0.2}

    def rows(self, a, c):
        train, test = [], []
        for i, (B, lam, m) in enumerate(self.POINTS):
            for (ref, sd), off in self.OFFSET.items():
                for sign in (1, -1):
                    y = envelope_y(B, lam, m, off + sign * a)
                    train.append(env.EpisodeRow(run_id=f"t{i}{ref}{sign}", device="u0", seed=sd, cell=(i,),
                                                B=B, lam=lam, m=m, y=y))
                test.append(env.EpisodeRow(run_id=f"h{i}{ref}", device="u1", seed=sd, cell=(i,), B=B, lam=lam,
                                           m=m, y=envelope_y(B, lam, m, off + c)))
        ref_of = {r.run_id: r.run_id[2:5] for r in train + test}
        return train, test, (lambda r: (ref_of[r.run_id], str(r.seed)))

    def test_numbers(self):
        train, test, key = self.rows(a=0.1, c=0.1)
        v = P.heldout_paired(train, test, key, n_boot=200)
        self.assertAlmostEqual(v["sigma_pair"], 0.1, places=9)
        self.assertAlmostEqual(v["bias"], 0.1, places=9)
        self.assertAlmostEqual(v["rms"], 0.1, places=9)
        self.assertAlmostEqual(v["ci"][0], 0.1, places=9)
        self.assertAlmostEqual(v["ci"][1], 0.1, places=9)
        self.assertTrue(v["passes"])          # 0.1 <= log 1.25 and 0.1 <= 1.5 * 0.1

    def test_bias_bound_and_spread_bound(self):
        train, test, key = self.rows(a=0.2, c=0.25)       # 0.25 > log 1.25 = 0.223; spread fine (0.25 <= 0.3)
        v = P.heldout_paired(train, test, key, n_boot=200)
        self.assertFalse(v["bias_ok"])
        self.assertTrue(v["spread_ok"])
        train, test, key = self.rows(a=0.1, c=-0.2)       # bias inside, RMS 0.2 > 1.5 * 0.1
        v = P.heldout_paired(train, test, key, n_boot=200)
        self.assertTrue(v["bias_ok"])
        self.assertFalse(v["spread_ok"])
        self.assertFalse(v["passes"])


class TestL1(unittest.TestCase):
    def test_off_m0_on_planted_envelope(self):
        # End-to-end smoke on one seed (the verdict logic itself is test_verdict_precedence). Partial R^2 is
        # relative to the residual variance, so with near-zero noise chance offsets can reach 0.10; seed 2
        # does not, and every held-out group passes.
        rep = P.score_l1(l1_rows(seed=2, difficulty=0.0), stage="pilot", n_boot=300)
        self.assertEqual(rep["verdict"], P.OFF, rep.get("why"))
        self.assertEqual(rep["missing_units"], [])
        self.assertNotIn("partial", rep)

    def test_kill_on_device_effect(self):
        rep = P.score_l1(l1_rows(offsets={"cloud-x86": 0.8, "pi5": -0.8}), stage="pilot", n_boot=300)
        self.assertEqual(rep["verdict"], P.KILL)

    def test_partial_when_a_unit_is_missing(self):
        rows = [r for r in l1_rows() if r["device"] != "pi5"]
        rep = P.score_l1(rows, stage="pilot", n_boot=300)
        self.assertEqual(rep["missing_units"], ["pi5"])
        self.assertIn("pi5", rep["partial"])

    def test_not_run_with_one_board(self):
        rows = [r for r in l1_rows() if r["device"].startswith("orin")]
        self.assertTrue(P.score_l1(rows, stage="pilot")["verdict"].startswith("not run"))

    def test_verdict_precedence(self):
        ok = {"passes": True}
        lb = {"results": {"orin": ok, "pi5": ok, "cloud": ok}}
        lu = {"results": {u: ok for u in UNITS}}
        units = list(UNITS)
        self.assertEqual(P._l1_verdict(lb, lu, {"partial_r2_device": 0.10}, units)[0], P.KILL)  # kill first
        self.assertEqual(P._l1_verdict(lb, lu, {"partial_r2_device": 0.05}, units)[0], P.OFF)
        lu2 = {"results": {"orin-nano": ok, "orin-nano-cpu": ok, "pi5": {"passes": False},
                           "cloud-x86": {"passes": False}}}
        self.assertEqual(P._l1_verdict(lb, lu2, {"partial_r2_device": 0.05}, units)[0], P.INCONC)
        lu3 = dict(lu2, results=dict(lu2["results"], pi5=ok))
        self.assertEqual(P._l1_verdict(lb, lu3, {"partial_r2_device": 0.05}, units)[0], P.OFF)  # n - 1 pass
        self.assertEqual(P._l1_verdict(lb, lu, {"partial_r2_device": float("nan")}, units)[0], P.INCONC)
        self.assertEqual(P._l1_verdict(lb, lu, {"note": "not identifiable"}, units)[0], P.INCONC)
        lb2 = {"results": {"orin": ok, "pi5": {"passes": False}, "cloud": ok}}
        self.assertEqual(P._l1_verdict(lb2, lu, {"partial_r2_device": 0.05}, units)[0], P.KILL)

    def test_a1_and_other_models_excluded_from_primary(self):
        rows = l1_rows()
        rows.append(row("a1", grid="pilot_orin_gpu", device="orin-nano", extra="plant=table1"))
        rows.append(row("ex", grid="pilot_orin_gpu", device="orin-nano", model="exact"))
        rep = P.score_l1(rows, stage="pilot", n_boot=200)
        self.assertNotIn("a1", rep["run_ids"])
        self.assertNotIn("ex", rep["run_ids"])
        self.assertIn("exact", rep["other_models"])

    def test_share_at_cap_flags_failure_dominated(self):
        rows = l1_rows()
        rows += [row(f"c{i}", grid="pilot_pi5", device="pi5", y=7.0, crashed=1, ref="gp0", seed=0)
                 for i in range(40)]
        ers, _, _ = P._fa(rows)
        sc = P.share_at_cap(ers)
        self.assertEqual(sc["failure_dominated"], ["pi5"])
        self.assertAlmostEqual(sc["by_unit"]["pi5"]["share"], 40 / 64)


def l2_rows(constant_flips=False):
    """LIVE and proxy rows on the three L2 units; the proxy's config means are planted."""
    out = []
    grids = {"orin-nano": ("pilot_orin_gpu", "replay_orin_nano"),
             "orin-nano-cpu": ("pilot_orin_cpu", "replay_orin_nano_cpu"),
             "cloud-x86": ("pilot_cloud_live", "replay_cloud_x86")}
    for u, (lg, rg) in grids.items():
        mode = "ctrl1" if u == "cloud-x86" else "MAXN_SUPER-jc"
        rmode = "omp1" if u == "cloud-x86" else "MAXN_SUPER-jc"
        for model in ("jepa_p2", "exact"):
            for i, S in enumerate((64, 128, 256, 512)):
                truth = 0.3 + 0.1 * i + (0.5 if model == "exact" else 0.0)
                for ref in REFS:
                    for s in SEEDS:
                        k = f"{u}-{model}-{S}-{ref}-{s}"
                        out.append(row("L" + k, grid=lg, device=u, model=model, S=S, ref=ref, seed=s, y=truth,
                                       mode=mode))
                        out.append(row("R" + k, grid=rg, device=f"replay-of-{u}", model=model, S=S, ref=ref,
                                       seed=s, y=truth * 1.1, clock="REPLAY", mode=rmode))
                        c = (1.5 - truth) if constant_flips else truth * 0.9
                        out.append(row("C" + k, grid=rg, device=f"replay-of-{u}", model=model, S=S, ref=ref,
                                       seed=s, y=c, clock="CONSTANT", mode=rmode))
    # a 15W-jc LIVE row with no trace must not be matched (L2_LIVE_MODE)
    out.append(row("L15w", grid="sweep_orin_gpu_15w", device="orin-nano", S=64, y=9.0, mode="15W-jc"))
    return out


class TestL2(unittest.TestCase):
    def test_not_run_without_proxy_rows(self):
        rows = [r for r in l2_rows() if r["clock"] == "LIVE"]
        self.assertTrue(P.score_l2(rows, "sweep")["verdict"].startswith("not run"))

    def test_kill_when_constant_ranks_correctly(self):
        rep = P.score_l2(l2_rows(), "sweep")
        self.assertEqual(rep["verdict"], P.KILL)
        self.assertAlmostEqual(rep["rho_bar"]["CONSTANT"]["mean"], 1.0)
        self.assertNotIn("L15w", rep["run_ids"])

    def test_pilot_stage_matches_replay_rows_to_pilot_keys(self):
        rep = P.score_l2(l2_rows(), "pilot")
        self.assertEqual(rep["verdict"], P.KILL)
        self.assertEqual(rep["per_unit"]["cloud-x86"]["REPLAY"]["n_keys"], 2 * 4 * len(REFS) * len(SEEDS))

    def test_off_when_constant_misranks(self):
        rep = P.score_l2(l2_rows(constant_flips=True), "sweep")
        self.assertEqual(rep["verdict"], P.OFF, rep.get("why"))
        self.assertEqual(rep["rho_bar"]["REPLAY"]["n_units"], 3)


def l3_rows(jepa_better_everywhere=True, unit="cloud-x86"):
    grid = "pilot_l3_cloud_live" if unit == "cloud-x86" else "pilot_l3_orin_gpu"
    out = []
    for model in ("jepa_p2", "nominal", "exact"):
        for S in (64, 128, 256, 512):
            for ref in REFS:
                for s in SEEDS:
                    if model == "jepa_p2":
                        y = 0.5 if jepa_better_everywhere else (2.0 if S <= 128 else 0.5)
                    elif model == "nominal":
                        y = 1.0
                    else:
                        y = 0.3
                    y *= 1 + 0.02 * s
                    out.append(row(f"{unit}-{model}-{S}-{ref}-{s}", grid=grid, device=unit, model=model, S=S,
                                   ref=ref, seed=s, y=y, extra="plant=table1"))
            for ref in REFS:
                for s in SEEDS:
                    out.append(row(f"{unit}-{model}-any-{ref}-{s}", grid=grid, device=unit, model=model,
                                   policy=P.ANYTIME, S=200, ref=ref, seed=s, y=0.6 if model == "jepa_p2" else 1.2,
                                   extra="plant=table1"))
    return out


class TestL3(unittest.TestCase):
    def test_kill_when_jepa_wins_at_every_B(self):
        rep = P.score_l3(l3_rows(), "pilot", n_boot=300)
        self.assertEqual(rep["units"]["cloud-x86"]["status"], "no_crossover")
        self.assertEqual(rep["units"]["cloud-x86"]["verdict"], P.KILL)
        self.assertTrue(rep["units"]["orin-nano"]["verdict"].startswith("not run"))
        self.assertEqual(rep["verdict"], P.KILL)
        self.assertIn("orin-nano", rep["partial"])
        sec = rep["units"]["cloud-x86"]["anytime_secondary"]
        self.assertAlmostEqual(sec["mean_diff_m"], -0.6)
        self.assertIn("oracle_curve", rep["units"]["cloud-x86"])

    def test_off_on_a_crossover_inside_the_shared_range(self):
        rep = P.score_l3(l3_rows(jepa_better_everywhere=False), "pilot", n_boot=300)
        u = rep["units"]["cloud-x86"]
        self.assertEqual(u["status"], "crossover", u)
        self.assertEqual(u["verdict"], P.OFF, u)
        self.assertEqual(rep["verdict"], P.OFF)

    def test_off_and_kill_together_is_inconclusive(self):
        rows = l3_rows(jepa_better_everywhere=False) + l3_rows(unit="orin-nano")
        self.assertEqual(P.score_l3(rows, "pilot", n_boot=200)["verdict"], P.INCONC)

    def test_jepa_never_wins_is_inconclusive(self):
        rows = l3_rows()
        for r in rows:                         # make nominal better than jepa_p2 at every B
            if r["model"] == "nominal" and r["policy"] == P.FIXED:
                r["rmse_pos"] = "0.2"
        rep = P.score_l3(rows, "pilot", n_boot=200)
        self.assertEqual(rep["units"]["cloud-x86"]["status"], "jepa_never_wins")
        self.assertEqual(rep["verdict"], P.INCONC)

    def test_open_ci_is_reported(self):
        rep = P.score_l3(l3_rows(), "pilot", n_boot=200)
        cd = rep["units"]["cloud-x86"]["ci_detail"]
        self.assertTrue(cd["lo_open"])
        self.assertEqual(cd["frac_no_crossover"], 1.0)
        md = P.to_markdown(P.score_all(l3_rows(), "pilot", n_boot=100), "t")
        self.assertIn("[-inf, -inf]; no crossover in 1.000 of resamples", md)

    def test_failure_dominated_per_model(self):
        rows = l3_rows()
        for r in rows:
            if r["model"] == "nominal":
                r["rmse_pos"] = "9.0"
        self.assertIn("cloud-x86/nominal", P.score_l3(rows, "pilot", n_boot=100)["failure_dominated"])

    def test_asserts_plant_on_every_row(self):
        rows = l3_rows()
        rows[0]["notes"] = rows[0]["notes"].replace("plant=table1", "plant=nominal")
        with self.assertRaises(AssertionError):
            P.score_l3(rows, "pilot", n_boot=50)


def l4_rows(anytime_offset=None):
    """Fixed S in {64..512} and anytime per unit; best Fixed S is 512 (0.4), fixed256 = 0.6."""
    grid = {"orin-nano": "pilot_orin_gpu", "orin-nano-cpu": "pilot_orin_cpu", "pi5": "pilot_pi5",
            "cloud-x86": "pilot_cloud_live"}
    fixed = {64: 1.0, 128: 0.8, 256: 0.6, 512: 0.4}
    off = anytime_offset or {}
    out = []
    for u in UNITS:
        for ref in REFS:
            for s in SEEDS:
                for S, y in fixed.items():
                    out.append(row(f"{u}-{S}-{ref}-{s}", grid=grid[u], device=u, S=S, ref=ref, seed=s, y=y))
                out.append(row(f"{u}-any-{ref}-{s}", grid=grid[u], device=u, policy=P.ANYTIME, S=400, ref=ref,
                               seed=s, y=0.45 + off.get(u, 0.0)))
    return out


class TestL4(unittest.TestCase):
    def test_off_when_anytime_closes_the_gap(self):
        rep = P.score_l4(l4_rows(), "pilot")
        c = rep["cells"]["pi5/jepa_p2"]
        self.assertEqual(c["oracle_S_chosen"], [512, 512])
        self.assertAlmostEqual(c["gap_share"], 0.15 / 0.2)
        self.assertEqual(rep["verdict"], P.OFF)

    def test_kill_when_anytime_loses_on_two_units(self):
        rep = P.score_l4(l4_rows({"pi5": 0.3, "cloud-x86": 0.3}), "pilot")
        self.assertEqual(rep["verdict"], P.KILL)

    def test_two_power_modes_do_not_overwrite(self):
        """Both Orin modes share (ref, seed): each must keep its own rows (critic finding 1)."""
        rows = [r for r in l4_rows() if r["device"] == "orin-nano"]
        other = []
        for r in rows:
            r2 = dict(r, run_id=r["run_id"] + "-15w", device_mode="15W-jc",
                      notes=r["notes"].replace(HASH["pilot_orin_gpu"], HASH["sweep_orin_gpu_15w"]))
            if r["policy"] == P.ANYTIME:
                r2["rmse_pos"] = "2.0"        # anytime much worse at 15 W
            other.append(r2)
        a = P.score_l4(rows + other, "sweep")["cells"]["orin-nano/jepa_p2"]
        b = P.score_l4(other + rows, "sweep")["cells"]["orin-nano/jepa_p2"]
        self.assertEqual(a["n_pairs"], 12)
        self.assertEqual(a["mean_diff"], b["mean_diff"])
        self.assertAlmostEqual(a["mean_diff"], ((0.6 - 0.45) + (0.6 - 2.0)) / 2)

    def test_ties_are_reported(self):
        rows = l4_rows({u: 0.15 for u in UNITS})       # anytime = fixed256 = 0.6 everywhere
        rep = P.score_l4(rows, "pilot")
        self.assertEqual(rep["verdict"], P.KILL)
        self.assertTrue(rep["cells"]["pi5/jepa_p2"]["tie"])
        self.assertIn("by a tie only", rep["why"])

    def test_inconclusive_when_one_unit_loses(self):
        rep = P.score_l4(l4_rows({"pi5": 0.3}), "pilot")
        self.assertEqual(rep["verdict"], P.INCONC)


class TestCostModelAndCard(unittest.TestCase):
    def test_cost_model_check_recovers_a_linear_card(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "mode0_jc" / "jepa_p2"
            root.mkdir(parents=True)
            for S in (64, 256, 1024):
                for U in (10, 20):
                    with open(root / f"timing_plan_torch-cuda_fp32_S{S}_U{U}_x.csv", "w", newline="") as fh:
                        w = csv.writer(fh)
                        w.writerow(["latency_s", "S", "U", "backend", "precision", "what"])
                        for _ in range(5):
                            w.writerow([0.004 + 1e-6 * S * U, S, U, "torch-cuda", "fp32", "plan"])
            cm = P.cost_model_check([Path(d) / "mode0_jc"])
        g = cm["groups"]["mode0_jc/torch-cuda/fp32"]
        self.assertAlmostEqual(g["overhead_s"], 0.004, places=6)
        self.assertLess(g["median_abs_rel_err"], 1e-6)
        self.assertEqual(cm["flagged"], [])

    def test_g3_rule(self):
        self.assertTrue(P.g3_outcome({"L1": {"verdict": P.INCONC}, "L3": {"verdict": P.OFF}})["passes"])
        out = P.g3_outcome({"L1": {"verdict": P.KILL}, "L2": {"verdict": "not run (x)"}, "L4": {"verdict": P.OFF}})
        self.assertFalse(out["passes"])
        self.assertIn("L-27", out["recommendation"])

    def test_g3_incomplete_until_every_input_is_in(self):
        res = {"L1": {"verdict": P.KILL}, "L2": {"verdict": "not run (x)"}, "L3": {"verdict": P.KILL}}
        cov = {"grids": {"pilot_pi5": {"rows": 0, "jobs": 60}, "pilot_orin_gpu": {"rows": 60, "jobs": 60}}}
        g = P.g3_outcome(res, cov)
        self.assertFalse(g["complete"])
        self.assertIn("pilot_pi5 0/60", g["short_grids"])
        self.assertTrue(g["recommendation"].startswith("incomplete"))
        full = {"grids": {k: {"rows": 5, "jobs": 5} for k in P.G3_INPUTS}}
        g = P.g3_outcome({b: {"verdict": P.KILL} for b in ("L1", "L2", "L3")}, full)
        self.assertTrue(g["complete"])
        self.assertEqual(g["recommendation"], "escalate (L-27, plan §4)")

    def test_cli_writes_g3_report(self):
        rows = l1_rows() + l3_rows() + l4_rows()
        seen, uniq = set(), []
        for r in rows:          # l1_rows and l4_rows share run IDs; keep the first
            if r["run_id"] not in seen:
                seen.add(r["run_id"])
                uniq.append(r)
        with tempfile.TemporaryDirectory() as d:
            man = Path(d) / "manifest.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                w.writeheader()
                w.writerows(uniq)
            self.assertEqual(P.main(["--manifest", str(man), "--stage", "pilot", "--out", d, "--n-boot", "100",
                                     "--no-cost-model"]), 0)
            rep = json.loads((Path(d) / "g3.json").read_text())
            md = (Path(d) / "g3.md").read_text()
        self.assertIn("g3", rep)
        self.assertEqual([s["bet"] for s in rep["scorecard"]], ["L1", "L2", "L3", "L4", "L5", "L6"])
        self.assertIn("## Scorecard", md)
        self.assertIn("Readings of PREREG", md)


if __name__ == "__main__":
    unittest.main()
