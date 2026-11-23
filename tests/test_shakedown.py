"""L-44: the V2 device shakedown (latmpc.analysis.shakedown, its three paper generators) and the timing key
of review fix A (timing_card.build_table, device_point.timing_table), on a synthetic fixture.

The fixture (:func:`fixture_rows`) holds complete devpoint-v0 sessions (both models x S 64-512 x seeds 0-2,
the protocol's 24 LIVE episodes) of five labels, among them ``orin-nano`` and ``orin-nano-cpu`` (one board)
and ``lenovo-cpu`` and ``desktop-x86`` (one CPU). ``lenovo-cpu`` also has a later complete session (mode
``idle``), so its ``default`` session is superseded; ``orin-nano`` has a newer partial session (``15W``) and
``pi5`` a partial one only. Rows that must stay out: a ``run_live_check.sh`` episode and a
``run_timing_card.sh`` timing row of the Orin, a P-04 grid episode and timing row of the 5080, a LIVE row of
another protocol at an S the devpoint rows share, a REPLAY row (``replay-of-rtx5080``,
``protocol_replayed=devpoint-v0``), and an earlier run of one cell. An arm session (``rtx5080``
``default+cudagraphs``, ``arm=cudagraphs``, JEPA-P2 only, recorded last) and a timing-only mode
(``lenovo-cpu`` ``idle-omp4pin``) must leave the other sessions' status alone. Unstable cells: lenovo-cpu default exact
S = 128 (p50 18.4 / 8.2 / 18.3 ms) and S = 256 (Lambda 0.95 / 3.91 / 3.90), as recorded on 2026-11-14, and
orin-nano exact S = 512 (Lambda 2.0 / 4.5 / 4.4) in a current session; one timing cell has p95 = 5 x p50.
Nothing here reads or writes the tracked manifest.
"""

import csv
import hashlib
import math
import tempfile
import unittest
from pathlib import Path

from latmpc.analysis import device_point as dp
from latmpc.analysis import paper
from latmpc.analysis import shakedown as sd
from latmpc.analysis import timing_card as tc
from latmpc.manifest import COLUMNS

EXP = Path(__file__).resolve().parents[1]
TRACKED_MANIFEST = EXP / "manifest.csv"

# label: (mode, torch device, {S: (Lambda, m)} of jepa_p2; the exact model runs at 1.5 x Lambda)
LABELS = {"rtx5080": ("default", "cuda", {64: (0.92, 0.0), 128: (0.93, 0.0), 256: (0.96, 0.003), 512: (0.98, 0.002)}),
          "lenovo-cpu": ("default", "cpu", {64: (1.2, 0.02), 128: (0.7, 0.03), 256: (0.8, 0.004), 512: (1.7, 0.9)}),
          "desktop-x86": ("default", "cpu", {64: (1.1, 0.03), 128: (1.0, 0.02), 256: (0.9, 0.01), 512: (1.5, 0.5)}),
          "orin-nano": ("MAXN_SUPER", "cuda", {64: (2.5, 0.6), 128: (2.8, 0.7), 256: (3.5, 0.9), 512: (4.5, 1.0)}),
          "orin-nano-cpu": ("MAXN_SUPER", "cpu", {64: (3.0, 0.7), 128: (3.5, 0.8), 256: (4.5, 1.0), 512: (6.0, 1.0)})}
IDLE = {64: (1.0, 0.02), 128: (0.66, 0.03), 256: (0.79, 0.003), 512: (1.1, 0.9)}   # lenovo-cpu's re-run
SEEDS = (0, 1, 2)
SEED_F = (1.0, 1.3, 0.8)
# per-seed overrides (Lambdas, p50s) of single cells: (label, mode, model, S)
SPECIAL = {("lenovo-cpu", "default", "exact", 128): (None, (0.0184, 0.0082, 0.0183)),
           ("lenovo-cpu", "default", "exact", 256): ((0.95, 3.91, 3.90), None),
           ("orin-nano", "MAXN_SUPER", "exact", 512): ((2.0, 4.5, 4.4), None)}


class _Ids:
    def __init__(self):
        self.i = 0

    def __call__(self, day="20261114"):
        self.i += 1
        return f"{day}-1{self.i:05d}-{self.i:08x}"


def _row(**kw):
    r = {k: "" for k in COLUMNS}
    r.update({k: str(v) for k, v in kw.items()})
    return r


def live_row(rid, dev, model, S, seed, *, lam, m, p50, notes=None, clock="LIVE", trace=None, mode=None, arm=None):
    mode = mode if mode is not None else LABELS.get(dev, ("default",))[0]
    y = 0.6 * math.exp(-0.25 * math.log(S * 10 / 640) + 0.3 * math.log(lam) + 0.5 * m) * SEED_F[seed]
    stale = max(math.ceil(lam) - 1, 0) / 5
    tdev = LABELS.get(dev, ("", "cpu"))[1]
    n = notes if notes is not None else (
        f"config=live_exact.yaml; protocol=devpoint-v0; {f'arm={arm}; ' if arm else ''}model_dt_sim=0.025; "
        f"torch_device={tdev}; "
        f"ckpt={'g1long-jepa_p2-s0' if model == 'jepa_p2' else 'none'}; rmse_att in deg; run_hist={{}}; "
        f"stale_frac={stale:.3f}")
    return _row(run_id=rid, kind="episode", seed=seed, device=dev, device_mode=mode, model=model,
                policy="fixed/shift", clock=clock, ref_id="gp0", S=float(S), U=10.0, B=float(S * 10),
                **{"lambda": lam}, miss_rate=m, rmse_pos=y, rmse_att=40.0, p50=p50, p95=lam * 0.01,
                p99=lam * 0.012, wall_s=12.0,
                trace_path=trace or (f"traces/{dev}/{mode}/live/{model}/S{S}/dl10/seed{seed}/"
                                     f"devpoint_{model}_{seed}.csv"),
                notes=n)


def timing_row(rid, dev, model, what, backend, prec, S, *, p50, p95=None, threads="20", substep=None,
               trace=None, mode=None, graphs=None):
    mode = mode if mode is not None else LABELS.get(dev, ("default",))[0]
    sub = f"; exact_dt_sim={substep}" if substep else ""
    g = f"; cuda_graphs={graphs}; graphs_used={graphs}" if graphs is not None else ""
    return _row(run_id=rid, kind="timing", seed=0, device=dev, device_mode=mode, model=model,
                policy=f"fixed-{what}", S=S, U=10, p50=p50, p95=p95 if p95 is not None else p50 * 1.05,
                p99=(p95 if p95 is not None else p50 * 1.05) * 1.1, wall_s=3.0,
                trace_path=trace or f"traces/{dev}/{mode}/timing/{model}/timing_{what}_{backend}_{prec}_S{S}_U10_x.csv",
                notes=f"L-10a timing; backend={backend}; what={what}; precision={prec}; n_warmup=50; n_reps=500; "
                      f"j_per_call=; power_source=none; torch_threads={threads}{sub}{g}; providers=")


def session_rows(rid, dev, mode, cells, models=("jepa_p2", "exact"), seeds=SEEDS, arm=None) -> list[dict]:
    """LIVE episodes of one session; SPECIAL overrides a cell's per-seed Lambda or p50."""
    rows = []
    for S, (lam, m) in cells.items():
        for model, f in (("jepa_p2", 1.0), ("exact", 1.5)):
            if model not in models:
                continue
            lams, p50s = SPECIAL.get((dev, mode, model, S), (None, None))
            for s in seeds:
                ls = lams[s] if lams else lam * f
                rows.append(live_row(rid(), dev, model, S, s, lam=ls, m=min(1.0, m * f + (0.3 if f > 1 else 0)),
                                     p50=p50s[s] if p50s else 0.005 * lam * f * (1 + 0.02 * s), mode=mode,
                                     arm=arm))
    return rows


def fixture_rows() -> list[dict]:
    rid = _Ids()
    rows = []
    for dev, (mode, tdev, cells) in LABELS.items():
        rows += session_rows(rid, dev, mode, cells)
        backend = f"torch-{tdev}"
        threads = "4" if dev.startswith("orin") else "20"
        for S in (64, 256):
            for prec in ("fp32", "fp16") if tdev == "cuda" else ("fp32",):
                rows.append(timing_row(rid(), dev, "jepa_p2", "plan", backend, prec, S, p50=0.004 + 0.00001 * S,
                                       threads=threads))
            rows.append(timing_row(rid(), dev, "exact", "plan", backend, "fp32", S, p50=0.009 + 0.00002 * S,
                                   threads=threads, substep="0.025"))
            rows.append(timing_row(rid(), dev, "jepa_p2", "rollout", backend, "fp32", S, p50=0.003, threads=threads))
    # an unstable timing cell (p95 = 5 x p50) in lenovo-cpu's first session
    rows.append(timing_row(rid(), "lenovo-cpu", "jepa_p2", "plan", "torch-cpu", "fp32", 128, p50=0.0161, p95=0.0805))
    # later sessions: lenovo-cpu re-run on an idle machine (complete), orin-nano at 15 W (partial), pi5 (partial)
    rows += session_rows(rid, "lenovo-cpu", "idle", IDLE)
    for S in (64, 256):
        rows.append(timing_row(rid(), "lenovo-cpu", "jepa_p2", "plan", "torch-cpu", "fp32", S, p50=0.005, mode="idle"))
    rows += session_rows(rid, "orin-nano", "15W", {64: (3.0, 0.8)})
    rows += session_rows(rid, "pi5", "default", {64: (4.0, 1.0)}, models=("jepa_p2",))
    # an arm: rtx5080 with CUDA graphs, JEPA-P2 only, recorded after every other session; and a timing-only
    # mode of lenovo-cpu after its idle session (the LIVE-context card: timing rows, no LIVE episodes)
    rows += session_rows(rid, "rtx5080", "default+cudagraphs", {S: (0.3, 0.0) for S in (64, 128, 256, 512)},
                         models=("jepa_p2",), arm="cudagraphs")
    for S in (64, 256):
        rows.append(timing_row(rid(), "rtx5080", "jepa_p2", "plan", "torch-cuda", "fp32", S, p50=0.0017,
                               mode="default+cudagraphs", graphs="1"))
        rows.append(timing_row(rid(), "lenovo-cpu", "jepa_p2", "plan", "torch-cpu", "fp32", S, p50=0.004,
                               threads="4", mode="idle-omp4pin"))
    # cloud-x86 (Q-027) writes under results/devpoint
    rows.append(timing_row(rid(), "cloud-x86", "jepa_p2", "plan", "torch-cpu", "fp32", 64, p50=0.008, threads="1",
                           mode="omp1", trace="results/devpoint/cloud-x86/omp1/timing/jepa_p2/t_S64.csv"))
    # an earlier run of a devpoint cell (superseded by the later run of the same key)
    rows.append(live_row(rid("20261113"), "rtx5080", "jepa_p2", 64, 0, lam=5.0, m=0.9, p50=0.05))
    # rows that must stay out
    rows.append(live_row(rid(), "rtx5080", "jepa_p2", 64, 0, lam=4.0, m=0.8, p50=0.04,           # another protocol
                         notes="config=live_exact.yaml; protocol=devpoint-v1; model_dt_sim=0.025; stale_frac=0.6"))
    rows.append(live_row(rid(), "orin-nano", "exact", 256, 0, lam=6.0, m=1.0, p50=0.06,          # run_live_check.sh
                         notes="config=live_exact.yaml; stale_frac=0.4",
                         trace="traces/orin-nano/mode2/live/S256/seed0/live_exact.csv"))
    rows.append(live_row(rid(), "rtx5080", "exact", 256, 0, lam=7.0, m=1.0, p50=0.07,            # P-04 grid
                         notes="config=live_exact.yaml; stale_frac=0.3",
                         trace="results/episodes/rtx5080/exact/S256/seed0/x.csv", mode="stock-360W"))
    rows.append(live_row(rid(), "replay-of-rtx5080", "jepa_p2", 64, 0, lam=0.9, m=0.0, p50=0.009,  # REPLAY
                         clock="REPLAY", mode="default",
                         notes="config=replay_from_orin.yaml; ckpt=g1long-jepa_p2-s0; protocol_replayed=devpoint-v0",
                         trace="traces/replay-of-rtx5080/default/replay/x.csv"))
    rows.append(timing_row(rid(), "orin-nano", "jepa", "plan", "tensorrt", "fp16", 256, p50=0.002,  # Orin card
                           trace="traces/orin-nano/mode2/timing_plan_tensorrt_fp16_S256_U10_x.csv"))
    rows.append(timing_row(rid(), "rtx5080", "exact", "plan", "torch-cuda", "fp32", 256, p50=0.077,  # P-04 grid
                           threads="4", mode="stock-360W",
                           trace="results/timing/rtx5080/stock-360W/timing_plan_torch-cuda_fp32_S256_U10_x.csv"))
    return rows


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def _body(lines) -> list[str]:
    """A generated tabular's data rows (not its group, header or footer lines)."""
    return [ln for ln in lines if " & " in ln and not ln.startswith(("\\multicolumn", " &")) and "$U$ &" not in ln]


class TestShakedown(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tracked_before = _sha(TRACKED_MANIFEST)
        cls.rows = fixture_rows()
        cls.sel = sd.select(cls.rows)
        cls.cells = sd.live_cells(cls.sel["live"])
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def cell(self, dev, model, S, mode=None):
        mode = mode or LABELS[dev][0]
        return next(c for c in self.cells if (c["device"], c["mode"], c["model"], c["S"]) == (dev, mode, model, S))

    def test_live_rows_are_devpoint_v0_and_live_only(self):
        live = self.sel["live"]
        self.assertTrue(live)
        self.assertTrue(all(r["clock"] == "LIVE" and "protocol=devpoint-v0" in r["notes"] for r in live))
        devs = {r["device"] for r in live}
        self.assertNotIn("replay-of-rtx5080", devs)
        self.assertFalse(any("/mode2/" in r["trace_path"] or "results/episodes" in r["trace_path"] for r in live))
        self.assertNotIn("replay-of-rtx5080", sd.counts(r["device"] for r in live + self.sel["timing_rows"])["labels"])
        ex = {why for (_, why) in self.sel["excluded"]}
        self.assertIn("LIVE, protocol=devpoint-v1", ex)
        self.assertIn("REPLAY clock (protocol_replayed note)", ex)

    def test_sessions_and_supersession(self):
        sess = sd.sessions(self.sel["live"])
        status = {k: v["status"] for k, v in sess.items()}
        self.assertEqual(status[("lenovo-cpu", "default")], "superseded by idle")
        self.assertEqual(status[("lenovo-cpu", "idle")], "current")
        self.assertEqual(status[("orin-nano", "MAXN_SUPER")], "current")
        self.assertEqual(status[("orin-nano", "15W")], "incomplete (6/24)")      # newer, partial
        self.assertEqual(status[("pi5", "default")], "incomplete (3/24)")        # no complete session at all
        self.assertTrue(all(v["n"] == v["expected"] == (12 if v["arm"] else 24)
                            for v in sess.values() if v["status"] == "current"))
        dropped = {r["run_id"] for r in self.sel["live"]
                   if (r["device"], r["device_mode"]) in {("lenovo-cpu", "default"), ("orin-nano", "15W"),
                                                          ("pi5", "default")}}
        self.assertEqual(len(dropped), 24 + 6 + 3)
        # out of the figure, the leave-one-out check and the counts; still in the tables, marked
        _, fig_ids = sd.figure(self.cells, self.d / "s", "fig", ("pdf",))
        self.assertFalse(dropped & set(fig_ids))
        self.assertFalse(dropped & set(sd.lodo(self.cells)["run_ids"]))
        live_tex = "\n".join(sd.live_latex(self.cells)[0])
        self.assertIn("\\texttt{lenovo-cpu} (default), superseded by idle} \\\\", live_tex)
        self.assertIn("\\texttt{orin-nano} (15W), incomplete (6/24)} \\\\", live_tex)
        self.assertIn("\\texttt{lenovo-cpu} (idle)} \\\\", live_tex)
        self.assertIn("5 device labels, 4 compute units, 2 boards", live_tex)   # pi5: no complete session
        _, live_ids = sd.live_latex(self.cells)
        self.assertTrue(dropped <= set(live_ids))
        timing_tex = "\n".join(sd.timing_latex(self.sel["timing"], sess)[0])
        self.assertIn("\\texttt{lenovo-cpu} (default), superseded by idle} \\\\", timing_tex)
        self.assertIn("\\texttt{lenovo-cpu} (idle)} \\\\", timing_tex)
        # a later complete session takes over; a newer incomplete one does not
        rid = _Ids()
        later = session_rows(lambda: "20261115-" + rid()[9:], "rtx5080", "rerun", LABELS["rtx5080"][2])
        sess2 = sd.sessions(self.sel["live"] + later)
        self.assertEqual(sess2[("rtx5080", "default")]["status"], "superseded by rerun")
        self.assertEqual(sess2[("rtx5080", "rerun")]["status"], "current")
        self.assertEqual(sess2[("rtx5080", "default+cudagraphs")]["status"], "current")   # another arm

    def test_arm_sessions_and_timing_only_modes(self):
        sess = sd.sessions(self.sel["live"])
        arm = sess[("rtx5080", "default+cudagraphs")]
        self.assertEqual((arm["arm"], arm["status"], arm["n"], arm["expected"]), ("cudagraphs", "current", 12, 12))
        self.assertEqual(sess[("rtx5080", "default")]["status"], "current")       # a later arm supersedes nothing
        self.assertNotIn(("lenovo-cpu", "idle-omp4pin"), sess)                      # timing only: no LIVE session
        self.assertEqual(sess[("lenovo-cpu", "idle")]["status"], "current")
        self.assertEqual(sess[("lenovo-cpu", "default")]["status"], "superseded by idle")
        # an older arm session gives way only to a later complete one of the same arm
        rid = _Ids()
        newer = session_rows(lambda: "20261115-" + rid()[9:], "rtx5080", "graphs-rerun",
                             {S: (0.3, 0.0) for S in (64, 128, 256, 512)}, models=("jepa_p2",), arm="cudagraphs")
        sess2 = sd.sessions(self.sel["live"] + newer)
        self.assertEqual(sess2[("rtx5080", "default+cudagraphs")]["status"], "superseded by graphs-rerun")
        self.assertEqual(sess2[("rtx5080", "default")]["status"], "current")
        # in the figure under its own marker and name; in the counts and the leave-one-out check, rtx5080's unit
        arm_ids = {r["run_id"] for r in self.sel["live"] if r["device_mode"] == "default+cudagraphs"}
        _, fig_ids = sd.figure(self.cells, self.d / "arm", "fig", ("pdf",))
        self.assertTrue(arm_ids <= set(fig_ids))
        mk = sd._markers({("rtx5080", ""), ("rtx5080", "cudagraphs"), ("lenovo-cpu", "")})
        self.assertEqual(mk[("rtx5080", "")], sd.UNIT_MARKER["rtx5080"])
        self.assertNotIn(mk[("rtx5080", "cudagraphs")], sd.UNIT_MARKER.values())
        self.assertEqual(sd.shown("rtx5080", "cudagraphs"), "rtx5080 +cudagraphs")
        res = sd.lodo(self.cells)
        self.assertEqual(res["groups"], ["lenovo-cpu", "orin-nano", "orin-nano-cpu", "rtx5080"])
        self.assertEqual(res["result"]["rtx5080"]["n"], 24)                         # plain 12 + arm 12, together
        live_tex = "\n".join(sd.live_latex(self.cells)[0])
        self.assertIn("\\texttt{rtx5080} +cudagraphs (default+cudagraphs)} \\\\", live_tex)
        self.assertIn("5 device labels, 4 compute units, 2 boards", live_tex)
        timing_tex = "\n".join(sd.timing_latex(self.sel["timing"], sess)[0])
        self.assertIn("\\texttt{lenovo-cpu} (idle-omp4pin), timing only} \\\\", timing_tex)
        self.assertIn("\\texttt{rtx5080} +cudagraphs (default+cudagraphs)} \\\\", timing_tex)
        self.assertIn("torch-cuda + CUDA graphs fp32", timing_tex)

    def test_two_protocols_at_one_S_do_not_merge(self):
        c = self.cell("rtx5080", "jepa_p2", 64)       # a devpoint-v1 run of seed 0 came later: not used
        self.assertEqual(c["n"], 3)
        self.assertTrue(all(r["notes"].count("protocol=devpoint-v0") for r in c["rows"]))
        self.assertLess(c["lambda"][2], 1.0)
        # timing: the devpoint exact cell and a P-04 run of the same model, S and U (another substep, mode
        # and thread count) are two cells of the timing key, not a re-run
        both = [r for r in self.rows if r["kind"] == "timing" and r["device"] == "rtx5080" and r["model"] == "exact"
                and r["S"] == "256"]
        self.assertEqual(len(both), 2)
        t = tc.build_table(both)
        self.assertEqual(len(t), 2)
        self.assertEqual(sorted((c["substep"], c["mode"], c["threads"]) for c in t),
                         [("", "stock-360W", "4"), ("0.025", "default", "20")])
        self.assertEqual([c["mode"] for c in self.sel["timing"] if c["device"] == "rtx5080" and c["model"] == "exact"
                          and c["S"] == 256], ["default"])

    def test_timing_key_keeps_every_field_apart(self):
        base = timing_row("20261114-000001-a", "x", "jepa_p2", "plan", "torch-cuda", "fp32", 256, p50=0.004)
        variants = [base,
                    dict(base, run_id="20261114-000002-b", notes=base["notes"].replace("fp32", "fp16")),
                    dict(base, run_id="20261114-000003-c", notes=base["notes"] + "; graphs_used=1"),
                    dict(base, run_id="20261114-000004-d", notes=base["notes"] + "; exact_dt_sim=0.025"),
                    dict(base, run_id="20261114-000005-e", notes=base["notes"].replace("torch_threads=20",
                                                                                     "torch_threads=4")),
                    dict(base, run_id="20261114-000006-f", device_mode="15W"),
                    dict(base, run_id="20261114-000007-g", model="exact"),
                    dict(base, run_id="20261114-000010-j", trace_path="traces/rerun-x/x/default/timing/a/t.csv"),
                    dict(base, run_id="20261114-000008-h", device="y")]
        self.assertEqual(len(tc.build_table(variants)), len(variants))
        rerun = dict(base, run_id="20261114-000009-i", p50="0.003")
        t = tc.build_table([base, rerun])
        self.assertEqual([c["run_id"] for c in t], ["20261114-000009-i"])     # a true re-run: latest kept
        dpt, _ = dp.timing_table(variants[:-1] + [rerun], "x")               # device_point: one device
        self.assertEqual(len(dpt), len(variants) - 1)
        md = dp.summary_md("x", dpt, None, [])
        self.assertIn("| model | what | graphs | backend | precision | mode | substep s | threads | root |", md)
        self.assertIn("| 0.025 | 20 | `traces/x/default` |", md)

    def test_trace_root_keeps_sessions_and_scripts_apart(self):
        # main, 2026-11-14: rows under traces/rerun-20261114/ replaced lenovo-cpu default cells
        dev = timing_row("20261114-000001-a", "lenovo-cpu", "jepa_p2", "plan", "torch-cpu", "fp32", 64, p50=0.005)
        rerun = dict(dev, run_id="20261114-000002-b", p50="0.009",
                     trace_path="traces/rerun-20261114/lenovo-cpu/default/timing/jepa_p2/timing_plan_x.csv")
        t = tc.build_table([dev, rerun])
        self.assertEqual(sorted(c["root"] for c in t),
                         ["traces/lenovo-cpu/default", "traces/rerun-20261114/lenovo-cpu/default"])
        self.assertEqual([r["run_id"] for r in sd.select([dev, rerun])["timing_rows"]], [dev["run_id"]])
        dpt, _ = dp.timing_table([dev, rerun], "lenovo-cpu")
        self.assertEqual(len(dpt), 2)
        self.assertIn("| root |", dp.summary_md("lenovo-cpu", dpt, None, []))
        one, _ = dp.timing_table([dev], "lenovo-cpu")
        self.assertNotIn("| root |", dp.summary_md("lenovo-cpu", one, None, []))
        self.assertIn("trace root", tc.to_latex(t))                         # two roots for one device
        # the Orin: a run_timing_card.sh --model jepa_p2 card beside the devpoint-v0 cell of the same settings
        orin = timing_row("20261114-000003-c", "orin-nano", "jepa_p2", "plan", "torch-cuda", "fp32", 256,
                          p50=0.02, threads="4")
        card = dict(orin, run_id="20261114-000004-d",
                    trace_path="traces/orin-nano/mode2/jepa_p2/timing_plan_torch-cuda_fp32_S256_U10_x.csv")
        t = tc.build_table([orin, card])
        self.assertEqual(sorted(c["root"] for c in t), ["traces/orin-nano/MAXN_SUPER", "traces/orin-nano/mode2/jepa_p2"])
        self.assertNotIn("trace root", tc.to_latex(tc.build_table([dev, orin])))   # one root per device
        # the P-04 grid: the trace's directory, so a true re-run in that directory still replaces
        p04 = dict(dev, trace_path="results/timing/rtx5080/exact/plan-eager/timing_plan_x.csv")
        self.assertEqual(tc.trace_root(p04["trace_path"]), "results/timing/rtx5080/exact/plan-eager")
        again = dict(p04, run_id="20261114-000005-e", p50="0.004")
        self.assertEqual([c["run_id"] for c in tc.build_table([p04, again])], ["20261114-000005-e"])
        self.assertEqual(tc.trace_root("results/devpoint/cloud-x86/omp1/timing/exact/t.csv"),
                         "results/devpoint/cloud-x86/omp1")
        self.assertEqual(tc.trace_root(""), "")

    def test_fp16_and_fp32_do_not_merge(self):
        s = [x for x in sd.timing_series(self.sel["timing"])
             if (x["device"], x["mode"], x["model"]) == ("rtx5080", "default", "jepa_p2")]
        self.assertEqual(sorted(x["precision"] for x in s), ["fp16", "fp32"])
        tex = "\n".join(sd.timing_latex(self.sel["timing"])[0])
        self.assertIn("torch-cuda fp16", tex)
        self.assertIn("torch-cuda fp32", tex)

    def test_unstable_cells_are_flagged(self):
        p50 = self.cell("lenovo-cpu", "exact", 128)
        lam = self.cell("lenovo-cpu", "exact", 256)
        cur = self.cell("orin-nano", "exact", 512)
        self.assertEqual(len(p50["flags"]), 1)
        self.assertIn("per-seed p50 18.4 / 8.2 / 18.3 ms: max/min 2.24 > 1.5", p50["flags"][0])
        self.assertEqual(lam["flags"], ["per-seed Λ 0.95 / 3.91 / 3.90: max/min 4.12 > 1.5"])
        self.assertIn("per-seed Λ 2.00 / 4.50 / 4.40: max/min 2.25 > 1.5", cur["flags"])
        flagged = {(c["device"], c["mode"], c["model"], c["S"]) for c in self.cells if c["flags"]}
        self.assertEqual(flagged, {("lenovo-cpu", "default", "exact", 128), ("lenovo-cpu", "default", "exact", 256),
                                   ("orin-nano", "MAXN_SUPER", "exact", 512)})
        lines, _ = sd.live_latex(self.cells)
        rows = [i for i, ln in enumerate(lines) if "$^\\dagger$ &" in ln]
        self.assertEqual(len(rows), 3)
        i128 = next(i for i in rows if lines[i].startswith("exact & 128$^\\dagger$ &"))
        group = [ln for ln in lines[:i128] if ln.startswith("\\multicolumn{8}{l}{\\texttt{")][-1]
        self.assertIn("\\texttt{lenovo-cpu} (default)", group)        # the device's group line
        # a flagged cell of a current session is left out of the figure and the leave-one-out check
        _, fig_ids = sd.figure(self.cells, self.d / "f", "fig", ("pdf",))
        self.assertTrue(set(self.cell("orin-nano", "exact", 256)["run_ids"]) <= set(fig_ids))
        self.assertFalse(set(cur["run_ids"]) & set(fig_ids))
        self.assertFalse(set(cur["run_ids"]) & set(sd.lodo(self.cells, family_name="exact")["run_ids"]))
        # a seed that ran another checkpoint flags its cell too
        rows = [dict(r, notes=r["notes"].replace("ckpt=g1long-jepa_p2-s0", "ckpt=g1gpu-jepa_p2-s0"))
                if (r["device"], r["device_mode"], r["model"], r["S"], r["seed"])
                == ("rtx5080", "default", "jepa_p2", "256.0", "1") else r
                for r in self.sel["live"]]
        bad = [x for x in sd.live_cells(rows) if x["device"] == "rtx5080" and x["flags"]]
        self.assertEqual([(x["model"], x["S"]) for x in bad], [("jepa_p2", 256)])
        self.assertIn("seeds differ in ckpt", bad[0]["flags"][0])
        # L-47: a seed re-recorded on the calibrated references flags its cell (old rows carry no note)
        rows = [dict(r, notes=r["notes"] + "; ref_kernels=calibrated")
                if (r["device"], r["device_mode"], r["model"], r["S"], r["seed"])
                == ("rtx5080", "default", "jepa_p2", "256.0", "1") else r
                for r in self.sel["live"]]
        bad = [x for x in sd.live_cells(rows) if x["device"] == "rtx5080" and x["flags"]]
        self.assertEqual([(x["model"], x["S"]) for x in bad], [("jepa_p2", 256)])
        self.assertIn("seeds differ in ref_kernels", bad[0]["flags"][0])

    def test_unstable_timing_cell_is_marked_not_dropped(self):
        c = next(c for c in self.sel["timing"] if c["device"] == "lenovo-cpu" and c["S"] == 128)
        self.assertTrue(sd.timing_flags(c))
        lines, ids = sd.timing_latex(self.sel["timing"])
        self.assertIn(c["run_id"], ids)
        self.assertEqual(sum(ln.count("$^\\dagger$") for ln in _body(lines)), 1)

    def test_units_and_boards(self):
        cn = sd.counts(["rtx5080", "lenovo-cpu", "desktop-x86", "orin-nano", "orin-nano-cpu", "cloud-x86"])
        self.assertEqual(cn["units"]["lenovo-cpu"], ["desktop-x86", "lenovo-cpu"])
        self.assertEqual(len(cn["units"]), 5)
        self.assertEqual(cn["boards"], {"cloud-x86": ["cloud-x86"], "orin-nano": ["orin-nano", "orin-nano-cpu"],
                                        "rtx5080": ["desktop-x86", "lenovo-cpu", "rtx5080"]})
        self.assertEqual(sd.count_line(cn), "6 device labels, 5 compute units, 3 boards")
        res = sd.lodo(self.cells)                     # jepa_p2: four units (desktop-x86 inside lenovo-cpu)
        self.assertEqual(res["groups"], ["lenovo-cpu", "orin-nano", "orin-nano-cpu", "rtx5080"])
        self.assertIsNotNone(res["result"])
        self.assertEqual(res["result"]["lenovo-cpu"]["n"], 24)        # idle + desktop-x86, 4 S x 3 seeds each
        self.assertTrue(math.isfinite(res["median_ratio"]))
        board = sd.lodo(self.cells, level="board")
        self.assertIsNone(board["result"])                # two boards: not computed
        self.assertIn("2 boards", board["note"])
        from latmpc.analysis import envelope as env
        sp = sd.seed_pairing(self.cells)
        self.assertEqual(sp["n"], len(res["run_ids"]))
        ers, _ = env.load_episode_rows([r for c in sd.usable(self.cells) if c["model"] == "jepa_p2" for r in c["rows"]])
        self.assertAlmostEqual(sp["seeds"], env.seed_spread(ers)[0], places=12)   # the leave-one-out denominator
        self.assertTrue(0 < sp["devices"] < 1, sp)

    def test_orin_rows_appear_and_orin_card_stays_out(self):
        live_tex = "\n".join(sd.live_latex(self.cells)[0])
        timing_tex = "\n".join(sd.timing_latex(self.sel["timing"])[0])
        for label in ("orin-nano", "orin-nano-cpu"):
            self.assertIn(f"\\texttt{{{label}}} (MAXN\\_SUPER)", live_tex)
            self.assertIn(f"\\texttt{{{label}}} (MAXN\\_SUPER)", timing_tex)
        self.assertNotIn("tensorrt", timing_tex)          # run_timing_card.sh layout: not devpoint-v0
        self.assertFalse(sd.is_timing({"kind": "timing", "device": "orin-nano", "device_mode": "MAXN_SUPER",
                                       "trace_path": "traces/orin-nano/mode2/timing_plan_x.csv"}))
        self.assertFalse(sd.is_timing({"kind": "timing", "device": "orin-nano", "device_mode": "mode2",
                                       "trace_path": "traces/orin-nano/mode2/jepa/timing_plan_x.csv"}))
        self.assertTrue(sd.is_timing({"kind": "timing", "device": "cloud-x86", "device_mode": "omp1",
                                      "trace_path": "results/devpoint/cloud-x86/omp1/timing/exact/t.csv"}))
        self.assertFalse(sd.is_timing({"kind": "timing", "device": "rtx5080", "device_mode": "default",
                                       "trace_path": "traces/lenovo-cpu/default/timing/exact/t.csv"}))
        self.assertEqual(self.cell("orin-nano", "exact", 256)["n"], 3)   # the run_live_check.sh row is not a seed

    def test_latest_run_per_seed(self):
        old = [r["run_id"] for r in self.sel["live_superseded"]]
        self.assertEqual(len(old), 1)
        self.assertTrue(old[0].startswith("20261113-"))
        self.assertNotIn(old[0], self.cell("rtx5080", "jepa_p2", 64)["run_ids"])

    def test_generators_render_and_raise_without_devpoint_rows(self):
        out = self.d / "gen"
        ids_t = paper.timing_devices_table([r for r in self.rows if r["kind"] in ("timing", "episode")],
                                           "tab_timing_devices", out / "t.tex")
        ids_l = paper.live_devices_table([r for r in self.rows if r["kind"] == "episode" and r["clock"] == "LIVE"],
                                         "tab_live_devices", out / "l.tex")
        a = paper.fig_envelope_shakedown(self.rows, "fig_envelope_shakedown", out / "a" / "f.pdf")
        b = paper.fig_envelope_shakedown(self.rows, "fig_envelope_shakedown", out / "b" / "f.pdf")
        self.assertEqual(a, b)
        self.assertEqual((out / "a" / "f.pdf").read_bytes(), (out / "b" / "f.pdf").read_bytes())
        self.assertNotIn(b"CreationDate", (out / "a" / "f.pdf").read_bytes())
        self.assertEqual(len(ids_l), len(self.sel["live"]))
        self.assertTrue(set(ids_t) <= {r["run_id"] for r in self.sel["timing_rows"]})
        self.assertIn("superseded by idle", (out / "t.tex").read_text())   # episode rows give the status
        for p in (out / "t.tex", out / "l.tex"):
            s = p.read_text()
            self.assertEqual(s.count("\\begin{tabular}"), s.count("\\end{tabular}"))
            self.assertEqual(s.count("$") % 2, 0)
            self.assertIn("shakedown before pre-registration, exploratory", s)
        other = [r for r in self.rows if not (sd.is_live(r) or sd.is_timing(r))]
        for fn, arg in ((paper.timing_devices_table, out / "x.tex"), (paper.live_devices_table, out / "y.tex"),
                        (paper.fig_envelope_shakedown, out / "z.pdf")):
            with self.assertRaisesRegex(ValueError, "^x: no "):
                fn(other, "x", arg)

    def test_replan_ticks(self):
        self.assertEqual(sd.replan_ticks(self.sel["live"])[0], [5])
        self.assertIn("not recorded", sd.replan_ticks(self.sel["live"])[1])
        rows = [dict(r, notes=r["notes"] + "; replan_ticks=10") for r in self.sel["live"]]
        self.assertEqual(sd.replan_ticks(rows), ([10], "the rows' replan_ticks notes"))

    def test_report_and_cli(self):
        man = self.d / "m.csv"
        with open(man, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(self.rows)
        out = self.d / "r" / "v2.md"
        self.assertEqual(sd.main(["--manifest", str(man), "--out", str(out), "--fig", str(self.d / "r" / "f.png")]), 0)
        md = out.read_text()
        for r in self.sel["live"] + self.sel["live_superseded"] + self.sel["timing_rows"]:
            self.assertIn(r["run_id"], md)
        self.assertIn("Device points (a current session): 5 device labels, 4 compute units, 2 boards", md)
        self.assertIn("no complete session (not counted): cloud-x86, pi5", md)
        self.assertIn("only the latest complete session (the largest LIVE run_id) enters the figure", md)
        self.assertIn("| lenovo-cpu | – | default | 24/24 |", md)
        self.assertIn("| superseded by idle |", md)
        self.assertIn("| rtx5080 | cudagraphs | default+cudagraphs | 12/12 |", md)
        self.assertIn("| lenovo-cpu | – | idle-omp4pin | 0 | – | timing only |", md)
        self.assertIn("an arm never supersedes the plain session nor is superseded by it", md)
        self.assertIn("pipeline check, never quoted in the paper or on the site", md)
        self.assertIn("median over held-out units", md)
        self.assertIn("Leave one board out (jepa_p2): not computed", md)
        self.assertIn("- lenovo-cpu (default), superseded by idle: exact S = 128, U = 10: per-seed p50 18.4 / 8.2 "
                      "/ 18.3 ms", md)
        self.assertIn("per-seed Λ 0.95 / 3.91 / 3.90: max/min 4.12 > 1.5", md)
        self.assertIn("Confirmed on main by 52da88d", md)
        self.assertNotIn("not tested", md)
        self.assertIn("The cause of the timing marks is unknown", md)
        self.assertIn("lenovo-cpu: 0 of the 1 marked cells of session default are marked again in session idle", md)
        self.assertIn("Seed pairing, a note for PREREG (L-13)", md)
        self.assertIn("S·U·4 ≥ 32,768", md)
        self.assertIn("(⌈Λ⌉ − 1)/5", md)
        self.assertIn("replanning falls below 20 Hz", md)
        self.assertIn("**no run_info.txt**", md)            # fixture traces do not exist
        self.assertGreater((self.d / "r" / "f.png").stat().st_size, 1000)
        with self.assertRaises(SystemExit):
            sd.main(["--manifest", str(man), "--out", str(man)])
        few = [r for r in self.rows if r["device"] in ("rtx5080", "lenovo-cpu")]
        self.assertIn("not computed: 2 units", sd.report_md(few))

    def test_tracked_manifest_untouched(self):
        self.assertEqual(_sha(TRACKED_MANIFEST), self.tracked_before)


if __name__ == "__main__":
    unittest.main()
