"""L-29: every paper generator on a synthetic manifest fixture.

The fixture (:func:`build_fixture`) plants known answers:

* every LIVE row of ``jepa_p2`` follows one envelope, log rmse = BETA . (1, log B, log Lambda, m),
  on four devices with no device offset (L1 holds by construction);
* clock ranking: five configurations (model ``exact``, policy ``fixed/hold``) whose CONSTANT /
  QUANTILE / REPLAY means give Spearman 0.8 / 0.9 / 1.0 against LIVE on orin-nano;
* crossover on orin-nano (LIVE, fixed/shift): jepa_p2 = c B^-0.5 vs pred = 2 B^-0.2, B* = 1000;
* policy table per (device, power mode), two refs per seed: Anytime closes 80 / 70 / 90 / 60 /
  75 % of the Fixed(256, 10)-to-Table gap (min 60 %), Feedback 50 % everywhere; orin-nano/25W
  runs TensorRT fp16 only; policy rows' B is solved from the envelope so L1 still holds;
* j_per_s on orin-nano and rtx-5080; TensorRT fp32/fp16/int8 rows on orin-nano, named as
  model_factory names them (``jepa_p2-<stem>-<hash>-trt-<p>``);
* eval rows + results JSON (open-loop table) and timing rows (timing card);
* every episode row above carries ``phase=confirmatory`` (what the frozen PREREG configs will write): the
  L1-L6 generators read only such rows (paper.confirmatory);
* L-44: devpoint-v0 rows of ``rtx5080`` and ``lenovo-cpu`` (:func:`devpoint_rows`), untagged like every
  real pre-freeze row: timing rows in run_device_point.sh's trace layout and LIVE rows of both models. They
  feed the three V2 entries and must never reach an L1-L6 entry (test_untagged_rows_never_reach_l1_l6).

The paper folder and the claim ledger are copied into a temp tree with the repo's relative
layout (``paper``, ``notes/outputs/claims/LEDGER.md``), so
``check_claims.py`` finds the ledger via ``HERE.parent``; the copy's registry points
``manifest:`` at the fixture and ``package_root:`` at this experiment directory. Every device holds an S sweep, so the Fixed
baseline must be pinned (paper.FIXED_BASELINE = (256, 10), as PREREG will): the pipeline test runs
gen_results.py with that pin; the unpinned ambiguity is checked on the generator (test_insufficient_data_raises).

Paper draft 4 (2026-11-28) took the L-16 / L-10 / L-44 entries out of paper/results-registry.yaml; their generators
stay in latmpc.analysis.paper for the site and the results files, so this module keeps their registry lines in
DRAFT3_ENTRIES and exercises the generators from there. Registry-level assertions cover registered ids only.
"""

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
REPO = EXP.parents[1]
PAPER = REPO / "paper"
LEDGER = REPO / "notes" / "outputs" / "claims" / "LEDGER.md"
TRACKED_MANIFEST = EXP / "manifest.csv"
# R-03c: the public release ships neither paper/ nor the claim ledger (nor AGENTS.md), so the classes
# that read them skip there; inside the research repository (AGENTS.md present) a missing paper folder still fails.
from tests._release import IN_REPO  # noqa: E402  (AGENTS.md at REPO, recognised as in tests/_release.py)
HAVE_PAPER = (PAPER / "results-registry.yaml").is_file() and (PAPER / "tools" / "gen_results.py").is_file()
NEEDS_PAPER = unittest.skipUnless(IN_REPO or HAVE_PAPER, "needs paper/ (not shipped in the release export)")
NEEDS_PAPER_AND_LEDGER = unittest.skipUnless(
    IN_REPO or (HAVE_PAPER and LEDGER.is_file()),
    "needs paper/ and notes/outputs/claims/LEDGER.md (not shipped in the release export)")

import matplotlib  # noqa: F401  (a missing dependency is a failure, not a skip)
import yaml

from latmpc.manifest import COLUMNS

DEVICES = {  # device: (Lambda, m) of the fixed baseline and the crossover sweep
    "orin-nano": (0.5, 0.05), "rtx-5080": (0.2, 0.01), "pi5": (2.5, 0.30), "cloud-x86": (0.8, 0.08)}
# (device, power mode) groups of the policy table: (Lambda, m, anytime gap fraction, model label)
TRT = "jepa_p2-g1gpu-1a2b3c4d-trt-{}"
POLICY_GROUPS = {("orin-nano", "15W"): (0.5, 0.05, 0.8, "jepa_p2"),
                 ("orin-nano", "25W"): (0.4, 0.04, 0.7, TRT.format("fp16")),
                 ("rtx-5080", ""): (0.2, 0.01, 0.9, "jepa_p2"),
                 ("pi5", ""): (2.5, 0.30, 0.6, "jepa_p2"),
                 ("cloud-x86", ""): (0.8, 0.08, 0.75, "jepa_p2")}
FIXED_SU = (256, 10)
REF_FACTOR = {0: 1.0, 100: 1.1}      # two references per seed: gp<seed>, gp<seed + 100>
SEEDS = (0, 1, 2, 3)
BSTAR = 1000.0
GRID = (64, 128, 256, 512, 1024, 2048, 4096, 8192)
L0, M0 = DEVICES["orin-nano"]
# intercept chosen so that on orin-nano (Lambda L0, m M0) jepa_p2 = 2 BSTAR^0.3 B^-0.5
BETA = (math.log(2 * BSTAR ** 0.3) - 0.4 * math.log(L0) - 1.5 * M0, -0.5, 0.4, 1.5)
RANK_LIVE = (0.5, 0.8, 1.1, 1.6, 2.0)
RANK_PROXY = {"CONSTANT": (0.5, 1.1, 0.8, 2.0, 1.6), "QUANTILE": (0.55, 0.85, 1.15, 2.1, 1.65),
              "REPLAY": (0.6, 0.9, 1.2, 1.7, 2.1)}
J_PER_B = {"orin-nano": 0.002, "rtx-5080": 0.02}
PREC = {"fp32": (0.6, 0.06), "fp16": (0.35, 0.03), "int8": (0.25, 0.02)}


def envelope(B, lam, m):
    return math.exp(BETA[0] + BETA[1] * math.log(B) + BETA[2] * math.log(lam) + BETA[3] * m)


def solve_B(y, lam, m):
    """The B at which the envelope gives ``y`` (so policy rows stay on the surface)."""
    return math.exp((math.log(y) - BETA[0] - BETA[2] * math.log(lam) - BETA[3] * m) / BETA[1])


def _row(rid, *, device, model, policy, clock, S, U, B, lam, m, y, seed, contention="",
         j_per_s="", notes="", device_mode="", ref_id=None, phase="confirmatory"):
    """An episode row; ``phase=confirmatory`` in its notes unless ``phase`` is None (exploratory)."""
    notes = "; ".join(s for s in (f"phase={phase}" if phase else "", notes) if s)
    r = {k: "" for k in COLUMNS}
    r.update(run_id=rid, kind="episode", seed=str(seed), device=device, model=model, policy=policy,
             clock=clock, contention=contention, ref_id=ref_id or f"gp{seed}", device_mode=device_mode,
             S=repr(float(S)),
             U=repr(float(U)), B=repr(float(B)), miss_rate=repr(float(m)), rmse_pos=repr(float(y)),
             p50=repr(float(lam * 0.006)), p95=repr(float(lam * 0.01)), j_per_s=j_per_s,
             notes=notes)
    r["lambda"] = repr(float(lam))
    return r


def _jps(device, B):
    return repr(J_PER_B[device] * B + 1.0) if device in J_PER_B else ""


def episode_rows(seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 0.03, len(SEEDS))      # per-seed factor shared by every condition (pairing)
    noise = lambda: math.exp(rng.normal(0, 0.02))   # noqa: E731
    rows = []
    for d, (lam, m) in DEVICES.items():
        # envelope cells with varied (B, Lambda, m); orin-nano gets the crossover sweep instead
        if d == "orin-nano":
            for model, f in (("jepa_p2", lambda B: envelope(B, L0, M0)),
                             ("pred", lambda B: 2.0 * B ** -0.2), ("nominal", lambda B: 3.0 * B ** -0.2)):
                for B in GRID:
                    for s in SEEDS:
                        rows.append(_row(f"ep-{d}-{model}-B{B}-s{s}", device=d, model=model,
                                         policy="fixed/shift", clock="LIVE", S=B // 16, U=16, B=B,
                                         device_mode="15W",
                                         lam=L0, m=M0, y=f(B) * math.exp(z[s]) * noise(), seed=s,
                                         j_per_s=_jps(d, B) if model == "jepa_p2" else ""))
        else:
            for c in range(6):
                B = float(np.exp(rng.uniform(math.log(64), math.log(8192))))
                cl = lam * float(np.exp(rng.uniform(-0.7, 0.7)))
                cm = min(max(m + float(rng.uniform(-0.05, 0.1)), 0.0), 0.9)
                for s in SEEDS:
                    rows.append(_row(f"ep-{d}-c{c}-s{s}", device=d, model="jepa_p2", policy="fixed/shift",
                                     clock="LIVE", S=B / 16, U=16, B=B, lam=cl, m=cm,
                                     y=envelope(B, cl, cm) * math.exp(z[s]) * noise(), seed=s,
                                     j_per_s=_jps(d, B)))
    # policy table per (device, mode): Fixed baseline, Table retune, Anytime, Feedback (paired)
    for (d, mode), (lam, m, gap, model) in POLICY_GROUPS.items():
        S0, U0 = FIXED_SU
        F = envelope(S0 * U0, lam, m)
        T = 0.7 * F
        planted = {"fixed": (F, lam, m), "table": (T, lam * 0.8, m * 0.5),
                   "anytime": (F - gap * (F - T), lam * 0.9, m * 0.6),
                   "feedback": (F - 0.5 * (F - T), lam * 0.85, m * 0.7)}
        for pol, (y, pl, pm) in planted.items():
            B = S0 * U0 if pol == "fixed" else solve_B(y, pl, pm)
            for s in SEEDS:
                for off, rf in REF_FACTOR.items():
                    rows.append(_row(f"ep-{d}-{mode or 'na'}-{pol}-s{s}-r{off}", device=d, model=model,
                                     policy=f"{pol}/shift", clock="LIVE", S=B / U0, U=U0, B=B, lam=pl,
                                     m=pm, y=y * math.exp(z[s]) * rf, seed=s, device_mode=mode,
                                     ref_id=f"gp{s + off}", j_per_s=_jps(d, B)))
    # clock ranking: LIVE on orin-nano, proxies on the synthetic injector
    for clk, vals in (("LIVE", RANK_LIVE), *RANK_PROXY.items()):
        dev = "orin-nano" if clk == "LIVE" else "synthetic-injector"
        for i, v in enumerate(vals):
            for s in SEEDS:
                rows.append(_row(f"rk-{clk}-{i}-s{s}", device=dev, model="exact", policy="fixed/hold",
                                 clock=clk, contention=f"k{i}", S=64 * (i + 1), U=10, B=640 * (i + 1),
                                 lam=0.5, m=0.05, y=v * (1 + 0.01 * (s - 1.5)), seed=s))
    # precision: TensorRT jepa_p2 on orin-nano
    for p, (pl, pm) in PREC.items():
        for S in (64, 128, 256, 512):
            lam = pl * (S / 256) ** 0.5
            B = S * 15
            for s in SEEDS:
                rows.append(_row(f"pr-{p}-S{S}-s{s}", device="orin-nano", model=TRT.format(p),
                                 policy="fixed/shift", clock="LIVE", S=S, U=15, B=B, lam=lam, m=pm,
                                 y=envelope(B, lam, pm) * math.exp(z[s]) * noise(), seed=s,
                                 j_per_s=_jps("orin-nano", B), device_mode="15W"))
    return rows


def eval_rows(d: Path):
    """Open-loop evals (k = 60, linear curves), 5080 full recipe (g1gpu, L-42b): jepa pos 1.0/1.2/1.1,
    pred 2.0/1.5, jepa_p2 0.9/1.1, jepa_p4 0.8/1.0, nominal_mhat 2.5 and nominal 9.0 (checkpoint-free); one CPU-recipe
    (g1long) jepa_p2 eval at 99 that the open-loop generators must exclude."""
    rows = []
    for m, s, pos, att, rec in (("jepa", 0, 1.0, 2.0, "g1gpu"), ("jepa", 1, 1.2, 4.0, "g1gpu"),
                                ("jepa", 2, 1.1, 3.0, "g1gpu"), ("pred", 0, 2.0, 3.0, "g1gpu"),
                                ("pred", 1, 1.5, 3.5, "g1gpu"), ("jepa_p2", 0, 0.9, 2.5, "g1gpu"),
                                ("jepa_p2", 1, 1.1, 3.5, "g1gpu"), ("jepa_p4", 0, 0.8, 2.0, "g1gpu"),
                                ("jepa_p4", 1, 1.0, 3.0, "g1gpu"), ("nominal_mhat", 0, 2.5, 5.0, ""), ("nominal", 0, 9.0, 6.0, ""),
                                ("jepa_p2", 2, 99.0, 99.0, "g1long")):
        rid = f"ev-{rec or 'nockpt'}-{m}-s{s}"
        ks = range(1, 61)
        p = d / f"{rid}.json"
        ckpt = f"weights/ckpt/{rec}-{m}-s{s}.pt" if rec else m
        p.write_text(json.dumps({"run_id": rid, "model": m, "train_run_id": "", "n_windows": 100,
                                 "config": {"ckpt": ckpt, "data": "d.h5",
                                            "split": "test"},
                                 "curves": {"pos_rmse": [pos * k / 60 for k in ks],
                                            "att_rms_deg": [att * k / 60 for k in ks],
                                            "CR": [1 + k / 60 for k in ks], "ER": [0.01 * k for k in ks]}}),
                     encoding="utf-8")
        r = {k: "" for k in COLUMNS}
        r.update(run_id=rid, kind="eval", seed=str(s), model=m, U="60", rmse_pos=repr(pos),
                 rmse_att=repr(att), notes=f"K=60; results={p}; rmse_att in degrees")
        rows.append(r)
    return rows


def timing_rows():
    rows = []
    for i, (mode, prec, S) in enumerate((("15W", "fp16", 256), ("15W", "fp32", 256), ("MAXN", "fp16", 512))):
        r = {k: "" for k in COLUMNS}
        r.update(run_id=f"tm-{i}", kind="timing", seed="0", device="orin-nano", device_mode=mode,
                 S=str(S), U="15", p50=repr(0.004 + 0.001 * i), p95=repr(0.006 + 0.001 * i),
                 p99=repr(0.008 + 0.001 * i),
                 notes=f"L-10a timing; backend=tensorrt; what=rollout; precision={prec}; j_per_call=0.02")
        rows.append(r)
    r = {k: "" for k in COLUMNS}
    r.update(run_id="tm-idle", kind="timing", seed="0", device="orin-nano", device_mode="15W",
             policy="idle", j_per_s="3.1")
    return rows + [r]


def devpoint_rows():
    """devpoint-v0 rows (L-44), exploratory (no phase tag): plan timing at S in {64, 256} (torch, fp32 and on
    the GPU fp16; the exact model at its 0.025 s substep) and complete LIVE sessions (both models, S 64-512,
    three seeds: the protocol's 24 episodes) on two labels of one board."""
    rows = []
    for d, (dev, mode, lam, thr) in enumerate((("rtx5080", "cuda", 1.8, "20"), ("lenovo-cpu", "cpu", 1.1, "20"))):
        for S in (64, 256):
            for prec in ("fp32", "fp16") if dev == "rtx5080" else ("fp32",):
                for model, sub in (("jepa_p2", ""), ("exact", "; exact_dt_sim=0.025")):
                    if model == "exact" and prec == "fp16":
                        continue
                    r = {k: "" for k in COLUMNS}
                    r.update(run_id=f"dp-{dev}-{model}-{prec}-S{S}", kind="timing", seed="0", device=dev,
                             device_mode="default", model=model, policy="fixed-plan", S=str(S), U="10",
                             p50=repr(0.004 + 0.01 * d + 1e-5 * S), p95=repr(0.005 + 0.01 * d + 1e-5 * S),
                             p99=repr(0.006 + 0.01 * d + 1e-5 * S),
                             trace_path=f"traces/{dev}/default/timing/{model}/plan_{prec}_S{S}.csv",
                             notes=f"L-10a timing; backend=torch-{mode}; what=plan; precision={prec}; "
                                   f"torch_threads={thr}{sub}")
                    rows.append(r)
        for S in (64, 128, 256, 512):
            for model, f in (("exact", 1.0), ("jepa_p2", 0.6)):
                for s in range(3):
                    y = 0.5 * (S / 64) ** -0.3 * (f * lam) ** 0.4 * (1.0 + 0.1 * s)
                    rows.append(_row(f"dp-{dev}-{model}-S{S}-s{s}", device=dev, model=model, policy="fixed/shift",
                                     clock="LIVE", S=S, U=10, B=S * 10, lam=f * lam * (1 + 0.02 * s),
                                     m=min(1.0, max(f * lam - 0.8, 0.0)), y=y, seed=s, device_mode="default",
                                     ref_id="gp0", phase=None,
                                     notes=f"config=live_exact.yaml; protocol=devpoint-v0; model_dt_sim=0.025; "
                                           f"torch_device={mode}; ckpt={'none' if f == 1.0 else 'g1long-jepa_p2-s0'}; "
                                           f"stale_frac={0.2 if f * lam > 1.5 else 0.02}"))
    return rows


def build_fixture(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    man = d / "manifest.csv"
    with open(man, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(eval_rows(d) + episode_rows() + timing_rows() + devpoint_rows())
    return man


def copy_paper(root: Path, manifest: Path) -> Path:
    """Paper folder + ledger under ``root`` with the repo's layout; registry repointed."""
    dst = root / "paper"
    shutil.copytree(PAPER, dst, ignore=shutil.ignore_patterns("generated", "build", "*.pdf", "*.aux",
                                                              "*.log", "*.fls", "*.fdb_latexmk"))
    (root / "notes" / "outputs" / "claims").mkdir(parents=True)
    shutil.copy2(LEDGER, root / "notes" / "outputs" / "claims" / "LEDGER.md")
    reg = dst / "results-registry.yaml"
    s = reg.read_text(encoding="utf-8")
    s, n1 = re.subn(r"^manifest: .*$", f"manifest: {manifest}", s, flags=re.M)
    s, n2 = re.subn(r"^package_root: .*$", f"package_root: {EXP}", s, flags=re.M)
    assert n1 == n2 == 1
    reg.write_text(s, encoding="utf-8")
    return dst


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def _registry():
    return yaml.safe_load((PAPER / "results-registry.yaml").read_text())["results"]


STAGE_MODULE = "latmpc.analysis.paper_prereg:"

# Registry entries of paper drafts 1-3 (copied verbatim from paper/results-registry.yaml at f944bcd2). They left the
# registry with paper draft 4 on 2026-11-28; the generators stay in code (latmpc.analysis.paper) for the site and the
# results files, so the fixture tests below still run them with their original queries.
_Q_XO = "kind=episode;device=orin-nano;clock=LIVE;policy=fixed/shift;contention="
DRAFT3_ENTRIES = {
    "fig1_envelope":           {"ledger": "PL1", "kind": "figure", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:fig_envelope"},
    "tab_lodo":                {"ledger": "PL2", "kind": "table",  "wp": "L-16", "query": "kind=episode;clock=LIVE", "generator": "latmpc.analysis.paper:lodo_table"},
    "var_explained_env":       {"ledger": "PL1", "kind": "number", "wp": "L-16", "query": "kind=episode;clock=LIVE", "generator": "latmpc.analysis.paper:var_explained_env"},
    "var_explained_device":    {"ledger": "PL1", "kind": "number", "wp": "L-16", "query": "kind=episode;clock=LIVE", "generator": "latmpc.analysis.paper:var_explained_device"},
    "lodo_err_over_seed_spread": {"ledger": "PL2", "kind": "number", "wp": "L-16", "query": "kind=episode;clock=LIVE", "generator": "latmpc.analysis.paper:lodo_ratio"},
    "abs_lodo":                {"ledger": "PL2", "kind": "number", "wp": "L-16", "query": "kind=episode;clock=LIVE", "generator": "latmpc.analysis.paper:lodo_ratio"},
    "fig_clock_rank":          {"ledger": "PL3", "kind": "figure", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:fig_clock_rank"},
    "spearman_constant":       {"ledger": "PL3", "kind": "number", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:spearman_constant"},
    "spearman_quantile":       {"ledger": "PL3", "kind": "number", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:spearman_quantile"},
    "spearman_replay":         {"ledger": "PL3", "kind": "number", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:spearman_replay"},
    "abs_clock":               {"ledger": "PL3", "kind": "number", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:spearman_constant"},
    "fig_crossover":           {"ledger": "PL4", "kind": "figure", "wp": "L-16", "query": _Q_XO,                     "generator": "latmpc.analysis.paper:fig_crossover"},
    "bstar":                   {"ledger": "PL4", "kind": "number", "wp": "L-16", "query": _Q_XO,                     "generator": "latmpc.analysis.paper:bstar"},
    "bstar_ci":                {"ledger": "PL4", "kind": "number", "wp": "L-16", "query": _Q_XO,                     "generator": "latmpc.analysis.paper:bstar_ci"},
    "abs_crossover":           {"ledger": "PL4", "kind": "number", "wp": "L-16", "query": _Q_XO,                     "generator": "latmpc.analysis.paper:bstar"},
    "tab_policy":              {"ledger": "PL5", "kind": "table",  "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:policy_table"},
    "anytime_gap_closed_min":  {"ledger": "PL5", "kind": "number", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:anytime_gap_min"},
    "fig_energy":              {"ledger": "PL6", "kind": "figure", "wp": "L-16", "query": "kind=episode",            "generator": "latmpc.analysis.paper:fig_energy"},
    "fig_precision":           {"ledger": "PL7", "kind": "figure", "wp": "L-16", "query": "kind=episode;device=orin-nano", "generator": "latmpc.analysis.paper:fig_precision"},
    "tab_timing_card":         {"ledger": "PL9", "kind": "table",  "wp": "L-10", "query": "kind=timing;device=orin-nano", "generator": "latmpc.analysis.paper:timing_card_table"},
    "tab_timing_devices":      {"ledger": "PL9", "kind": "table",  "wp": "L-44", "query": "kind=timing|episode",     "generator": "latmpc.analysis.paper:timing_devices_table"},
    "tab_live_devices":        {"ledger": "PL1", "kind": "table",  "wp": "L-44", "query": "kind=episode;clock=LIVE", "generator": "latmpc.analysis.paper:live_devices_table"},
    "fig_envelope_shakedown":  {"ledger": "PL1", "kind": "figure", "wp": "L-44", "query": "kind=episode;clock=LIVE", "generator": "latmpc.analysis.paper:fig_envelope_shakedown"},
}


def _stage_ids() -> set:
    """Draft-2 entries scored by the frozen PREREG code (latmpc.analysis.paper_prereg). The L-29 fixture has no
    pre-registered rows, so on it they stay TBD by design; tests/test_paper_prereg.py checks them on the tracked
    manifest against the committed scores."""
    return {rid for rid, e in _registry().items() if e["generator"].startswith(STAGE_MODULE)}


def _select(rows, query):
    """gen_results.filter_rows: ';'-joined column=value conditions, '|' between alternative values."""
    conds = [(k.strip(), {a.strip() for a in v.split("|")})
             for k, v in (c.split("=", 1) for c in query.split(";") if c.strip())]
    return [r for r in rows if all(r.get(k) in vs for k, vs in conds)]


PIN = ("import runpy, sys; sys.path.insert(0, {exp!r}); import latmpc.analysis.paper as p; "
       "p.FIXED_BASELINE = {su!r}; runpy.run_path('tools/gen_results.py', run_name='__main__')")


def _gen(paper: Path, pin: bool):
    cmd = ([sys.executable, "-c", PIN.format(exp=str(EXP), su=FIXED_SU)] if pin
           else [sys.executable, "tools/gen_results.py"])
    return subprocess.run(cmd, cwd=paper, capture_output=True, text=True, timeout=300)


@NEEDS_PAPER_AND_LEDGER
class TestPaperPipeline(unittest.TestCase):
    """(a) gen_results fills every entry, (b) check_claims --final passes, (c) the tracked
    manifest is untouched; all in a temp copy of the paper tree."""

    @classmethod
    def setUpClass(cls):
        cls.tracked_before = _sha(TRACKED_MANIFEST)
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.man = build_fixture(root / "fixture")
        cls.paper = copy_paper(root / "tree", cls.man)
        cls.unpinned = _gen(cls.paper, pin=False)
        cls.gen = _gen(cls.paper, pin=True)
        cls.claims = subprocess.run([sys.executable, "tools/check_claims.py", "--final"],
                                    cwd=cls.paper, capture_output=True, text=True, timeout=120)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_every_entry_ok(self):
        self.assertEqual(self.gen.returncode, 0, self.gen.stderr)
        out = self.gen.stdout
        stage = _stage_ids()
        self.assertEqual({r for r in re.findall(r"(?m)^TBD\s+(\S+)", out)}, stage, out)
        for rid in set(_registry()) - stage:
            self.assertRegex(out, rf"(?m)^OK\s+{re.escape(rid)}\s", out)
        res = (self.paper / "generated" / "results.tex").read_text()
        self.assertEqual(set(re.findall(r"\\tbd\{([^}]*)\}", res)), stage)
        for rid, e in _registry().items():
            if rid in stage:
                continue
            if e["kind"] != "number":
                ext = "pdf" if e["kind"] == "figure" else "tex"
                self.assertGreater((self.paper / "generated" / f"{rid}.{ext}").stat().st_size, 100, rid)

    def test_a_unpinned_fixed_baseline(self):
        """Without FIXED_BASELINE, the S sweeps make the Fixed baseline ambiguous. The two policy entries that
        depended on the pin (tab_policy, anytime_gap_closed_min) left the registry with draft 4, so no registered
        entry may turn TBD without it; the generator's own refusal is test_insufficient_data_raises."""
        self.assertEqual(self.unpinned.returncode, 0, self.unpinned.stderr)
        tbd = [(r, w) for r, w in re.findall(r"(?m)^TBD\s+(\S+)\s+(.*)$", self.unpinned.stdout)
               if r not in _stage_ids()]
        self.assertEqual(tbd, [], self.unpinned.stdout)

    def test_b_claims_final(self):
        """--final passes except for the stage entries, which the fixture cannot fill."""
        fails = re.findall(r"(?m)^FAIL (.*)$", self.claims.stdout)
        stage = _stage_ids()
        other = [f for f in fails if not any(re.search(rf"\b{re.escape(r)}\b", f) for r in stage)]
        self.assertEqual(other, [], self.claims.stdout + self.claims.stderr)

    def test_c_tracked_manifest_untouched(self):
        self.assertEqual(_sha(TRACKED_MANIFEST), self.tracked_before)
        self.assertNotIn(str(TRACKED_MANIFEST), self.gen.stdout)

    def test_known_values_in_results_tex(self):
        """results.tex defines every registered id once; the non-stage ones carry a value, not \\tbd (the planted
        clock-rank / crossover / policy values are checked on the generators in TestGenerators.test_e_known_values,
        their ids having left the registry with draft 4)."""
        res = (self.paper / "generated" / "results.tex").read_text()
        vals = dict(re.findall(r"\\defresult\{([^}]*)\}\{(.*)\}\{[^}]*\}\s*$", res, re.M))
        reg, stage = _registry(), _stage_ids()
        self.assertEqual(set(vals), set(reg))
        for rid in set(reg) - stage:
            self.assertNotIn("\\tbd", vals[rid], rid)
        for rid in stage:
            self.assertEqual(vals[rid], f"\\tbd{{{rid}}}", rid)


@NEEDS_PAPER                                  # every test reads the paper's results registry
class TestGenerators(unittest.TestCase):
    """(d) byte-stable figures, (e) known values, and ValueError on insufficient data."""

    @classmethod
    def setUpClass(cls):
        from latmpc.analysis import paper
        cls.paper = paper
        cls.saved_pin = paper.FIXED_BASELINE
        paper.FIXED_BASELINE = FIXED_SU
        cls.tmp = tempfile.TemporaryDirectory()
        cls.d = Path(cls.tmp.name)
        man = build_fixture(cls.d / "fixture")
        with open(man, newline="", encoding="utf-8") as fh:
            cls.rows = [dict(r) for r in csv.DictReader(fh)]
        cls.reg = {**DRAFT3_ENTRIES, **_registry()}   # the generators of drafts 1-3 keep their original queries

    @classmethod
    def tearDownClass(cls):
        cls.paper.FIXED_BASELINE = cls.saved_pin
        cls.tmp.cleanup()

    def call(self, rid, out=None, rows=None):
        e = self.reg[rid]
        fn = getattr(self.paper, e["generator"].split(":")[1])
        sel = _select(self.rows if rows is None else rows, e["query"])
        return fn(sel, rid) if e["kind"] == "number" else fn(sel, rid, out)

    def test_d_figures_byte_stable(self):
        # The fixture-driven figures of paper.py; paper_prereg's exploratory figure (fig_plan_age) reads committed
        # results JSON, not fixture rows, and is checked in test_plan_age.
        figs = [rid for rid, e in self.reg.items()
                if e["kind"] == "figure" and e["generator"].startswith("latmpc.analysis.paper:")]
        self.assertEqual(len(figs), 6)
        for rid in figs:
            a, b = self.d / "a" / f"{rid}.pdf", self.d / "b" / f"{rid}.pdf"
            ids_a, ids_b = self.call(rid, a), self.call(rid, b)
            self.assertEqual(ids_a, ids_b)
            self.assertTrue(ids_a, rid)
            self.assertGreater(a.stat().st_size, 1000, rid)
            self.assertEqual(a.read_bytes(), b.read_bytes(), rid)
            self.assertNotIn(b"CreationDate", a.read_bytes(), rid)

    def test_e_known_values(self):
        b, ids = self.call("bstar")
        self.assertLess(abs(math.log(float(b) / BSTAR)), math.log(1.2), b)
        # jepa_p2 (torch, fp32) + pred at the shared B levels only: no TRT, nominal or exact rows
        self.assertEqual(len(ids), 2 * len(GRID) * len(SEEDS))
        self.assertTrue(all(re.match(r"ep-orin-nano-(jepa_p2|pred)-B", i) for i in ids), ids[:3])
        fig_ids = self.call("fig_crossover", self.d / "x.pdf")
        self.assertFalse(any(i.startswith(("pr-fp16", "pr-int8", "ep-orin-nano-nominal"))
                             for i in fig_ids))                           # one precision, two models
        self.assertTrue(any(i.startswith("pr-fp32") for i in fig_ids))   # TRT fp32 = fp32 jepa_p2
        ci, _ = self.call("bstar_ci")
        lo, hi = (float(x) for x in re.findall(r"[\d.]+", ci))
        self.assertTrue(lo <= float(b) <= hi, (lo, b, hi))
        self.assertTrue(512 <= lo and hi <= 2048, ci)
        self.assertEqual(self.call("abs_clock")[0], "0.80")          # abs_* ids share the generator
        self.assertEqual(self.call("abs_crossover")[0], b)
        for rid, want in (("spearman_constant", "0.80"), ("spearman_quantile", "0.90"),
                          ("spearman_replay", "1.00")):
            v, ids = self.call(rid)
            self.assertEqual(v, want, rid)
            self.assertEqual(len(ids), 2 * 5 * len(SEEDS), rid)            # LIVE + proxy, shared configs
        v, ids = self.call("anytime_gap_closed_min")
        self.assertEqual(v, "60\\%")
        pairs = len(SEEDS) * len(REF_FACTOR)
        self.assertEqual(len(ids), len(POLICY_GROUPS) * 3 * pairs)       # Fixed + Table + Anytime
        self.assertTrue(any(TRT.format("fp16") in r["model"] for r in self.rows
                            if r["run_id"] in set(ids)))                   # orin 25W TRT rows kept
        env, _ = self.call("var_explained_env")
        self.assertGreater(float(env.rstrip("\\%")), 90)
        dev, _ = self.call("var_explained_device")
        self.assertLess(float(dev.rstrip("\\%")), 2)                       # no device offset planted
        ratio, ids = self.call("lodo_err_over_seed_spread")
        self.assertTrue(0.3 < float(ratio) < 3, ratio)
        self.assertFalse(any(i.startswith("rk-") for i in ids))           # jepa_p2 family LIVE only
        self.assertTrue(any(i.startswith("pr-fp16") for i in ids))        # TRT exports of the family kept

    def test_tables(self):
        for rid in ("tab_lodo", "tab_policy", "tab_openloop", "tab_timing_card", "tab_timing_devices",
                    "tab_live_devices"):
            out = self.d / "t" / f"{rid}.tex"
            ids = self.call(rid, out)
            self.assertTrue(ids, rid)
            s = out.read_text()
            self.assertEqual(s.count("\\begin{tabular}"), s.count("\\end{tabular}"), rid)
            self.assertEqual(s.count("$") % 2, 0, rid)
        s = (self.d / "t" / "tab_policy.tex").read_text()
        pairs = len(SEEDS) * len(REF_FACTOR)
        for (d, mode), (_, _, gap, model) in POLICY_GROUPS.items():
            prec = "fp16" if "fp16" in model else "fp32"
            self.assertRegex(s, rf"\\texttt\{{{re.escape(d)}\}} & {mode or '--'} & {prec} & {pairs} & "
                                rf".* & {100 * gap:.0f}\\% & 50\\% \\\\")

    def test_insufficient_data_raises(self):
        P = self.paper
        one_dev = [r for r in self.rows if r.get("device") == "orin-nano"]
        with self.assertRaises(ValueError):
            P.lodo_ratio(one_dev, "x")
        with self.assertRaises(ValueError):
            P.var_explained_device(one_dev, "x")
        no_proxy = [r for r in self.rows if r.get("clock") == "LIVE"]
        with self.assertRaises(ValueError):
            P.spearman_constant(no_proxy, "x")
        one_cfg = [r for r in self.rows if not r["run_id"].startswith("rk-") or "-0-" in r["run_id"]]
        with self.assertRaisesRegex(ValueError, "every proxy clock"):
            P.fig_clock_rank(one_cfg, "x", self.d / "c.pdf")
        pooled = _select(self.rows, "kind=episode;policy=fixed/shift")    # devices pooled: withheld
        with self.assertRaises(ValueError):
            P.bstar(pooled, "x")
        with self.assertRaises(ValueError):
            P.bstar_ci(pooled, "x")
        no_fp32 = [r for r in _select(self.rows, self.reg["bstar"]["query"])
                   if not (r["model"] == "jepa_p2" or r["model"].endswith("fp32"))]
        with self.assertRaisesRegex(ValueError, "ambiguous"):             # fp16 and int8 only
            P.bstar(no_fp32, "x")
        no_table = [r for r in self.rows if not r.get("policy", "").startswith("table")]
        with self.assertRaises(ValueError):
            P.anytime_gap_min(no_table, "x")
        no_25w_table = [r for r in self.rows if not (r.get("device_mode") == "25W"
                                                     and r.get("policy", "").startswith("table"))]
        with self.assertRaisesRegex(ValueError, "orin-nano/25W lacks table"):
            P.policy_table(no_25w_table, "x", self.d / "p.tex")
        no_any = [r for r in self.rows if not (r.get("device") == "pi5"
                                               and r.get("policy", "").startswith("anytime"))]
        with self.assertRaisesRegex(ValueError, "pi5"):
            P.anytime_gap_min(no_any, "x")
        P.FIXED_BASELINE = None
        try:
            with self.assertRaisesRegex(ValueError, "several Fixed settings"):
                P.anytime_gap_min(self.rows, "x")
        finally:
            P.FIXED_BASELINE = FIXED_SU
        with self.assertRaises(ValueError):
            P.fig_energy([r for r in self.rows if not r.get("j_per_s")], "x", self.d / "e.pdf")
        fp32 = [r for r in _select(self.rows, "kind=episode;device=orin-nano") if "fp16" not in r["model"]
                and "int8" not in r["model"]]
        with self.assertRaises(ValueError):
            P.fig_precision(fp32, "x", self.d / "p.pdf")

    def test_untagged_rows_never_reach_l1_l6(self):
        """Every L1-L6 entry (ledger PL1-PL7; not the L-44 shakedown entries) reads only phase=confirmatory
        rows. Untagged copies of the fixture's tagged rows, alone, leave it TBD with the D-046 reason; added
        to the fixture they change neither its output nor its run_ids, and no devpoint-v0 row reaches it."""
        P = self.paper
        untagged = [dict(r, run_id="x-" + r["run_id"],
                         notes=r["notes"].replace("phase=confirmatory", "phase=exploratory"))
                    for r in self.rows if "phase=confirmatory" in r["notes"]]
        self.assertGreater(len(untagged), 100)
        bets = [rid for rid, e in self.reg.items()      # stage entries filter by prereg.confirmatory instead
                if e["ledger"] in {f"PL{i}" for i in range(1, 8)} and e["wp"] != "L-44"
                and e["generator"].startswith("latmpc.analysis.paper:")]
        self.assertEqual(len(bets), 19)
        for rid in bets:
            e = self.reg[rid]
            ext = {"figure": "pdf", "table": "tex"}.get(e["kind"], "x")
            with self.assertRaisesRegex(ValueError, re.escape(P.NO_CONFIRMATORY)):
                self.call(rid, self.d / "u" / f"{rid}.{ext}", rows=untagged)
            alone = self.call(rid, self.d / "alone" / f"{rid}.{ext}")
            mixed = self.call(rid, self.d / "mixed" / f"{rid}.{ext}", rows=self.rows + untagged)
            self.assertEqual(mixed, alone, rid)
            ids = mixed[1] if e["kind"] == "number" else mixed
            self.assertFalse([i for i in ids if i.startswith(("x-", "dp-"))], rid)
            if e["kind"] != "number":
                self.assertEqual((self.d / "mixed" / f"{rid}.{ext}").read_bytes(),
                                 (self.d / "alone" / f"{rid}.{ext}").read_bytes(), rid)

    def test_model_family_and_precision(self):
        P = self.paper
        self.assertEqual(P.precision_of({"model": TRT.format("int8")}), "int8")
        self.assertEqual(P.precision_of({"model": "jepa_p2", "notes": "a; precision=FP16"}), "fp16")
        self.assertEqual(P.precision_of({"model": "jepa_p2-g1gpu-1a2b3c4d-ort"}), "fp32")
        self.assertEqual(P.model_family(TRT.format("fp16")), "jepa_p2")
        self.assertEqual(P.model_family("jepa_p2-g1gpu-1a2b3c4d-ort"), "jepa_p2")
        self.assertEqual(P.model_family("pred_phys"), "pred_phys")


@NEEDS_PAPER_AND_LEDGER                       # copy_paper copies the ledger too
class TestStaleOutputs(unittest.TestCase):
    """macros.tex includes generated/<id>.pdf or .tex whenever the file exists, so gen_results deletes an
    entry's previous outputs before its generator runs: an entry that turns TBD never renders an old file."""

    def test_a_tbd_entry_leaves_no_old_file(self):
        before = _sha(TRACKED_MANIFEST)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(r, notes=r["notes"].replace("phase=confirmatory", "phase=exploratory"))
                    for r in episode_rows()]                       # the sweep's rows, none confirmatory
            man = root / "fixture" / "manifest.csv"
            man.parent.mkdir()
            with open(man, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            paper = copy_paper(root / "tree", man)
            gen = paper / "generated"
            gen.mkdir(exist_ok=True)
            # tab_openloop needs eval rows and fig_plan_age the committed sim-cliff runs: both turn TBD here
            (gen / "tab_openloop.tex").write_text("% stale: an earlier run's table\n", encoding="utf-8")
            (gen / "fig_plan_age.pdf").write_bytes(b"%PDF-1.4 stale")
            res = _gen(paper, pin=False)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertRegex(res.stdout, r"(?m)^TBD\s+tab_openloop\s+.*no manifest rows match")
            self.assertRegex(res.stdout, r"(?m)^TBD\s+fig_plan_age\s")
            self.assertFalse((gen / "tab_openloop.tex").exists())
            self.assertFalse((gen / "fig_plan_age.pdf").exists())
            self.assertIn("\\defresult{tab_openloop}{\\tbd{tab_openloop}}{}", (gen / "results.tex").read_text())
        self.assertEqual(_sha(TRACKED_MANIFEST), before)


if __name__ == "__main__":
    unittest.main()
