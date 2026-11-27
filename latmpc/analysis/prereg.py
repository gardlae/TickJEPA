"""PREREG v1 scoring (L-26): the functions ``configs/PREREG.md`` names as "new", computing its rules.

    python3 -m latmpc.analysis.prereg --manifest manifest.csv --stage pilot   # G3: results/g3.{md,json}
    python3 -m latmpc.analysis.prereg --manifest manifest.csv --stage sweep   # results/prereg_scorecard.{md,json}
    python3 -m latmpc.analysis.prereg --manifest manifest.csv --escalation    # A4 pilot: results/g3_escalation.{md,json}
    python3 -m latmpc.analysis.prereg --manifest manifest.csv --esc2      # A5 pilot: results/g3_esc2.{md,json}

PREREG §3 names :func:`score_l1` ... :func:`score_l6`, :func:`lodo_paired`, :func:`share_at_cap`,
:func:`cost_model_check` and :func:`scorecard`; §1 defines the confirmatory rows (:func:`confirmatory`), §6
the paired leave-one-out threshold and amendment A2 the declared crash-timing check (:func:`a2_check`).
Every verdict is one of ``off M0``, ``M0 holds (kill)``, ``inconclusive``, ``not run (<reason>)`` or
``descriptive``; a bet whose rows are missing is reported as not run, never scored on exploratory rows.

Readings of PREREG that the text leaves open are marked ``[reading]`` here and repeated in every report
(:data:`READINGS`), so the critic and the user can overrule them:

* L1 is scored on one model, ``jepa_p2`` (LEDGER PL1: "with model and task fixed"; the shakedown LODO used
  one model family too). The same functions run on ``exact`` and are printed as a description.
* L1 pools the Fixed and Anytime policies of a unit: B, Lambda and m are the coordinates, the policy is not.
* A bet whose units are partly missing is scored on the units present and labelled ``partial``.
* L4 is scored per (unit, model): a unit passes when every model on it passes, and counts towards the kill
  when any model on it has a paired mean difference <= 0.
* A ``dirty=true`` row is not confirmatory (it cannot be reproduced from its commit).

Amendment A4 (L-27, escalation; ``configs/PREREG.md`` section 10) re-scores G3 with the same
rules on its own grids (:data:`ESC_GRIDS`): ``stage="escalation"`` (CLI ``--escalation``) maps each v1 pilot grid to
its ``esc_`` copy (:func:`stage_grids`); the v1 stages never read an A4 row, and A4 rows never enter a v1 stage. Two
keys gain the row's ``contention`` (L3's anytime pairs, L4's pairs, L2's configurations), a no-op on v1 rows (all
``contention=""``). L2 on the escalation stage needs REPLAY grids written from traces recorded later
(``tools/esc_replay_grids.py``) and frozen before any REPLAY episode; until their hashes are in
:data:`ESC_REPLAY_GRIDS`, L2 is reported as not run there.

Amendment A5 (L-27, in-between track) scores A4's grids at a lower lemniscate speed the same way: ``stage="esc2"`` (CLI
``--esc2``, ``results/g3_esc2.{md,json}``) maps each v1 pilot grid to its ``esc2_`` copy (:data:`ESC2_GRIDS`).

Pure numpy and the standard library at import time; L6 imports :mod:`latmpc.sweep` (and so torch) only when
precision rows exist. The CLI reads the manifest and never writes to it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from latmpc.analysis import crossover as xo
from latmpc.analysis import envelope as env
from latmpc.analysis import ranking as rk

# --------------------------------------------------------------------------- frozen grids (PREREG §7)

GRIDS = {   # config hash -> grid name; tests check this against PREREG.md's table
    "2ab5a893b535": "pilot_orin_gpu",
    "05ac91c84f77": "pilot_orin_cpu",
    "a1f3f690d205": "pilot_pi5",
    "f30955690e02": "pilot_cloud_live",
    "3cf04b0e08d5": "sweep_orin_gpu",
    "f84cf54ccc5e": "sweep_orin_gpu_15w",
    "a940c555db62": "sweep_orin_cpu",
    "8e3daa3a2965": "sweep_orin_precision",
    "cb78dd3df2f9": "sweep_pi5",
    "9d2cdaa8a36c": "sweep_cloud_live",
    "22508ea49b64": "replay_orin_nano",
    "a2c388ed7d54": "replay_orin_nano_cpu",
    "68153231c3e9": "replay_cloud_x86",
    "d2a5677ca4a3": "replay_rtx5080",
    "56e70163b3f2": "replay_lenovo_cpu",
    "ba0582d22625": "sweep_synth",
    "7bbd0b76a470": "pilot_l3_orin_gpu",
    "5f91e4b97cb1": "pilot_l3_cloud_live",
    "34ff5251d7a7": "sweep_l3_orin_gpu",
    "eabad597ac14": "sweep_l3_cloud_live",
}
GRID_JOBS = {   # PREREG §7 "Jobs"
    "pilot_orin_gpu": 60, "pilot_orin_cpu": 36, "pilot_pi5": 60, "pilot_cloud_live": 60, "sweep_orin_gpu": 250,
    "sweep_orin_gpu_15w": 250, "sweep_orin_cpu": 90, "sweep_orin_precision": 120, "sweep_pi5": 150,
    "sweep_cloud_live": 150, "replay_orin_nano": 720, "replay_orin_nano_cpu": 720, "replay_cloud_x86": 720,
    "replay_rtx5080": 720, "replay_lenovo_cpu": 720, "sweep_synth": 240, "pilot_l3_orin_gpu": 90,
    "pilot_l3_cloud_live": 90, "sweep_l3_orin_gpu": 225, "sweep_l3_cloud_live": 225,
}
L1_GRIDS = ("pilot_orin_gpu", "pilot_orin_cpu", "pilot_pi5", "pilot_cloud_live", "sweep_orin_gpu",
            "sweep_orin_gpu_15w", "sweep_orin_cpu", "sweep_pi5", "sweep_cloud_live")
L3_GRIDS = ("pilot_l3_orin_gpu", "pilot_l3_cloud_live", "sweep_l3_orin_gpu", "sweep_l3_cloud_live")
PRECISION_GRID = "sweep_orin_precision"
REPLAY_GRIDS = ("replay_orin_nano", "replay_orin_nano_cpu", "replay_cloud_x86", "replay_rtx5080",
                "replay_lenovo_cpu")
STAGES = ("pilot", "sweep")

# A4 (L-27, D-059 a; draft until posted): the escalation pilot grids. Tests check these against the hash table of
# configs/PREREG.md (section 10, A4). Each is the v1 pilot of the same name without "esc_".
ESC_GRIDS = {   # config hash -> grid name
    "bcc5ed7a7f68": "esc_pilot_orin_gpu",
    "94743bd8e34c": "esc_pilot_orin_cpu",
    "1048d4859b97": "esc_pilot_pi5",
    "b905edc2ca22": "esc_pilot_cloud_live",
    "2254fd89c1ca": "esc_pilot_l3_orin_gpu",
    "85a823ea0433": "esc_pilot_l3_cloud_live",
    "ca55bdd5d59e": "esc_replay_pi5",
    "2b059b194977": "esc_replay_cloud_x86",
    "844354352d28": "esc_replay_orin_nano",     # frozen 2026-11-22 by a dated A4 line, from the Orin's 15W-jc traces
}
ESC_GRID_JOBS = {
    "esc_pilot_orin_gpu": 120, "esc_pilot_orin_cpu": 72, "esc_pilot_pi5": 60, "esc_pilot_cloud_live": 60,
    "esc_pilot_l3_orin_gpu": 180, "esc_pilot_l3_cloud_live": 90, "esc_replay_pi5": 144, "esc_replay_cloud_x86": 144,
    "esc_replay_orin_nano": 288,
}
ESC_L1_GRIDS = ("esc_pilot_orin_gpu", "esc_pilot_orin_cpu", "esc_pilot_pi5", "esc_pilot_cloud_live")
ESC_L3_GRIDS = ("esc_pilot_l3_orin_gpu", "esc_pilot_l3_cloud_live")
# The escalation REPLAY grids (esc_replay_<unit>.yaml) are written by tools/esc_replay_grids.py from traces recorded
# under A4 and frozen, with their hashes added to ESC_GRIDS / ESC_GRID_JOBS and named here, before any REPLAY
# episode. Frozen with A4 (2026-11-22): the Pi and the cloud, from traces that existed before the freeze; the Orin's
# Orin GPU unit's followed from its 15W-jc traces (with and without vit30), frozen by a dated A4 line (2026-11-22);
# the Orin CPU unit has no A4 traces, so L2 is not run there.
ESC_REPLAY_GRIDS: tuple = ("esc_replay_pi5", "esc_replay_cloud_x86", "esc_replay_orin_nano")
ESC_L2_LIVE_MODE = {"orin-nano": "15W-jc", "orin-nano-cpu": "15W-jc"}   # A4: the Orin flies at 15W-jc (mode 0)
ESCALATION = "escalation"
_ESC_OF = {name[len("esc_"):]: name for name in ESC_GRID_JOBS}        # v1 pilot name -> its A4 copy

# A5 (L-27, in-between track): A4's grids with only the lemniscate speed lowered, the speed chosen by a rule declared before
# any calibration episode (configs/PREREG.md section 10, A5). Each esc2_ grid is its esc_ grid with only the name, the
# speed and the header comment changed (tested); the stage runs A4's rules and readings on them.
ESC2_GRIDS = {   # config hash -> grid name (A5 at 3.0 m/s, frozen 2026-11-22)
    "1a678f39dd29": "esc2_pilot_orin_gpu",
    "af5de963c957": "esc2_pilot_orin_cpu",
    "a9e21d5e6d3a": "esc2_pilot_pi5",
    "919fc20f8f86": "esc2_pilot_cloud_live",
    "e6f40d9544bd": "esc2_pilot_l3_orin_gpu",
    "3b4d8b3d65a2": "esc2_pilot_l3_cloud_live",
    "25ab8c092422": "esc2_replay_pi5",
    "ca218eab74c1": "esc2_replay_cloud_x86",
    "97dc77bb2dde": "esc2_replay_orin_nano",
}
ESC2_GRID_JOBS = {"esc2_" + g[len("esc_"):]: n for g, n in ESC_GRID_JOBS.items()}
ESC2_REPLAY_GRIDS = tuple("esc2_" + g[len("esc_"):] for g in ESC_REPLAY_GRIDS)
ESC2 = "esc2"
ESC_STAGES = (ESCALATION, ESC2)       # stages scored on A4-shaped grids: same tables, their own prefix
ALL_STAGES = STAGES + ESC_STAGES
_STAGE_PREFIX = {ESCALATION: "esc_", ESC2: "esc2_"}


def _replay_grids_of(stage: str) -> tuple:
    return {ESCALATION: ESC_REPLAY_GRIDS, ESC2: ESC2_REPLAY_GRIDS}.get(stage, REPLAY_GRIDS)

LIVE_UNITS = ("orin-nano", "orin-nano-cpu", "pi5", "cloud-x86")           # PREREG §1
BOARD = {"orin-nano": "orin", "orin-nano-cpu": "orin", "pi5": "pi5", "cloud-x86": "cloud",
         "rtx5080": "lenovo", "lenovo-cpu": "lenovo"}
L2_UNITS = ("orin-nano", "orin-nano-cpu", "cloud-x86")                      # + pi5 by amendment
ESC_L2_UNITS = L2_UNITS + ("pi5",)   # A4 (section 10): esc_replay_pi5 is frozen with A4, so the Pi is an L2 unit there
# A5 (section 10), declared before any A5 row: L2's units are those with A4 traces; orin-nano-cpu has none (A4 recorded
# none), so it is not an L2 unit on the in-between stage rather than a permanent gap.
ESC2_L2_UNITS = tuple(u for u in ESC_L2_UNITS if u != "orin-nano-cpu")
# [reading] The REPLAY traces of the Orin units are MAXN_SUPER-jc traces, so L2 matches them to the LIVE rows
# of that mode only (the 15W-jc LIVE rows have no trace); the cloud's REPLAY mode label (omp1) differs from
# its LIVE label (ctrl1) for the same configuration, so the cloud matches on the unit alone.
L2_LIVE_MODE = {"orin-nano": "MAXN_SUPER-jc", "orin-nano-cpu": "MAXN_SUPER-jc"}
L3_UNITS = ("orin-nano", "cloud-x86")
PRIMARY_MODEL = "jepa_p2"                                                   # D-036
DESCRIPTION_MODELS = ("exact",)
FIXED = "fixed/shift"
ANYTIME = "anytime/shift"
CLOCKS_L2 = ("REPLAY", "CONSTANT", "QUANTILE")

# PREREG thresholds ([assume] in PREREG §9; copied, not chosen here)
LODO_BIAS = math.log(1.25)
LODO_SPREAD = 1.5
PARTIAL_R2_KILL = 0.10
CAP_SHARE_FLAG = 0.25
VIF_FLAG = 10.0
L2_RHO = 0.9
L2_MARGIN = 0.10
L4_GAP_SHARE = 0.5
L4_FIXED_S = 256
L4_TIE_M = 1e-3            # display only: |paired mean difference| below 1 mm is reported as a tie
COST_MODEL_FLAG = 0.20
N_BOOT = 2000
BOOT_SEED = 0
DT_TICK_S = 0.01            # one control tick (A2: compare t_fail_s with 0.01 x tick)

OFF, KILL, INCONC, DESC = "off M0", "M0 holds (kill)", "inconclusive", "descriptive"

READINGS = [
    "L1 is scored on jepa_p2 only (LEDGER PL1: with model and task fixed); exact is printed as a description.",
    "L1 pools a unit's Fixed and Anytime policies (B, Lambda, m are the coordinates).",
    "A bet with missing units is scored on the units present and labelled partial.",
    "L4 is scored per (unit, model); a unit passes when all its models pass and counts towards the kill "
    "when any of its models has a paired mean difference <= 0.",
    "L2 matches the Orin units' REPLAY rows to their MAXN_SUPER-jc LIVE rows only; the cloud matches by unit.",
    "A dirty=true row is not confirmatory.",
]


ESC_READINGS = [
    "A4 (escalation): each bet runs its v1 rule on the esc_ copies of the v1 pilot grids; the Orin's contention "
    "cells (none, vit30; the CPU-only units have none only) are pooled in L1 (Lambda and m carry them) and in L3's "
    "B curves, and kept apart in the pairs of L3's anytime secondary and L4, in L2's configurations "
    "(model x S x contention) and in L5's groups.",
    "A4: L2 matches the Orin units' REPLAY rows to their 15W-jc LIVE rows; L2 is not run until the escalation "
    "REPLAY grids are frozen from traces.",
]
ESC2_READINGS = [
    "A5 (in-between track): the readings above apply to the esc2_ copies of A4's grids, which differ from them only in the "
    "lemniscate speed (and so in run keys and config hashes); the REPLAY grids replay A4's traces.",
    "A5: L2's units are the units with A4 traces (orin-nano, cloud-x86, pi5); orin-nano-cpu has none and is not an "
    "L2 unit on this stage (declared before any A5 row).",
]


def not_run(reason: str) -> str:
    return f"not run ({reason})"


# --------------------------------------------------------------------------- rows

def notes_of(r: Mapping) -> dict:
    """``key=value`` pairs of a row's notes (``; `` separated; values may hold commas)."""
    out = {}
    for part in (r.get("notes") or "").split("; "):
        k, sep, v = part.partition("=")
        if sep:
            out[k.strip()] = v.strip()
    return out


def grid_of(r: Mapping) -> str | None:
    h = notes_of(r).get("sweep_grid", "")
    return GRIDS.get(h) or ESC_GRIDS.get(h) or ESC2_GRIDS.get(h)   # disjoint hashes; a stage wants its own names


def read_manifest(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def stage_grids(stage: str, grids: Sequence[str]) -> tuple:
    """The grids of ``grids`` (v1 names) a stage scores: pilot grids, all, or the esc_ (A4) or esc2_ (A5) copies of
    the pilots."""
    if stage not in ALL_STAGES:
        raise ValueError(f"stage must be one of {ALL_STAGES}")
    if stage in ESC_STAGES:
        return tuple(_STAGE_PREFIX[stage] + g for g in grids if g in _ESC_OF)
    return tuple(g for g in grids if stage == "sweep" or g.startswith("pilot_"))


_DEFAULT = object()
#: A5 draft (D-064): when set to a number, ``confirmatory`` excludes LIVE rows whose plant ran below it
#: (:func:`latmpc.analysis.plant_rt.plant_rt_of`). None = the frozen v1 rule (no plant check), the default.
PLANT_RT_RULE: float | None = None


def confirmatory(raw: Sequence[Mapping], grids: Sequence[str], plant_rt_min=_DEFAULT) -> tuple[list[dict], list[dict]]:
    """PREREG §1: ``kind=episode`` rows tagged ``prereg=v1`` whose ``sweep_grid=`` is one of ``grids``
    (frozen hashes, §7), from a clean tree. -> ``(rows, excluded)``; ``excluded`` lists only rows that
    carry ``prereg=v1`` and a frozen hash of ``grids`` but fail another check (``{"run_id", "reason"}``).

    The device protocol of §5 (clocks before and after, governor, threads) is recorded in the runs' status
    logs, not in the rows; this function cannot check it and the reports say so.

    ``plant_rt_min`` (A5 draft): a LIVE row whose plant did not keep real time (realised rate below the bound,
    or unknown) is excluded with the reason ``plant_rt=...``; default :data:`PLANT_RT_RULE` (None: no check).

    First row per key (D-068, 2026-11-26): of several rows with the same ``sweep_grid`` and ``sweep_key`` only the
    first in manifest order (the manifest is append-only, so the first recorded) is confirmatory; the later ones
    (a re-fly, e.g. ``latmpc.sweep --plant-rt-min``) are excluded with the reason ``re-fly ...``. The check runs
    after the plant-rate rule, so with ``plant_rt_min`` the first *real-time* row of a key is the one kept: the
    re-fly rows enter only that declared sensitivity, never the pre-registered verdict.
    """
    from latmpc.analysis.plant_rt import plant_rt_of
    rt_min = PLANT_RT_RULE if plant_rt_min is _DEFAULT else plant_rt_min
    keep, excl = [], []
    want = set(grids)
    seen: set[tuple[str, str]] = set()          # (sweep_grid, sweep_key) already kept: first row per key
    for r in raw:
        if r.get("kind") != "episode" or "prereg=v1" not in (r.get("notes") or ""):
            continue
        g = grid_of(r)
        if g not in want:
            continue
        if (r.get("dirty") or "").strip().lower() == "true":
            excl.append({"run_id": r.get("run_id", ""), "reason": "dirty=true"})
            continue
        if rt_min is not None and r.get("clock") == "LIVE":
            rt = plant_rt_of(r)
            if rt is None:
                excl.append({"run_id": r.get("run_id", ""), "reason": f"plant_rt unknown (A5 needs >= {rt_min})"})
                continue
            if not (rt >= rt_min):           # also a NaN rate
                excl.append({"run_id": r.get("run_id", ""), "reason": f"plant_rt={rt:.3f} < {rt_min} (A5: plant slower than real time)"})
                continue
        n = notes_of(r)
        key = (n.get("sweep_grid", ""), n.get("sweep_key", ""))
        if key[1]:
            if key in seen:
                excl.append({"run_id": r.get("run_id", ""),
                             "reason": f"re-fly of sweep_key={key[1]} (D-068: the first row of a key is the confirmatory one)"})
                continue
            seen.add(key)
        keep.append(dict(r))
    return keep, excl


def pair_key(r: Mapping) -> tuple:
    """The pairing key of §6: (ref, seed)."""
    return (r.get("ref_id", ""), str(r.get("seed", "")))


def _is_a1(r: Mapping) -> bool:
    return notes_of(r).get("plant") == "table1"


def _fa(rows: Sequence[Mapping], trace_base=None):
    """Failure-aware EpisodeRows of raw rows (L-53), plus ``{run_id: raw}``."""
    ers, skipped = env.failure_aware_rows(list(rows), trace_base=trace_base)
    return ers, skipped, {r.get("run_id", ""): r for r in rows}


# --------------------------------------------------------------------------- A2 declared check

def a2_check(raw: Sequence[Mapping]) -> dict:
    """Amendment A2's declared check on every row with ``planner_nonfinite_tick``: per (unit, model), (i)
    crash before the blow-up, (ii) blow-up before the crash, (iii) no crash. Only (ii) and (iii) depend on
    stopping the replanning. ``sensitivity_needed`` is True when any (ii) or (iii) row exists."""
    counts: dict = {}
    flagged = []
    for r in raw:
        n = notes_of(r)
        if "planner_nonfinite_tick" not in n:
            continue
        tick = float(n["planner_nonfinite_tick"])
        crashed = n.get("crashed") == "1"
        t_fail = env._f(n.get("t_fail_s"))
        if crashed and t_fail is not None and t_fail < DT_TICK_S * tick:
            cat = "i"
        elif crashed:
            cat = "ii"
        else:
            cat = "iii"
        key = f"{r.get('device', '')}/{r.get('model', '')}"
        counts.setdefault(key, {"i": 0, "ii": 0, "iii": 0})[cat] += 1
        if cat != "i":
            flagged.append(r.get("run_id", ""))
    return {"counts": counts, "flagged_run_ids": flagged, "sensitivity_needed": bool(flagged)}


def a2_counted_crashed(raw: Sequence[Mapping]) -> list[dict]:
    """Copies of ``raw`` in which every A2 row of category (ii) or (iii) counts as crashed (5 m)."""
    flagged = set(a2_check(raw)["flagged_run_ids"])
    out = []
    for r in raw:
        r = dict(r)
        if r.get("run_id") in flagged:
            notes = r.get("notes") or ""
            if "crashed=" in notes:
                notes = re.sub(r"crashed=\d", "crashed=1", notes)
            else:
                notes = (notes + "; " if notes else "") + "crashed=1"
            r["notes"] = notes + "; a2_counted_crashed=1"
        out.append(r)
    return out


# --------------------------------------------------------------------------- §6 paired held-out test

def _boot_ci(clusters: Sequence[np.ndarray], n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    k = len(clusters)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, k, size=k)
        vals[b] = float(np.concatenate([clusters[i] for i in idx]).mean())
    lo, hi = np.quantile(vals, [0.025, 0.975], method="inverted_cdf")
    return float(lo), float(hi)


def heldout_paired(train: Sequence, test: Sequence, key_of: Callable, features="base",
                   n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Steps 1-4 of PREREG §6 for one held-out set: fit on ``train`` (failure-aware EpisodeRows), predict
    ``test``, subtract the training rows' mean in-sample residual at the same (ref, seed), and test the
    bias CI against +-log 1.25 and the RMS against 1.5 sigma_pair. ``passes`` is None when it cannot be
    computed (the note says why)."""
    res = {"n_train": len(train), "n_test": len(test), "n_used": 0, "n_left_out": 0, "n_pairs": 0,
           "bias": None, "ci": None, "rms": None, "sigma_pair": None, "bias_ok": None, "spread_ok": None,
           "passes": None, "unpaired_bias": None, "unpaired_rms": None, "note": ""}
    if not test:
        res["note"] = "no held-out rows"
        return res
    try:
        f = env.fit(train, features, target=env.FA_TARGET)
    except env.EnvelopeError as e:
        res["note"] = f"training fit failed: {e}"
        return res
    e_tr = np.log([r.y for r in train]) - env.predict(f, train)
    by_key: dict = {}
    for r, e in zip(train, e_tr):
        by_key.setdefault(key_of(r), []).append(float(e))
    delta = {k: float(np.mean(v)) for k, v in by_key.items()}
    paired_tr = np.array([e - delta[key_of(r)] for r, e in zip(train, e_tr)])
    sigma = float(np.sqrt(np.mean(paired_tr ** 2))) if len(paired_tr) else float("nan")
    e_te = np.log([r.y for r in test]) - env.predict(f, test)
    res["unpaired_bias"] = float(e_te.mean())
    res["unpaired_rms"] = float(np.sqrt(np.mean(e_te ** 2)))
    clusters: dict = {}
    for r, e in zip(test, e_te):
        k = key_of(r)
        if k not in delta:
            res["n_left_out"] += 1
            continue
        clusters.setdefault(k, []).append(float(e) - delta[k])
    used = np.concatenate([np.array(v) for v in clusters.values()]) if clusters else np.zeros(0)
    res.update(n_used=int(len(used)), n_pairs=len(clusters), sigma_pair=sigma)
    if len(clusters) < 2:
        res["note"] = (f"{len(clusters)} (ref, seed) pair(s) shared with the training rows: "
                       "needs 2 for a bootstrap CI")
        return res
    b, rms = float(used.mean()), float(np.sqrt(np.mean(used ** 2)))
    lo, hi = _boot_ci([np.array(clusters[k]) for k in sorted(clusters)], n_boot, seed)
    bias_ok = (-LODO_BIAS <= lo) and (hi <= LODO_BIAS)
    spread_ok = bool(sigma == sigma and rms <= LODO_SPREAD * sigma)
    res.update(bias=b, ci=[lo, hi], rms=rms, bias_ok=bias_ok, spread_ok=spread_ok,
               passes=bool(bias_ok and spread_ok))
    return res


def group_of(group: str, precision_of: Mapping | None = None) -> Callable:
    if group == "unit":
        return lambda r: r.device
    if group == "board":
        return lambda r: BOARD.get(r.device, r.device)
    if group == "precision":
        if precision_of is None:
            raise ValueError("group='precision' needs precision_of {run_id: label}")
        return lambda r: precision_of.get(r.run_id, "torch-fp32")
    raise ValueError(f"unknown group {group!r}")


def lodo_paired(rows: Sequence, group: str, *, ref_of: Mapping, features="base",
                precision_of: Mapping | None = None, train_groups: Sequence[str] | None = None,
                n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """PREREG §6 for ``group`` in {board, unit, precision}: for each held-out group g, fit on the other
    groups' rows (only ``train_groups`` when given; those groups are then not held out) and run
    :func:`heldout_paired`. ``ref_of`` maps run_id -> ref_id (the pairing key is (ref, seed))."""
    gof = group_of(group, precision_of)
    key_of = lambda r: (ref_of.get(r.run_id, ""), str(r.seed))  # noqa: E731
    groups = sorted({gof(r) for r in rows})
    held = [g for g in groups if train_groups is None or g not in train_groups]
    out = {"group": group, "groups": groups, "results": {}}
    for g in held:
        test = [r for r in rows if gof(r) == g]
        train = [r for r in rows if gof(r) != g and (train_groups is None or gof(r) in train_groups)]
        out["results"][g] = heldout_paired(train, test, key_of, features, n_boot, seed)
    return out


def share_at_cap(rows: Sequence, penalty: float = env.FAILURE_PENALTY_M, key: Callable | None = None) -> dict:
    """Share of failure-aware rows at the 5 m cap, per unit (or per ``key(row)``, e.g. unit/model) and per
    cell; a group above 25 % is flagged failure-dominated "in every bet that uses it" (PREREG §2)."""
    key = key or (lambda r: r.device)
    def tally(rs):
        n = len(rs)
        k = sum(1 for r in rs if r.y >= penalty - 1e-9)
        return {"n": n, "n_at_cap": k, "share": k / n if n else None}
    units: dict = {}
    cells: dict = {}
    for r in rows:
        units.setdefault(key(r), []).append(r)
        cells.setdefault(r.cell, []).append(r)
    by_unit = {u: tally(v) for u, v in sorted(units.items())}
    for t in by_unit.values():
        t["failure_dominated"] = bool(t["share"] is not None and t["share"] > CAP_SHARE_FLAG)
    return {"by_unit": by_unit,
            "by_cell": [{"cell": "/".join(map(str, k)), **tally(v)} for k, v in
                        sorted(cells.items(), key=lambda kv: tuple(map(str, kv[0])))],
            "failure_dominated": sorted(u for u, t in by_unit.items() if t["failure_dominated"])}


# --------------------------------------------------------------------------- L1

def _l1_rows(raw: Sequence[Mapping], stage: str, model: str) -> list[dict]:
    rows, _ = confirmatory(raw, stage_grids(stage, L1_GRIDS))
    return [r for r in rows if r.get("device") in LIVE_UNITS and r.get("clock") == "LIVE"
            and r.get("model") == model and not _is_a1(r)]


def _l1_verdict(lb: dict, lu: dict, dv: dict, units: Sequence[str]) -> tuple[str, str]:
    boards = lb["results"]
    unit_res = lu["results"]
    pr2 = dv.get("partial_r2_device") if dv else None
    failed_boards = [b for b, v in boards.items() if v["passes"] is False]
    if pr2 is not None and pr2 == pr2 and pr2 >= PARTIAL_R2_KILL:
        return KILL, f"partial R^2 of device = {pr2:.3f} >= {PARTIAL_R2_KILL} (kill checked first)"
    if failed_boards:
        return KILL, "held-out board(s) fail the paired LODO: " + ", ".join(failed_boards)
    n_units = len(units)
    n_pass = sum(1 for v in unit_res.values() if v["passes"] is True)
    undecided = [b for b, v in boards.items() if v["passes"] is None]
    if undecided:
        return INCONC, "paired LODO not computable: " + "; ".join(
            f"{b} ({boards[b].get('note', '')})" for b in undecided)
    if pr2 is None or pr2 != pr2:
        return INCONC, "partial R^2 of device not computable: the kill cannot be ruled out"
    if n_pass >= n_units - 1:
        return OFF, f"every board passes; {n_pass} of {n_units} units pass (needs {n_units - 1})"
    return INCONC, f"every board passes but only {n_pass} of {n_units} units pass, partial R^2 < {PARTIAL_R2_KILL}"


def _l1_core(raw: Sequence[Mapping], features="base", n_boot=N_BOOT, seed=BOOT_SEED, trace_base=None) -> dict:
    ers, skipped, by_id = _fa(raw, trace_base)
    ref_of = {k: v.get("ref_id", "") for k, v in by_id.items()}
    units = sorted({r.device for r in ers})
    boards = sorted({BOARD.get(u, u) for u in units})
    out = {"n_rows": len(ers), "skipped": skipped, "units": units, "boards": boards,
           "run_ids": sorted(r.run_id for r in ers)}
    if len(boards) < 2:
        out["verdict"] = not_run(f"{len(boards)} board(s) with confirmatory rows; LODO needs 2")
        return out
    try:
        dv = env.device_variance(ers, features)
    except env.EnvelopeError as e:
        dv = {"note": str(e)}
    lb = lodo_paired(ers, "board", ref_of=ref_of, features=features, n_boot=n_boot, seed=seed)
    lu = lodo_paired(ers, "unit", ref_of=ref_of, features=features, n_boot=n_boot, seed=seed)
    v, why = _l1_verdict(lb, lu, dv, units)
    out.update(verdict=v, why=why, device_variance=dv, lodo_board=lb, lodo_unit=lu)
    return out


def score_l1(raw: Sequence[Mapping], stage: str = "sweep", features="base", n_boot: int = N_BOOT,
             seed: int = BOOT_SEED, trace_base=None) -> dict:
    """Bet L1 (collapse + transfer), PREREG §3 and §6, on ``jepa_p2`` (see :data:`READINGS`)."""
    rows = _l1_rows(raw, stage, PRIMARY_MODEL)
    rep = {"bet": "L1", "m0": "M0.1", "model": PRIMARY_MODEL, "features": features}
    core = _l1_core(rows, features, n_boot, seed, trace_base)
    rep.update(core)
    missing = [u for u in LIVE_UNITS if u not in core["units"]]
    rep["missing_units"] = missing
    if missing and not rep["verdict"].startswith("not run"):
        rep["partial"] = f"{', '.join(missing)}: no confirmatory rows (not run)"
    ers, _, _ = _fa(rows, trace_base)
    if ers:
        desc: dict = {}
        for feats in ("base", "interaction"):
            try:
                f = env.fit(ers, feats, target=env.FA_TARGET)
                desc[feats] = {"fit": f.as_dict(), "vif": env.vif(ers, feats),
                               "leave_one_regressor_out": env.leave_one_regressor_out(ers, feats)}
            except env.EnvelopeError as e:
                desc[feats] = {"note": str(e)}
        vif_b = desc.get("base", {}).get("vif") or {}
        desc["no_single_coefficient"] = bool(any(vif_b.get(k, 0) > VIF_FLAG
                                                 for k in ("log_lambda", "m") if vif_b.get(k) == vif_b.get(k)))
        desc["unpaired_lodo_unit"] = env.leave_one_device_out(ers, features)
        import dataclasses as _dc
        desc["unpaired_lodo_board"] = env.leave_one_device_out(
            [_dc.replace(r, device=BOARD.get(r.device, r.device)) for r in ers], features)
        surv = env.survivors(ers)
        try:
            desc["survivor_fit"] = env.fit(surv, features, target=env.FA_TARGET).as_dict()
        except env.EnvelopeError as e:
            desc["survivor_fit"] = {"note": str(e)}
        desc["share_at_cap"] = share_at_cap(ers)
        desc["crash_table"] = env.crash_table(rows, trace_base=trace_base)
        rep["description"] = desc
        rep["failure_dominated"] = desc["share_at_cap"]["failure_dominated"]
    rep["other_models"] = {m: _strip(_l1_core(_l1_rows(raw, stage, m), features, n_boot, seed, trace_base))
                           for m in DESCRIPTION_MODELS}
    a2 = a2_check(rows)
    rep["a2"] = a2
    if a2["sensitivity_needed"]:
        rep["a2_sensitivity"] = _strip(_l1_core(a2_counted_crashed(rows), features, n_boot, seed, trace_base))
    return rep


def _strip(core: dict) -> dict:
    return {k: v for k, v in core.items() if k not in ("skipped",)}


# --------------------------------------------------------------------------- L2

def _replay_unit(device: str) -> str:
    return device[len("replay-of-"):] if device.startswith("replay-of-") else device


def score_l2(raw: Sequence[Mapping], stage: str = "sweep", trace_base=None) -> dict:
    """Bet L2 (tail, not the mean): within-unit Spearman of REPLAY / CONSTANT / QUANTILE against LIVE on
    configurations model x S (seed-and-ref means over keys present under both clocks), averaged over units;
    failure-aware RMSE only. Pooled rho is the sensitivity."""
    rep = {"bet": "L2", "m0": "M0.2"}
    esc = stage in ESC_STAGES
    live_mode = ESC_L2_LIVE_MODE if esc else L2_LIVE_MODE
    # A4: "the Pi enters L2 only on the escalation stage"; A5: the units with A4 traces (no orin-nano-cpu)
    units = ESC2_L2_UNITS if stage == ESC2 else ESC_L2_UNITS if esc else L2_UNITS
    replay_grids = _replay_grids_of(stage)
    live, _ = confirmatory(raw, stage_grids(stage, L1_GRIDS))
    live = [r for r in live if r.get("device") in units and r.get("clock") == "LIVE"
            and r.get("policy") == FIXED and not _is_a1(r)
            and (live_mode.get(r["device"]) in (None, r.get("device_mode")))]
    # The REPLAY grids are not split into pilot and sweep: at G3 the pilot LIVE keys select the matching
    # REPLAY rows (PREREG §3 "Pilot (G3) scoring", §8 pilot-phase cloud rows).
    prox, _ = confirmatory(raw, replay_grids)
    prox = [r for r in prox if _replay_unit(r.get("device", "")) in units and r.get("clock") in CLOCKS_L2]
    if not prox:
        rep["verdict"] = not_run(
            "no escalation REPLAY grid is frozen yet (A4: written from traces by tools/esc_replay_grids.py, frozen "
            "before any REPLAY episode)" if esc and not replay_grids
            else "no confirmatory REPLAY/CONSTANT/QUANTILE rows of a LIVE unit")
        rep["n_live"] = len(live)
        return rep
    ers, _, by_id = _fa(live + prox, trace_base)

    def key(r):   # A4: contention is part of the configuration (all "" on v1 rows: a no-op there)
        raw_r = by_id[r.run_id]
        S = int(round(float(raw_r.get("S") or 0)))
        unit = _replay_unit(r.device)
        return unit, r.model, S, raw_r.get("contention", "") or "", raw_r.get("ref_id", ""), str(r.seed)

    by_clock: dict = {}
    for r in ers:
        by_clock.setdefault(r.clock, {})[key(r)] = r.y
    L = by_clock.get("LIVE", {})
    per_unit: dict = {}
    pooled: dict = {}
    for unit in units:
        per_unit[unit] = {}
        for clk in CLOCKS_L2:
            P = by_clock.get(clk, {})
            shared = [k for k in L if k[0] == unit and k in P]
            conf: dict = {}
            for k in shared:
                conf.setdefault((k[1], k[2], k[3]), {"live": [], "proxy": []})
                conf[(k[1], k[2], k[3])]["live"].append(L[k])
                conf[(k[1], k[2], k[3])]["proxy"].append(P[k])
            cfgs = sorted(conf)
            lv = [float(np.mean(conf[c]["live"])) for c in cfgs]
            pv = [float(np.mean(conf[c]["proxy"])) for c in cfgs]
            rho = rk.spearman(lv, pv) if len(cfgs) >= 2 else float("nan")
            per_unit[unit][clk] = {"n_configs": len(cfgs), "n_keys": len(shared), "spearman": rho,
                                   "mmrv": rk.mmrv(lv, pv) if cfgs else None,
                                   "configs": [{"model": c[0], "S": c[1], **({"contention": c[2]} if c[2] else {}),
                                                "live": a, "proxy": b} for c, a, b in zip(cfgs, lv, pv)]}
            for c, a, b in zip(cfgs, lv, pv):
                pooled.setdefault(clk, []).append((a, b))
    rho_bar = {}
    for clk in CLOCKS_L2:
        vals = [per_unit[u][clk]["spearman"] for u in units
                if per_unit[u].get(clk) and per_unit[u][clk]["spearman"] == per_unit[u][clk]["spearman"]]
        rho_bar[clk] = {"mean": float(np.mean(vals)) if vals else None, "n_units": len(vals)}
    rep.update(per_unit=per_unit, rho_bar=rho_bar,
               pooled={clk: rk.spearman([a for a, _ in v], [b for _, b in v]) if len(v) >= 2 else None
                       for clk, v in pooled.items()})
    c, rp = rho_bar["CONSTANT"]["mean"], rho_bar["REPLAY"]["mean"]
    if c is None:
        rep["verdict"] = not_run("no unit has two CONSTANT configurations shared with LIVE")
    elif c >= L2_RHO:
        rep["verdict"], rep["why"] = KILL, f"mean rho(CONSTANT) = {c:.3f} >= {L2_RHO}"
    elif rp is not None and rp - c >= L2_MARGIN:
        rep["verdict"], rep["why"] = OFF, f"mean rho(CONSTANT) = {c:.3f} < {L2_RHO} and REPLAY - CONSTANT = {rp - c:.3f}"
    else:
        rep["verdict"], rep["why"] = INCONC, (f"mean rho(CONSTANT) = {c:.3f}, REPLAY = "
                                              f"{'n/a' if rp is None else f'{rp:.3f}'}")
    missing = [u for u in units if not any(per_unit[u][k]["n_configs"] for k in CLOCKS_L2)]
    if missing:
        rep["partial"] = f"{', '.join(missing)}: no matched REPLAY rows"
    live_ers = [r for r in ers if r.clock == "LIVE"]
    sc = share_at_cap(live_ers, key=lambda r: f"{r.device}/{r.model}")
    rep["share_at_cap"], rep["failure_dominated"] = sc["by_unit"], sc["failure_dominated"]
    rep["latency_regression"] = rk.latency_regression(live_ers, by_id, clock="LIVE")
    rep["run_ids"] = sorted(r.run_id for r in ers)
    return rep


# --------------------------------------------------------------------------- L3

def _l3_unit(rows: Sequence[Mapping], unit: str, n_boot: int, seed: int) -> dict:
    rep = xo.analyse(rows, target=env.FA_TARGET, jepa=PRIMARY_MODEL, reference="nominal", device=unit,
                     clock="LIVE", policy=FIXED, n_boot=n_boot, seed=seed)
    res = rep.get("result") or {}
    status = res.get("status")
    Bs = res.get("B") or []
    ci = xo.bstar_ci(rep)
    out = {"status": status, "bstar": xo.bstar_value(rep), "ci": list(ci) if ci else None,
           "shared_B": [min(Bs), max(Bs)] if Bs else None, "n_rows": rep.get("n_rows"),
           "curves": rep.get("curves"), "notes": rep.get("notes"),
           "ci_detail": rep.get("ci")}
    if status == "no_crossover":
        out["verdict"] = KILL
    elif (status == "crossover" and ci and ci[0] is not None and ci[1] is not None and Bs
          and min(Bs) <= ci[0] and ci[1] <= max(Bs)):
        out["verdict"] = OFF
    else:
        out["verdict"] = INCONC
    return out


def _anytime_pairs(rows: Sequence[Mapping], unit: str, n_boot: int, seed: int) -> dict:
    """Pre-declared secondary (A1): paired (plant, ref) difference in failure-aware RMSE, jepa_p2 minus
    nominal, in the anytime1024 cells, with each model's realised B."""
    ers, _, by_id = _fa([r for r in rows if r.get("device") == unit and r.get("policy") == ANYTIME])
    by = {}
    for r in ers:
        raw_r = by_id[r.run_id]
        by.setdefault(r.model, {})[(raw_r.get("device_mode", ""), raw_r.get("contention", "") or "",
                                    raw_r.get("ref_id", ""), str(r.seed))] = r
    j, n = by.get(PRIMARY_MODEL, {}), by.get("nominal", {})
    keys = sorted(set(j) & set(n))
    if len(keys) < 2:
        return {"n_pairs": len(keys), "note": "fewer than 2 paired anytime episodes"}
    d = np.array([j[k].y - n[k].y for k in keys])
    lo, hi = _boot_ci([np.array([x]) for x in d], n_boot, seed)
    return {"n_pairs": len(keys), "mean_diff_m": float(d.mean()), "ci": [lo, hi],
            "B_jepa": float(np.mean([j[k].B for k in keys])), "B_nominal": float(np.mean([n[k].B for k in keys]))}


def _l3_core(rows: Sequence[Mapping], n_boot: int, seed: int) -> dict:
    units = {}
    for u in L3_UNITS:
        ru = [r for r in rows if r.get("device") == u]
        if not ru:
            units[u] = {"verdict": not_run("no confirmatory A1 rows")}
            continue
        units[u] = _l3_unit(ru, u, n_boot, seed)
        oracle = [r for r in ru if r.get("model") == "exact" and r.get("policy") == FIXED]
        if oracle:
            o_ers, _, _ = _fa(oracle)
            units[u]["oracle_curve"] = {str(b): float(np.mean(xo._ys(v)))
                                        for b, v in xo.curves(o_ers).get("exact", {}).items()}
        units[u]["anytime_secondary"] = _anytime_pairs(ru, u, n_boot, seed)
    present = {u: v for u, v in units.items() if not v["verdict"].startswith("not run")}
    vs = [v["verdict"] for v in present.values()]
    if not present:
        verdict = not_run("no confirmatory A1 rows on any unit")
    elif all(v == KILL for v in vs):
        verdict = KILL
    elif any(v == OFF for v in vs) and not any(v == KILL for v in vs):
        verdict = OFF
    else:
        verdict = INCONC
    return {"units": units, "verdict": verdict}


def score_l3(raw: Sequence[Mapping], stage: str = "sweep", n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Bet L3 (model-compute crossover) on the A1 randomised-plant grids, per unit, failure-aware target,
    Fixed-S policies, jepa_p2 against nominal (PREREG §3, "L3 as frozen")."""
    l3_grids = stage_grids(stage, L3_GRIDS)
    rows, _ = confirmatory(raw, l3_grids)
    rows = [r for r in rows if r.get("clock") == "LIVE"]
    for r in rows:   # PREREG: score_l3 asserts plant=table1 and an A1 sweep_grid on every row it reads (A4: its copy)
        if not _is_a1(r) or grid_of(r) not in l3_grids:
            raise AssertionError(f"{r.get('run_id')}: an L3 row needs plant=table1 and an A1 sweep_grid")
    rep = {"bet": "L3", "m0": "M0.4", "n_rows": len(rows), "run_ids": sorted(r["run_id"] for r in rows)}
    l3_ers, _, _ = _fa(rows)
    sc = share_at_cap(l3_ers, key=lambda r: f"{r.device}/{r.model}")
    rep["share_at_cap"], rep["failure_dominated"] = sc["by_unit"], sc["failure_dominated"]
    rep.update(_l3_core(rows, n_boot, seed))
    missing = [u for u, v in rep["units"].items() if v["verdict"].startswith("not run")]
    if missing and not rep["verdict"].startswith("not run"):
        rep["partial"] = f"{', '.join(missing)}: no confirmatory A1 rows"
    a2 = a2_check(rows)
    rep["a2"] = a2
    if a2["sensitivity_needed"]:
        rep["a2_sensitivity"] = _l3_core(a2_counted_crashed(rows), n_boot, seed)
    return rep


# --------------------------------------------------------------------------- L4

def _l4_cell(ers: Sequence, by_id: Mapping, seed: int) -> dict:
    fixed: dict = {}
    anyt: dict = {}
    for r in ers:
        raw_r = by_id[r.run_id]
        # the power mode is part of the key: MAXN_SUPER-jc and 15W-jc rows of one unit share (ref, seed)
        k = (raw_r.get("device_mode", ""), raw_r.get("contention", "") or "", raw_r.get("ref_id", ""), str(r.seed))
        if r.policy == FIXED:
            fixed.setdefault(k, {})[int(round(float(raw_r.get("S") or 0)))] = r.y
        elif r.policy == ANYTIME:
            anyt[k] = r.y
    levels = sorted({s for v in fixed.values() for s in v})
    keys = sorted(k for k in anyt if k in fixed and set(levels) <= set(fixed[k]))
    out = {"n_pairs": len(keys), "S_levels": levels}
    if L4_FIXED_S not in levels or len(keys) < 2:
        out.update(note=f"needs fixed{L4_FIXED_S}, anytime and >= 2 complete (ref, seed) pairs",
                   passes=None, anytime_le_fixed=None)
        return out
    rng = np.random.default_rng(seed)
    perm = [keys[i] for i in rng.permutation(len(keys))]
    halves = [perm[: len(perm) // 2], perm[len(perm) // 2:]]
    oracle_val, chosen = {}, []
    for a, b in ((0, 1), (1, 0)):
        if not halves[a] or not halves[b]:
            continue
        s_star = min(levels, key=lambda s: (np.mean([fixed[k][s] for k in halves[a]]), s))
        chosen.append(s_star)
        for k in halves[b]:
            oracle_val[k] = fixed[k][s_star]
    f256 = np.array([fixed[k][L4_FIXED_S] for k in keys])
    at = np.array([anyt[k] for k in keys])
    orc = np.array([oracle_val[k] for k in keys])
    diff = float(np.mean(f256 - at))
    gap = float(np.mean(f256 - orc))
    share = diff / gap if gap > 0 else None
    out.update(mean_fixed256=float(f256.mean()), mean_anytime=float(at.mean()), mean_oracle=float(orc.mean()),
               oracle_S_chosen=chosen, mean_diff=diff, gap=gap, gap_share=share,
               passes=bool(share is not None and share >= L4_GAP_SHARE and diff > 0),
               anytime_le_fixed=bool(diff <= 0), tie=bool(abs(diff) < L4_TIE_M))
    if share is None:
        out["note"] = "fixed256 is at or below the cross-fitted oracle (gap <= 0): gap share undefined"
    return out


def score_l4(raw: Sequence[Mapping], stage: str = "sweep", seed: int = BOOT_SEED, trace_base=None) -> dict:
    """Bet L4 (anytime is the safe default): per unit and model, the share of the fixed256 -> oracle gap that
    anytime1024 closes, paired on (ref, seed); the oracle is the best Fixed S by 2-fold cross-fitting."""
    rows, _ = confirmatory(raw, stage_grids(stage, L1_GRIDS))
    rows = [r for r in rows if r.get("device") in LIVE_UNITS and r.get("clock") == "LIVE" and not _is_a1(r)]
    ers, _, by_id = _fa(rows, trace_base)
    cells: dict = {}
    for r in ers:
        cells.setdefault((r.device, r.model), []).append(r)
    res = {f"{u}/{m}": _l4_cell(v, by_id, seed) for (u, m), v in sorted(cells.items())}
    units: dict = {}
    for (u, m) in sorted(cells):
        c = res[f"{u}/{m}"]
        units.setdefault(u, {"passes": True, "anytime_le_fixed": False, "undecided": False, "le_by_tie_only": True})
        if c["passes"] is None:
            units[u]["undecided"] = True
        units[u]["passes"] = units[u]["passes"] and bool(c["passes"])
        units[u]["anytime_le_fixed"] = units[u]["anytime_le_fixed"] or bool(c["anytime_le_fixed"])
        if c.get("anytime_le_fixed") and not c.get("tie"):
            units[u]["le_by_tie_only"] = False
    sc = share_at_cap(ers, key=lambda r: f"{r.device}/{r.model}")
    rep = {"bet": "L4", "m0": "M0.3", "cells": res, "units": units, "run_ids": sorted(r.run_id for r in ers),
           "share_at_cap": sc["by_unit"], "failure_dominated": sc["failure_dominated"]}
    if not units:
        rep["verdict"] = not_run("no confirmatory LIVE rows")
        return rep
    n_le = sum(1 for v in units.values() if v["anytime_le_fixed"])
    ties = sorted(u for u, v in units.items() if v["anytime_le_fixed"] and v["le_by_tie_only"])
    if n_le >= 2:
        rep["verdict"], rep["why"] = KILL, (f"anytime <= fixed256 on {n_le} units"
                                            + (f" ({', '.join(ties)} by a tie only)" if ties else ""))
    elif all(v["passes"] for v in units.values()):
        rep["verdict"], rep["why"] = OFF, "every unit: gap share >= 0.5 and anytime beats fixed256"
    else:
        rep["verdict"], rep["why"] = INCONC, "neither rule met on every unit"
    missing = [u for u in LIVE_UNITS if u not in units]
    if missing:
        rep["partial"] = f"{', '.join(missing)}: no confirmatory rows"
    return rep


# --------------------------------------------------------------------------- L5, L6

def score_l5(raw: Sequence[Mapping], stage: str = "sweep") -> dict:
    """Arm L5 (energy), descriptive: the median J/s per unit B, per Orin unit and mode."""
    rows, _ = confirmatory(raw, stage_grids(stage, L1_GRIDS + (PRECISION_GRID,)))
    rows = [r for r in rows if r.get("device", "").startswith("orin") and r.get("clock") == "LIVE"
            and env._f(r.get("j_per_s")) is not None and env._f(r.get("B"))]
    groups: dict = {}
    for r in rows:
        cont = r.get("contention") or ""          # A4: a vit30 row's board power includes the neighbour
        groups.setdefault(f"{r['device']}/{r.get('device_mode', '')}" + (f"/{cont}" if cont else ""), []).append(
            float(r["j_per_s"]) / float(r["B"]))
    rep = {"bet": "L5", "m0": "(arm)", "verdict": DESC if groups else not_run("no Orin LIVE rows with j_per_s"),
           "median_j_per_s_per_B": {k: float(np.median(v)) for k, v in sorted(groups.items())},
           "n": {k: len(v) for k, v in sorted(groups.items())}, "run_ids": sorted(r["run_id"] for r in rows)}
    return rep


def precision_labels(rows: Sequence[Mapping]) -> dict:
    """``{run_id: backend-precision}`` for rows of ``sweep_orin_precision``, from the frozen grid's model axis
    (sweep_key -> job). Imports :mod:`latmpc.sweep` (torch)."""
    from latmpc.sweep import load_grid
    here = Path(__file__).resolve().parents[2]
    g = load_grid(here / "configs" / "prereg" / f"{PRECISION_GRID}.yaml")
    model_id = {j.key: dict(j.ids).get("model", "") for j in g.jobs}
    out = {}
    for r in rows:
        mid = model_id.get(notes_of(r).get("sweep_key", ""), "")
        out[r.get("run_id", "")] = mid.replace("jepa_p2-", "") or "unknown"
    return out


def score_l6(raw: Sequence[Mapping], stage: str = "sweep", n_boot: int = N_BOOT, seed: int = BOOT_SEED,
             trace_base=None) -> dict:
    """Arm L6 (precision): each TensorRT precision group against the torch-fp32 surface fitted on the L1 rows
    (jepa_p2, all units). INT8 is not in the frozen grid and is reported as not run."""
    rep = {"bet": "L6", "m0": "(arm)", "int8": not_run("no INT8 engine; optional WP not done")}
    prec, _ = confirmatory(raw, stage_grids(stage, (PRECISION_GRID,)))
    prec = [r for r in prec if r.get("clock") == "LIVE"]
    if not prec:
        rep["verdict"] = not_run("no confirmatory sweep_orin_precision rows")
        return rep
    base = _l1_rows(raw, stage, PRIMARY_MODEL)
    labels = {r["run_id"]: "torch-fp32" for r in base}
    labels.update(precision_labels(prec))
    ers, _, by_id = _fa(base + prec, trace_base)
    ref_of = {k: v.get("ref_id", "") for k, v in by_id.items()}
    lp = lodo_paired(ers, "precision", ref_of=ref_of, precision_of=labels, train_groups=("torch-fp32",),
                     n_boot=n_boot, seed=seed)
    rep["lodo_precision"] = lp
    vals = [v["passes"] for v in lp["results"].values()]
    if vals and all(v is True for v in vals):
        rep["verdict"] = OFF + " (fp16/fp32 on the surface; INT8 kill untestable)"
    else:
        rep["verdict"] = INCONC + " (INT8 kill untestable)"
    rep["run_ids"] = sorted(r.run_id for r in ers)
    return rep


# --------------------------------------------------------------------------- cost model (critic item 4)

def cost_model_check(trace_dirs: Sequence, U_levels=(10, 15, 20), what: str = "plan") -> dict:
    """Fit ``overhead + per_cell * S * U`` (``runtime/clock.CostModel``'s least squares on the median per
    S*U) per (trace dir, backend, precision) on the L-10b timing card, and report the relative error of the
    prediction against each (S, U) cell's measured median. Reported, not gating; above 20 % the paper says
    so wherever the cost model is mentioned."""
    groups: dict = {}
    for d in trace_dirs:
        d = Path(d)
        for p in sorted(d.rglob(f"timing_{what}_*.csv")):
            with open(p, newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            if not rows:
                continue
            S, U = int(rows[0]["S"]), int(rows[0]["U"])
            if U not in U_levels:
                continue
            lat = [float(r["latency_s"]) for r in rows if env._f(r.get("latency_s")) is not None]
            g = (d.name, rows[0].get("backend", ""), rows[0].get("precision", ""))
            groups.setdefault(g, {}).setdefault((S, U), []).extend(lat)
    out = {}
    for (mode, backend, precision), cells in sorted(groups.items()):
        keys = sorted(cells)
        med = {k: float(np.median(cells[k])) for k in keys}
        su = np.array([float(S * U) for S, U in keys])
        y = np.array([med[k] for k in keys])
        name = f"{mode}/{backend}/{precision}"
        if len(np.unique(su)) < 2:
            out[name] = {"note": "fewer than 2 distinct S*U"}
            continue
        from latmpc.runtime.clock import CostModel, Trace   # numpy only
        lat = np.concatenate([np.asarray(cells[k]) for k in keys])
        Ss = np.concatenate([np.full(len(cells[k]), k[0]) for k in keys])
        Us = np.concatenate([np.full(len(cells[k]), k[1]) for k in keys])
        cm = CostModel.fit(Trace(latency_s=lat, S=Ss, U=Us))
        o, c = cm.overhead_s, cm.per_cell_s
        rel = {f"S{S}_U{U}": (o + c * S * U - med[(S, U)]) / med[(S, U)] for S, U in keys}
        mre = float(np.median(np.abs(list(rel.values()))))
        out[name] = {"overhead_s": o, "per_cell_s": c, "rel_err": rel, "median_abs_rel_err": mre,
                     "flag": bool(mre > COST_MODEL_FLAG), "n_cells": len(keys)}
    return {"groups": out, "flagged": sorted(k for k, v in out.items() if v.get("flag"))}


def coverage(raw: Sequence[Mapping], stage: str) -> dict:
    """Confirmatory rows per frozen grid against its job count (PREREG §7). A sweep grid's count includes
    the keys its pilot already ran (pilot keys are not run twice), so the sweep figure adds the pilot's rows."""
    names = stage_grids(stage, tuple(GRID_JOBS))
    if stage == "pilot":
        names += tuple(g for g in REPLAY_GRIDS if g not in ("replay_rtx5080", "replay_lenovo_cpu"))
    if stage in ESC_STAGES:
        names += _replay_grids_of(stage)
    jobs = {**GRID_JOBS, **ESC_GRID_JOBS, **ESC2_GRID_JOBS}
    rows, excl = confirmatory(raw, names)
    n: dict = {}
    for r in rows:
        n[grid_of(r)] = n.get(grid_of(r), 0) + 1
    out = {}
    for g in names:
        have = n.get(g, 0)
        pilot = g.replace("sweep_", "pilot_", 1)
        if g.startswith("sweep_") and pilot in GRID_JOBS:
            have += n.get(pilot, 0)
        out[g] = {"rows": have, "jobs": jobs[g]}
    return {"grids": out, "excluded": excl}


# --------------------------------------------------------------------------- scorecard and G3

def scorecard(results: Mapping) -> list[dict]:
    """One row per bet: bet, M0 part, verdict, partial note."""
    order = ("L1", "L2", "L3", "L4", "L5", "L6")
    return [{"bet": b, "m0": results[b].get("m0", ""), "verdict": results[b].get("verdict", ""),
             "why": results[b].get("why", ""), "partial": results[b].get("partial", ""),
             "failure_dominated": ", ".join(results[b].get("failure_dominated") or [])}
            for b in order if b in results]


G3_INPUTS = ("pilot_orin_gpu", "pilot_orin_cpu", "pilot_pi5", "pilot_cloud_live", "pilot_l3_orin_gpu",
             "pilot_l3_cloud_live", "replay_orin_nano", "replay_orin_nano_cpu", "replay_cloud_x86")
ESC_G3_INPUTS = ESC_L1_GRIDS + ESC_L3_GRIDS       # + ESC_REPLAY_GRIDS once frozen (L2 is not run until then)
#: A4: the plan (README §4) names no branch after a failed escalation; the outcome says so instead of inventing one.
ESC_NO_BET = "no bet off M0 after escalation: the plan names no further branch (a decision for the user)"
ESC2_G3_INPUTS = tuple("esc2_" + g[len("esc_"):] for g in ESC_G3_INPUTS)
#: A5: likewise on the in-between track.
ESC2_NO_BET = "no bet off M0 on the in-between track either: the plan names no further branch (a decision for the user)"


def g3_outcome(results: Mapping, coverage: Mapping | None = None, escalation: bool = False,
               stage: str | None = None) -> dict:
    """G3 (WORKPLAN): passes if at least one of L1-L3 is clearly off M0 on the pilot rows. The outcome is
    ``complete`` only when every pilot input of L1-L3 (PREREG §8: the pilot grids and the pilot-phase REPLAY
    grids) has all its rows and none of L1-L3 is not run or partial; otherwise it is provisional.
    ``escalation=True`` is ``stage="escalation"`` (A4); ``stage="esc2"`` scores A5's inputs."""
    stage = stage or (ESCALATION if escalation else "pilot")
    off = [b for b in ("L1", "L2", "L3") if b in results and results[b].get("verdict", "").startswith(OFF)]
    short = []
    grids = (coverage or {}).get("grids", {})
    inputs = {ESCALATION: ESC_G3_INPUTS + ESC_REPLAY_GRIDS, ESC2: ESC2_G3_INPUTS + ESC2_REPLAY_GRIDS}
    for g in inputs.get(stage, G3_INPUTS):
        v = grids.get(g)
        if v is not None and v["rows"] < v["jobs"]:
            short.append(f"{g} {v['rows']}/{v['jobs']}")
    gaps = [f"{b} {results[b]['verdict']}" for b in ("L1", "L2", "L3")
            if b in results and results[b].get("verdict", "").startswith("not run")]
    gaps += [f"{b} partial ({results[b]['partial']})" for b in ("L1", "L2", "L3")
             if b in results and results[b].get("partial")]
    complete = not short and not gaps
    rule = "go wide (L-15)" if off else {ESCALATION: ESC_NO_BET, ESC2: ESC2_NO_BET}.get(
        stage, "escalate (L-27, plan §4)")
    return {"passes": bool(off), "off_m0": off, "complete": complete, "short_grids": short, "gaps": gaps,
            "rule_outcome": rule,
            "recommendation": rule if complete else f"incomplete pilot: provisional rule outcome {rule}"}


def score_all(raw: Sequence[Mapping], stage: str, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
              trace_base=None, trace_dirs: Sequence | None = None, plant_rt_min: float | None = None,
              plant_time: bool = False) -> dict:
    """Every bet on ``stage``. A5-draft sensitivities (D-064), both off by default: ``plant_rt_min`` excludes
    LIVE rows whose plant ran below the bound (the A5 rule); ``plant_time`` instead moves such rows to the
    plant-time coordinates they were flown at (:func:`latmpc.analysis.plant_rt.plant_time_corrected`)."""
    global PLANT_RT_RULE
    from latmpc.analysis import plant_rt as _prt
    readings_extra = []
    if plant_time:
        raw = _prt.plant_time_corrected(raw, trace_base)
        readings_extra.append("A5 sensitivity (plant time): LIVE rows whose plant ran below "
                              f"{_prt.PLANT_RT_MIN} x real time have lambda, p50/p95/p99 scaled by plant_rt and m "
                              "re-counted against 10 ms / plant_rt from the per-tick log")
    if plant_rt_min is not None:
        readings_extra.append(f"A5 rule: LIVE rows whose plant ran below {plant_rt_min} x real time (or unknown) "
                              "are not confirmatory")
    prev = PLANT_RT_RULE
    PLANT_RT_RULE = plant_rt_min
    try:
        return _score_all(raw, stage, n_boot, seed, trace_base, trace_dirs, readings_extra)
    finally:
        PLANT_RT_RULE = prev


def _score_all(raw, stage, n_boot, seed, trace_base, trace_dirs, readings_extra=()) -> dict:
    res = {"L1": score_l1(raw, stage, n_boot=n_boot, seed=seed, trace_base=trace_base),
           "L2": score_l2(raw, stage, trace_base=trace_base),
           "L3": score_l3(raw, stage, n_boot=n_boot, seed=seed),
           "L4": score_l4(raw, stage, seed=seed, trace_base=trace_base),
           "L5": score_l5(raw, stage)}
    try:
        res["L6"] = score_l6(raw, stage, n_boot=n_boot, seed=seed, trace_base=trace_base)
    except ImportError as e:   # latmpc.sweep needs torch
        res["L6"] = {"bet": "L6", "m0": "(arm)", "verdict": not_run(f"precision labels need latmpc.sweep: {e}")}
    readings = (READINGS + (ESC_READINGS if stage in ESC_STAGES else []) + (ESC2_READINGS if stage == ESC2 else [])
                + list(readings_extra))
    rep = {"stage": stage, "readings": readings, "results": res,
           "scorecard": scorecard(res),
           "coverage": coverage(raw, stage),
           "device_protocol": ("PREREG §5 clocks, governor and threads are recorded in the runs' status logs, "
                               "not in the rows; this scoring checks prereg=v1, the frozen grid hash and a "
                               "clean tree only")}
    if stage in ("pilot",) + ESC_STAGES:
        rep["g3"] = g3_outcome(res, rep["coverage"], stage=stage)
    if trace_dirs:
        rep["cost_model_check"] = cost_model_check(trace_dirs)
    return env._jsonable(rep)


# --------------------------------------------------------------------------- report

def _f3(v):
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, (int, float)) else str(v))


def _lodo_md(lp: Mapping, title: str) -> list[str]:
    out = [f"| {title} | n test (used) | pairs | bias [95 % CI] | RMS | 1.5 sigma_pair | passes | note |",
           "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for g, v in (lp.get("results") or {}).items():
        ci = v.get("ci")
        ci_s = f"{_f3(v.get('bias'))} [{_f3(ci[0])}, {_f3(ci[1])}]" if ci else _f3(v.get("bias"))
        sig = v.get("sigma_pair")
        out.append(f"| {g} | {v['n_test']} ({v['n_used']}) | {v['n_pairs']} | {ci_s} | {_f3(v.get('rms'))} | "
                   f"{_f3(None if sig is None else LODO_SPREAD * sig)} | {v.get('passes')} | {v.get('note', '')} |")
    return out


def _excluded_md(excl) -> str:
    """``<n> <why>, ...`` of ``confirmatory``'s exclusions, by reason (dirty tree; slow plant; plant rate unknown)."""
    tally: dict = {}
    for e in excl:
        why = e.get("reason", "") if isinstance(e, Mapping) else str(e)
        key = ("dirty tree" if why.startswith("dirty") else "slow plant (A5)" if why.startswith("plant_rt=")
               else "plant rate unknown (A5)" if why.startswith("plant_rt unknown")
               else "re-fly (first row per key kept, D-068)" if why.startswith("re-fly") else why)
        tally[key] = tally.get(key, 0) + 1
    return ", ".join(f"{n} {k}" for k, n in tally.items())


def to_markdown(rep: Mapping, title: str) -> str:
    res = rep["results"]
    L = [f"# {title}", ""]
    if rep.get("g3"):
        g = rep["g3"]
        L += [f"**G3 rule outcome: {'PASS' if g['passes'] else 'no bet off M0'} ({g['rule_outcome']}); pilot "
              f"{'complete' if g['complete'] else 'INCOMPLETE'}. Recommendation: {g['recommendation']}.** "
              f"Off M0: {', '.join(g['off_m0']) or 'none'}. G3 is a science call (D-033): a recommendation on a "
              "complete pilot applies after 48 h without the user's reply.", ""]
        if not g["complete"]:
            L += ["Missing before the verdict is final: " + "; ".join(g["short_grids"] + g["gaps"]) + ".", ""]
    L += ["## Scorecard", "", "| Bet | M0 | Verdict | Why | Partial | Failure-dominated (> 25 % at the 5 m cap) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for s in rep["scorecard"]:
        L.append(f"| {s['bet']} | {s['m0']} | {s['verdict']} | {s['why']} | {s['partial']} | {s['failure_dominated']} |")
    cov = rep.get("coverage") or {}
    if cov:
        L += ["", "Coverage (confirmatory rows / frozen jobs; a sweep includes its pilot's keys): " + ", ".join(
            f"{g} {v['rows']}/{v['jobs']}" for g, v in cov["grids"].items())
              + (". Excluded: " + _excluded_md(cov["excluded"]) if cov.get("excluded") else "") + "."]
    L += ["", "Rows: confirmatory only (PREREG §1). " + rep["device_protocol"] + ".", "",
          "Readings of PREREG this code makes (overrule by amendment or decision):", ""]
    L += [f"- {x}" for x in rep["readings"]]
    l1 = res["L1"]
    L += ["", f"## L1 ({l1.get('model')}, failure-aware RMSE, features {l1.get('features')})", "",
          f"Units: {', '.join(l1.get('units', [])) or 'none'}; boards: {', '.join(l1.get('boards', [])) or 'none'}; "
          f"{l1.get('n_rows', 0)} rows. Missing: {', '.join(l1.get('missing_units', [])) or 'none'}.", ""]
    if "lodo_board" in l1:
        dv = l1.get("device_variance") or {}
        L += [f"Partial R^2 of device identity: {_f3(dv.get('partial_r2_device'))} (kill at >= {PARTIAL_R2_KILL}); "
              f"R^2 envelope {_f3(dv.get('r2_envelope'))}, device only {_f3(dv.get('r2_device_only'))}.", ""]
        L += _lodo_md(l1["lodo_board"], "held-out board") + [""] + _lodo_md(l1["lodo_unit"], "held-out unit") + [""]
    d = l1.get("description") or {}
    if d:
        vb = (d.get("base") or {}).get("vif") or {}
        L += ["VIF (base): " + ", ".join(f"{k} {_f3(v)}" for k, v in vb.items())
              + (" -- above 10: no single coefficient of Lambda or m is interpreted" if d.get("no_single_coefficient") else ""),
              "", "Share of rows at the 5 m cap: " + ", ".join(
                  f"{u} {_f3(t['share'])}" for u, t in d["share_at_cap"]["by_unit"].items())
              + (f"; failure-dominated: {', '.join(d['share_at_cap']['failure_dominated'])}"
                 if d["share_at_cap"]["failure_dominated"] else ""), ""]
        L += ["Unpaired LODO ratio (sensitivity), unit: " + ", ".join(
            f"{u} {_f3(v.get('ratio'))}" for u, v in d["unpaired_lodo_unit"].items()), ""]
        sf = d.get("survivor_fit") or {}
        if sf.get("coef"):
            L += ["Survivor-only surface (sensitivity, §2): " + ", ".join(
                f"{n} {_f3(c)}" for n, c in zip(sf["names"], sf["coef"])) + f"; R^2 {_f3(sf.get('r2'))}, n {sf.get('n')}.", ""]
        ct = d.get("crash_table") or {}
        if ct.get("by_device"):
            L += ["| Unit | episodes | crashed (L-37, 5 m) | rate | Wilson 95 % upper | 2 m column: rate bounds | 2 m Wilson upper |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
            for u, t in ct["by_device"].items():
                s2 = t.get("sensitivity") or {}
                L.append(f"| {u} | {t['n']} | {t['n_crashed']} | {_f3(t.get('rate'))} | {_f3(t.get('wilson_hi'))} | "
                         f"[{_f3(s2.get('rate_lo'))}, {_f3(s2.get('rate_hi'))}] | {_f3(s2.get('wilson_hi'))} |")
            L.append("")
    for m, c in (l1.get("other_models") or {}).items():
        L += [f"Description, model {m}: verdict by the same rule would be **{c.get('verdict')}** "
              f"({c.get('why', '')}; {c.get('n_rows', 0)} rows).", ""]
    if l1.get("a2_sensitivity"):
        L += [f"A2 sensitivity (category ii/iii rows counted crashed): {l1['a2_sensitivity'].get('verdict')}.", ""]
    l2 = res["L2"]
    L += ["## L2", "", f"Verdict: {l2['verdict']}.", ""]
    if "rho_bar" in l2:
        L += ["| Clock | mean rho over units | units | pooled rho (sensitivity) |", "| --- | --- | --- | --- |"]
        for clk, v in l2["rho_bar"].items():
            L.append(f"| {clk} | {_f3(v['mean'])} | {v['n_units']} | {_f3(l2['pooled'].get(clk))} |")
        L.append("")
    l3 = res["L3"]
    L += ["## L3 (A1 randomised plant, jepa_p2 vs nominal, Fixed S)", "", f"Verdict: {l3['verdict']}.", "",
          "| Unit | status | B* | 95 % CI | shared B | verdict | anytime secondary (jepa - nominal, m) |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for u, v in l3.get("units", {}).items():
        sec = v.get("anytime_secondary") or {}
        sec_s = (f"{_f3(sec.get('mean_diff_m'))} [{_f3(sec['ci'][0])}, {_f3(sec['ci'][1])}], n={sec['n_pairs']}"
                 if sec.get("ci") else sec.get("note", ""))
        cd = v.get("ci_detail") or {}
        def _b(val, lo_side):   # crossover.bootstrap_bstar: -inf = no crossover, +inf = JEPA never wins
            if val is not None:
                return _f3(val)
            if lo_side:
                return "-inf" if cd.get("lo_open") else "n/a"
            return "+inf" if cd.get("hi_open") else "-inf"
        ci_s = (f"[{_b(cd.get('lo'), True)}, {_b(cd.get('hi'), False)}]"
                f"; no crossover in {_f3(cd.get('frac_no_crossover'))} of resamples" if cd and not cd.get("unavailable")
                else (cd.get("unavailable") or "n/a"))
        L.append(f"| {u} | {v.get('status', '')} | {_f3(v.get('bstar'))} | {ci_s} | {v.get('shared_B')} | "
                 f"{v['verdict']} | {sec_s} |")
    a2 = l3.get("a2") or {}
    L += ["", f"A2 declared check (per unit/model: i crash first, ii blow-up first, iii no crash): {a2.get('counts')}."]
    if l3.get("a2_sensitivity"):
        L.append(f"A2 sensitivity verdict (ii/iii counted crashed): {l3['a2_sensitivity'].get('verdict')}.")
    l4 = res["L4"]
    L += ["", "## L4", "", f"Verdict: {l4['verdict']}.", "",
          "| Unit/model | pairs | fixed256 | anytime | mean diff (tie < 1 mm) | oracle (S chosen) | gap share | passes |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k, v in (l4.get("cells") or {}).items():
        dif = v.get("mean_diff")
        L.append(f"| {k} | {v['n_pairs']} | {_f3(v.get('mean_fixed256'))} | {_f3(v.get('mean_anytime'))} | "
                 f"{'n/a' if dif is None else f'{dif:.2g}'}{' (tie)' if v.get('tie') else ''} | "
                 f"{_f3(v.get('mean_oracle'))} ({v.get('oracle_S_chosen', '')}) | {_f3(v.get('gap_share'))} | "
                 f"{v.get('passes')} |")
    L += ["", "## L5 and L6", "", f"L5: {res['L5']['verdict']}. Median J/s per unit B: "
          + (", ".join(f"{k} {v:.3g}" for k, v in res['L5'].get('median_j_per_s_per_B', {}).items()) or "none") + ".",
          "", f"L6: {res['L6']['verdict']}. INT8: {res['L6'].get('int8', '')}.", ""]
    if rep.get("cost_model_check"):
        cm = rep["cost_model_check"]
        L += ["## Cost model check (critic item 4; reported, not gating)", "",
              "| Group | overhead (ms) | per cell (ns) | median abs rel err | flag |", "| --- | --- | --- | --- | --- |"]
        for k, v in cm["groups"].items():
            if "overhead_s" in v:
                L.append(f"| {k} | {v['overhead_s'] * 1e3:.2f} | {v['per_cell_s'] * 1e9:.2f} | "
                         f"{v['median_abs_rel_err']:.3f} | {v['flag']} |")
        L.append("")
    ids = sorted({i for b in res.values() for i in (b.get("run_ids") or [])})
    L += ["## Rows", "", f"{len(ids)} confirmatory episode rows; every bet's run IDs are listed under "
          "``results.<bet>.run_ids`` in the JSON beside this file.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default=str(here / "manifest.csv"))
    ap.add_argument("--stage", choices=STAGES, default="pilot")
    ap.add_argument("--escalation", action="store_true",
                    help="A4 (L-27): score the escalation pilot grids (ESC_GRIDS) with the same rules; "
                         "writes g3_escalation.{md,json}; overrides --stage")
    ap.add_argument("--esc2", action="store_true",
                    help="A5 (L-27): score the in-between track's pilot grids (ESC2_GRIDS) with A4's rules; "
                         "writes g3_esc2.{md,json}; overrides --stage and --escalation")
    ap.add_argument("--out", default=str(here / "results"))
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--no-cost-model", action="store_true")
    ap.add_argument("--plant-rt-min", type=float, default=None,
                    help="A5 draft (D-064): exclude LIVE rows whose plant ran below this real-time factor; "
                         "output files get the suffix _a5")
    ap.add_argument("--plant-time", action="store_true",
                    help="A5 sensitivity: score slow-plant LIVE rows at their plant-time coordinates instead; "
                         "output files get the suffix _planttime")
    a = ap.parse_args(argv)
    if a.plant_rt_min is not None and a.plant_time:
        ap.error("--plant-rt-min and --plant-time are two different sensitivities; pass one")
    raw = read_manifest(a.manifest)
    tdirs = None if a.no_cost_model else [here / "traces" / "orin-nano" / m for m in ("mode0_jc", "mode2_jc")]
    tdirs = [d for d in (tdirs or []) if d.exists()] or None
    stage = ESC2 if a.esc2 else ESCALATION if a.escalation else a.stage
    rep = score_all(raw, stage, n_boot=a.n_boot, trace_base=Path(a.manifest).resolve().parent, trace_dirs=tdirs,
                    plant_rt_min=a.plant_rt_min, plant_time=a.plant_time)
    name = {"pilot": "g3", "sweep": "prereg_scorecard", ESCALATION: "g3_escalation", ESC2: "g3_esc2"}[stage]
    title = {"pilot": "G3: PREREG v1 pilot scored against M0 (L-26)", "sweep": "PREREG v1 scorecard (sweep)",
             ESCALATION: "G3 after escalation: PREREG amendment A4 pilot scored against M0 (L-27, L-26 rules)",
             ESC2: "G3 on the in-between track: PREREG amendment A5 pilot scored against M0 (L-27, L-26 rules)"}[stage]
    if a.plant_rt_min is not None:
        name, title = name + "_a5", title + f" -- A5 draft: LIVE rows need plant_rt >= {a.plant_rt_min}"
    if a.plant_time:
        name, title = name + "_planttime", title + " -- A5 sensitivity: slow-plant rows at plant-time coordinates"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / f"{name}.md").write_text(to_markdown(rep, title) + "\n", encoding="utf-8")
    for s in rep["scorecard"]:
        print(f"{s['bet']}: {s['verdict']}" + (f" [partial: {s['partial']}]" if s["partial"] else ""))
    if rep.get("g3"):
        print("G3:", rep["g3"]["recommendation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
