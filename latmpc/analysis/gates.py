"""Plan-L gates computed by code from the manifest (L-22: G1; later gates add theirs).

CLI::

    python3 -m latmpc.analysis.gates g1 --ckpt-contains g1cpu- [--manifest manifest.csv] [--out results/g1.md]
    python3 -m latmpc.analysis.gates g1amend --ckpt-contains g1long- [--model jepa_p2] [--rule-only] \
        [--response-dir results/response] [--smoke-dir results/smoke] [--out results/g1.md]

    python3 -m latmpc.analysis.gates g1confirm --ckpt-contains g1long- [--model jepa_p2] \
        [--response-dir results/response] [--smoke-dir results/smoke] [--out results/g1.md]

``g1amend`` (L-37, D-036 a) writes only its own marked section of ``--out`` (replaced in place, or
appended); ``g1`` keeps that section when it rewrites the file. See :data:`AMEND_RULE`.
``g1confirm`` (L-22c) writes only the marked "Confirmed verdict (L-22c)" section from the amended
evaluation (the rule in force under D-036 = a); ``g1`` keeps that section too. Without one, ``g1``
writes the pending text.

Prints the verdict and exits 0 whatever the verdict (nonzero only on errors). The report is
deterministic (no timestamps; only run IDs and the rows' git commits), so a re-run on the same
manifest is byte-identical.

G1 rule (WORKPLAN L-22, verbatim): the JEPA's seed-mean RMSE at k = 60 is lower than the
PredictiveGRU's, in both position and attitude, by more than the larger seed range.

Interpretation implemented here ([assume] where the WP leaves room):

* Rows: ``kind=eval`` rows selected by :func:`latmpc.analysis.openloop.select_entries` (results JSON
  read, ``--split test``, ``--ckpt-contains``, one row per (model, seed) with the latest run ID
  winning, seed taken from the linked train row). Values are the eval JSON's per-k curves at k = 60
  (``pos_rmse`` in m, ``att_rms_deg`` in deg); an eval whose curve is shorter than 60 is excluded.
* Gate models: ``jepa`` (JEPA+prober) vs ``pred`` (PredictiveGRU). A ``jepa`` eval counts only when
  the notes of its train run (``train_run=`` in the eval notes) say ``lam_sig=0.08`` (D-035); this
  filter runs before the latest-run rule, so an old-scaling row never supersedes a valid one.
* Seed range of a model = max - min over its seeds; the larger seed range = max of the two models'
  ranges, per metric. Margin = mean(pred) - mean(jepa). PASS iff margin > larger range (strict) for
  BOTH pos and att. Fewer than 3 seeds for either model: INSUFFICIENT.
* ``jepa_p2``, ``jepa_p4`` (L-23 refits), ``pred_phys`` and ``nominal`` appear in a context table
  only and never change the verdict (the G1 amendment is L-37, conditional on D-036).
* Verdict status (D-033): mechanical, applied at once, provisional, 48 h overrule window. The
  confirmed verdict is L-22c (``--ckpt-contains g1long-``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Sequence

from latmpc import manifest as mf
from latmpc.analysis import openloop as ol

G1_RULE = ("the JEPA's seed-mean RMSE at k = 60 is lower than the PredictiveGRU's, in both position and "
           "attitude, by more than the larger seed range.")
G1_K = 60
G1_LAM_SIG = 0.08
G1_MIN_SEEDS = 3
G1_GATE_MODELS = ("jepa", "pred")
G1_CONTEXT_MODELS = ("jepa_p2", "jepa_p4", "pred_phys", "nominal")
G1_METRICS = (("pos_rmse", "pos", "m"), ("att_rms_deg", "att", "deg"))
MODEL_LABEL = {"jepa": "JEPA+prober", "pred": "PredictiveGRU", "jepa_p2": "JEPA + P2 prober (L-23)",
               "jepa_p4": "JEPA + P4 prober, zero latent (L-23)", "pred_phys": "PredictiveGRU + physics",
               "nominal": "NominalPhysics"}
CONFIRM_HEADING = "## Confirmed verdict (L-22c)"
CONFIRM_BEGIN = "<!-- g1confirm (L-22c): generated section, begin -->"
CONFIRM_END = "<!-- g1confirm (L-22c): generated section, end -->"


def notes_kv(notes: str) -> dict[str, str]:
    """``'a=1; b=x y; c'`` -> ``{'a': '1', 'b': 'x y'}`` (manifest notes convention)."""
    out = {}
    for part in (notes or "").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def lam_sig_of(train_row: dict | None) -> float | None:
    if not train_row:
        return None
    v = notes_kv(train_row.get("notes", "")).get("lam_sig")
    try:
        return float(v) if v is not None else None
    except ValueError:
        return None


def _lam_ok(x: float | None) -> bool:
    return x is not None and math.isclose(x, G1_LAM_SIG, rel_tol=0, abs_tol=1e-12)


def _metric_summary(entries: Sequence[ol.Entry], key: str) -> dict:
    vals = [(e.seed, ol.metric_at(e, key, G1_K), e.run_id) for e in entries]
    vals = [v for v in vals if v[1] is not None]
    xs = [v for _, v, _ in vals]
    if not xs:
        return {"n": 0, "mean": None, "range": None, "per_seed": []}
    return {"n": len(xs), "mean": sum(xs) / len(xs), "range": max(xs) - min(xs), "per_seed": vals}


def _lam_filtered(mrows: Sequence[dict], model: str, ckpt_contains: str | None):
    """(kept eval rows, lam_excluded): ``model`` evals count only when their train run says lam_sig=0.08."""
    by_id = {r["run_id"]: r for r in mrows}
    lam_excluded: list[tuple[str, str, str]] = []          # (eval run, train run, lam_sig as found)
    kept_rows = []
    for r in mrows:
        if r.get("kind") != "eval":
            continue
        if r.get("model") == model:
            tr = notes_kv(r.get("notes", "")).get("train_run", "")
            lam = lam_sig_of(by_id.get(tr))
            if not _lam_ok(lam):
                if not ckpt_contains or ckpt_contains in r.get("notes", "") or ckpt_contains in \
                        notes_kv(by_id.get(tr, {}).get("notes", "")).get("ckpt", ""):
                    lam_excluded.append((r["run_id"], tr or "none", "missing" if lam is None else repr(lam)))
                continue
        kept_rows.append(r)
    return kept_rows, lam_excluded


def _select(mrows: Sequence[dict], model: str, ckpt_contains: str | None, split: str, base: Path):
    """Eval entries by model after the lam_sig filter on ``model`` (shared by G1 and its amendment)."""
    by_id = {r["run_id"]: r for r in mrows}
    kept_rows, lam_excluded = _lam_filtered(mrows, model, ckpt_contains)
    entries, warns, dropped = ol.select_entries(kept_rows, manifest_rows=mrows, ckpt_contains=ckpt_contains,
                                                split=split, base=base)
    models = ol.by_model(entries)
    # defensive: a gate-model entry (model from the JSON) whose train run lacks lam_sig=0.08
    for e in list(models.get(model, [])):
        if not _lam_ok(lam_sig_of(by_id.get(e.train_run))):
            models[model].remove(e)
            lam_excluded.append((e.run_id, e.train_run or "none", f"missing or not 0.08 (JSON model {model})"))
    return by_id, models, lam_excluded, warns, dropped


def evaluate_g1(mrows: Sequence[dict], *, ckpt_contains: str | None, split: str = "test",
                base: Path = mf.EXPERIMENT_DIR) -> dict:
    """Apply the G1 rule to manifest rows. Returns every fact the report needs (no I/O besides
    reading the eval JSONs under ``base``)."""
    by_id, models, lam_excluded, warns, dropped = _select(mrows, "jepa", ckpt_contains, split, base)
    short = []
    for name in G1_GATE_MODELS + G1_CONTEXT_MODELS:
        for e in list(models.get(name, [])):
            if any(ol.metric_at(e, key, G1_K) is None for key, _, _ in G1_METRICS):
                models[name].remove(e)
                short.append(f"{name} eval {e.run_id}: no finite value at k = {G1_K}; excluded")
    # integrity: when the eval's horizon is K = 60, the manifest's at-K columns must equal the curves
    for es in models.values():
        for e in es:
            row = by_id.get(e.run_id, {})
            if notes_kv(row.get("notes", "")).get("K") != str(G1_K):
                continue
            for key, col in (("pos_rmse", "rmse_pos"), ("att_rms_deg", "rmse_att")):
                try:
                    cv = float(row.get(col, ""))
                except ValueError:
                    continue
                if not math.isclose(cv, ol.metric_at(e, key, G1_K), rel_tol=1e-9, abs_tol=1e-12):
                    warns.append(f"eval {e.run_id}: manifest {col} {cv!r} != JSON {key}[k={G1_K}]")
    gate = {name: {key: _metric_summary(models.get(name, []), key) for key, _, _ in G1_METRICS}
            for name in G1_GATE_MODELS}
    nj = len(models.get("jepa", []))
    npd = len(models.get("pred", []))
    metrics = {}
    for key, label, unit in G1_METRICS:
        j, p = gate["jepa"][key], gate["pred"][key]
        if j["n"] and p["n"]:
            margin = p["mean"] - j["mean"]
            larger = max(j["range"], p["range"])
            metrics[label] = {"unit": unit, "margin": margin, "larger_range": larger, "pass": margin > larger}
        else:
            metrics[label] = None
    if nj < G1_MIN_SEEDS or npd < G1_MIN_SEEDS:
        verdict = "INSUFFICIENT"
    elif all(m is not None and m["pass"] for m in metrics.values()):
        verdict = "PASS"
    else:
        verdict = "FAIL"
    context = {name: {key: _metric_summary(models.get(name, []), key) for key, _, _ in G1_METRICS}
               for name in G1_CONTEXT_MODELS if models.get(name)}
    used = sorted(e.run_id for es in models.values() for e in es)
    train_used = sorted({e.train_run for es in models.values() for e in es if e.train_run in by_id})
    return {"verdict": verdict, "models": models, "gate": gate, "metrics": metrics, "context": context,
            "lam_excluded": sorted(lam_excluded), "warnings": warns + short, "dropped": dropped,
            "used": used, "train_used": train_used, "by_id": by_id, "n": {"jepa": nj, "pred": npd},
            "ckpt_contains": ckpt_contains, "split": split}


def _f(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.4f}"


def _commit(by_id: dict, rid: str) -> str:
    r = by_id.get(rid, {})
    c = r.get("git_commit", "") or "?"
    return f"`{c[:12]}`" + (" (dirty)" if r.get("dirty") == "true" else "")


def render_g1(res: dict, *, manifest_label: str) -> str:
    cc = res["ckpt_contains"]
    by_id = res["by_id"]
    L = ["# G1 gate (L-22, generated)", "",
         "Generated by `python3 -m latmpc.analysis.gates g1"
         + (f" --ckpt-contains {cc}" if cc else "") + f"` from `{manifest_label}`. Do not edit by hand; "
         "re-run the command. The rule below is fixed by WORKPLAN L-22 and is stated before any number.", "",
         "## Rule", "",
         f"G1 (WORKPLAN L-22, verbatim): {G1_RULE}", "",
         "As implemented in `latmpc/analysis/gates.py`:", "",
         f"- JEPA = model `jepa` (JEPA+prober); PredictiveGRU = model `pred`. RMSE at k = {G1_K} on the "
         f"`{res['split']}` split: position = `pos_rmse` (m), attitude = `att_rms_deg` (deg), read from each "
         "eval's results JSON curves.",
         "- Only `jepa` evals whose train run's notes say `lam_sig=0.08` count (D-035).",
         "- One eval per (model, seed); if a seed has several, the latest run ID is used and the others are "
         "listed as superseded.",
         "- Seed range of a model = max - min of its per-seed RMSE; larger seed range = the larger of the two "
         "models' ranges, per metric. Margin = mean(PredictiveGRU) - mean(JEPA).",
         f"- **PASS** iff margin > larger seed range (strict) in BOTH position and attitude; otherwise **FAIL**. "
         f"Fewer than {G1_MIN_SEEDS} seeds for either model: **INSUFFICIENT**.",
         "- `jepa_p2`, `jepa_p4` (L-23 refits), `pred_phys` and `nominal` are context only and never change the "
         "verdict (the G1 amendment is L-37, conditional on D-036).", "",
         "## Inputs", "",
         f"- Manifest: `{manifest_label}`, `kind=eval` rows; checkpoint filter `--ckpt-contains {cc}` "
         "(`latmpc.analysis.openloop.select_entries`; the nominal reference passes when its split and data "
         f"match a kept eval); split `{res['split']}`."]
    if res["lam_excluded"]:
        L.append("- Excluded by the `lam_sig=0.08` filter (D-035): "
                 + "; ".join(f"eval `{e}` (train `{t}`, lam_sig {v})" for e, t, v in res["lam_excluded"]) + ".")
    else:
        L.append("- Excluded by the `lam_sig=0.08` filter (D-035): none.")
    L += [f"- {s}" for s in ol._dropped_lines(res["dropped"])]
    L += [f"- Warning: {w}" for w in res["warnings"]]
    L += ["", "Rows used (eval run, model, seed, train run, git commit of the eval row; of the train row):", "",
          "| eval run | model | seed | train run | eval commit | train commit |",
          "| --- | --- | --- | --- | --- | --- |"]
    for name, es in res["models"].items():
        for e in es:
            tr = e.train_run if e.train_run in by_id else (e.train_run or "none")
            L.append(f"| `{e.run_id}` | {name} | {e.seed} | `{tr}` | {_commit(by_id, e.run_id)} | "
                     + (_commit(by_id, e.train_run) if e.train_run in by_id else "-") + " |")
    L += ["", "## Numbers", "", f"Gate models at k = {G1_K} (per seed, then seed mean and range):", "",
          "| model | seed | pos RMSE (m) | att RMS (deg) | eval run |", "| --- | --- | --- | --- | --- |"]
    for name in G1_GATE_MODELS:
        for e in res["models"].get(name, []):
            L.append(f"| {name} | {e.seed} | {_f(ol.metric_at(e, 'pos_rmse', G1_K))} | "
                     f"{_f(ol.metric_at(e, 'att_rms_deg', G1_K))} | `{e.run_id}` |")
    L += ["", "| model | n seeds | pos mean (m) | pos range (m) | att mean (deg) | att range (deg) |",
          "| --- | --- | --- | --- | --- | --- |"]
    for name in G1_GATE_MODELS:
        g = res["gate"][name]
        L.append(f"| {name} | {res['n'][name]} | {_f(g['pos_rmse']['mean'])} | {_f(g['pos_rmse']['range'])} | "
                 f"{_f(g['att_rms_deg']['mean'])} | {_f(g['att_rms_deg']['range'])} |")
    L += ["", "| metric | margin = mean(pred) - mean(jepa) | larger seed range | margin > larger range |",
          "| --- | --- | --- | --- |"]
    for _, label, unit in G1_METRICS:
        m = res["metrics"][label]
        if m is None:
            L.append(f"| {label} | n/a | n/a | n/a |")
        else:
            L.append(f"| {label} ({unit}) | {_f(m['margin'])} | {_f(m['larger_range'])} | "
                     f"{'yes' if m['pass'] else 'no'} |")
    L += ["", "Context only (never changes the verdict):", ""]
    if res["context"]:
        L += ["| model | n seeds | pos mean (m) | pos range (m) | att mean (deg) | att range (deg) | eval runs |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, g in res["context"].items():
            runs = ", ".join(f"s{e.seed} `{e.run_id}`" for e in res["models"][name])
            L.append(f"| {name} | {g['pos_rmse']['n']} | {_f(g['pos_rmse']['mean'])} | {_f(g['pos_rmse']['range'])} | "
                     f"{_f(g['att_rms_deg']['mean'])} | {_f(g['att_rms_deg']['range'])} | {runs} |")
    else:
        L.append("- none present.")
    v = res["verdict"]
    L += ["", "## Verdict (preview, provisional)", "", f"**{v}**", "",
          "Status (D-033): the G1 rule is mechanical; this outcome is applied at once, with a 48 h overrule "
          "window. It is provisional: the confirmed verdict is L-22c, on the D-031 recipe (`g1long-*`).", ""]
    if v == "PASS":
        L.append("Consequence: provisional pass; nothing is triggered until L-22c confirms it.")
    elif v == "FAIL":
        failed = [label for label, m in res["metrics"].items() if m is None or not m["pass"]]
        L.append(f"Failed on: {', '.join(failed)}. Consequence: a preview fail starts only L-23's first diagnosis "
                 "(training budget); L-23 is already in progress and found the cause structural — see note "
                 "`notes/outputs/discussions/2026-11-09-g1-preview-diagnosis.md`. The written fallback (PredictiveGRU as "
                 "the learned model) is suspended pending D-036.")
    else:
        L.append(f"Consequence: none; the rule needs at least {G1_MIN_SEEDS} seeds per model "
                 f"(found jepa {res['n']['jepa']}, pred {res['n']['pred']}).")
    L += ["", CONFIRM_HEADING, "",
          "Pending L-22c: the same rule on L-07L's eval rows (`python3 -m latmpc.analysis.gates g1 "
          "--ckpt-contains g1long-`), written here with run IDs.", ""]
    return "\n".join(L)


def summary_line(res: dict) -> str:
    parts = []
    for _, label, unit in G1_METRICS:
        m = res["metrics"][label]
        parts.append(f"{label}: n/a" if m is None else
                     f"{label}: margin {m['margin']:.4f} {unit} vs larger range {m['larger_range']:.4f} {unit}")
    return (f"G1 ({res['ckpt_contains'] or 'all'}): {res['verdict']} (n jepa={res['n']['jepa']}, "
            f"pred={res['n']['pred']}; " + "; ".join(parts) + ")")


# --------------------------------------------------------------------------- G1 amendment (L-37, D-036 a)

AMEND_RULE = (
    "per mass tercile, collective response in [0.8, 1.25]; absolute mass slope < 0.3; sign agreement "
    ">= 95% (from `results/response`); 0 crashes in a 24-episode randomised closed-loop smoke "
    "(12 platforms x 2 references, hover warm start); then JEPA+P2 (`jepa_p2` rows) beats NominalPhysics at "
    "k = 20 and k = 60 by more than its seed range, on the metric D-039 names (D-039 = a: seed-mean position "
    "RMSE gated; attitude RMS reported, not gated). The response check is per seed, at k = 10 and k = 20, on "
    "the collective response (roll reported, not gated). The smoke runs per seed with the `mppi` block of "
    "`configs/data_5k.yaml`, a zero-latency clock and the hover warm start; a crash is a non-finite state or a "
    "breach of that config's `max_pos_err` (5 m) or `max_tilt_deg` (60 deg), as in L-23's smoke.")
AMEND_KS = (20, 60)
AMEND_REF = "nominal"
AMEND_RESP_KEYS = ("collective10", "collective20")
AMEND_ROLL_KEYS = ("roll5", "roll10")
AMEND_RATIO = (0.8, 1.25)
AMEND_SLOPE_MAX = 0.3
AMEND_SIGN_MIN = 0.95
AMEND_SMOKE_N = 24
AMEND_BEGIN = "<!-- g1amend (L-37): generated section, begin -->"
AMEND_END = "<!-- g1amend (L-37): generated section, end -->"


def _stem(ckpt: str) -> str:
    return Path(ckpt).stem


def check_response(rep: dict) -> dict:
    """The causal-soundness check of one ``response-*.json`` (L-37 rule; [assume] in the rendered text):
    each mass tercile's median collective ratio in [0.8, 1.25] and sign agreement >= 0.95, and the
    all-window mass slope |slope| < 0.3, at k = 10 and k = 20. Roll is reported only."""
    out = {"checks": [], "pass": True, "roll": [], "tercile_slope": {}}
    met = rep.get("metrics", {})
    for key in AMEND_RESP_KEYS:
        block = met.get(key)
        if not isinstance(block, dict) or "all" not in block:
            out["checks"].append((key, "all", "present", None, False))
            out["pass"] = False
            continue
        terc = [t for t in block if t != "all"]
        if len(terc) != 3:
            out["checks"].append((key, "terciles", "count == 3", len(terc), False))
            out["pass"] = False
        for t in terc:
            r, sa = block[t].get("ratio_median"), block[t].get("sign_agree")
            ok_r = r is not None and AMEND_RATIO[0] <= r <= AMEND_RATIO[1]
            ok_s = sa is not None and sa >= AMEND_SIGN_MIN
            out["checks"].append((key, t, f"ratio in [{AMEND_RATIO[0]}, {AMEND_RATIO[1]}]", r, ok_r))
            out["checks"].append((key, t, f"sign agreement >= {AMEND_SIGN_MIN}", sa, ok_s))
            out["tercile_slope"][(key, t)] = block[t].get("slope")
            out["pass"] &= ok_r and ok_s
        sl = block["all"].get("slope")
        ok_sl = sl is not None and abs(sl) < AMEND_SLOPE_MAX
        out["checks"].append((key, "all", f"|slope| < {AMEND_SLOPE_MAX}", sl, ok_sl))
        out["pass"] &= ok_sl
    for key in AMEND_ROLL_KEYS:
        for t, v in (met.get(key) or {}).items():
            out["roll"].append((key, t, v.get("ratio_median"), v.get("slope"), v.get("sign_agree")))
    return out


def check_smoke(rep: dict, model: str, expected_hash: str | None) -> tuple[bool, str | None]:
    """(valid, why not) for one ``smoke-*.json`` as a gate input."""
    if not rep.get("full"):
        return False, "partial run"
    if rep.get("n_episodes") != AMEND_SMOKE_N:
        return False, f"{rep.get('n_episodes')} episodes, not {AMEND_SMOKE_N}"
    if rep.get("warm_start") != "hover":
        return False, f"warm start {rep.get('warm_start')!r}, not hover"
    if rep.get("model") != model:
        return False, f"model {rep.get('model')!r}, not {model!r}"
    if expected_hash and rep.get("settings_hash") != expected_hash:
        return False, f"settings hash {rep.get('settings_hash')} != configs/data_5k.yaml's {expected_hash}"
    n_err = int((rep.get("crash_reasons") or {}).get("error", 0) or 0)
    if n_err > 0:
        # A harness exception is not a crash under the L-37 definition (non-finite state, pos or tilt
        # breach): the file is an invalid gate input (INSUFFICIENT), never a mechanical FAIL.
        return False, f"{n_err} episode(s) raised an exception (harness error, not a crash)"
    return True, None


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _expected_smoke_hash() -> str | None:
    try:
        from latmpc.analysis import smoke
        return smoke.settings_hash(smoke.load_settings(smoke.DEFAULT_CONFIG))
    except (OSError, KeyError, ValueError):
        return None


def evaluate_g1amend(mrows: Sequence[dict], *, ckpt_contains: str | None, model: str = "jepa_p2",
                     split: str = "test", base: Path = mf.EXPERIMENT_DIR,
                     response_dir: Path | None = None, smoke_dir: Path | None = None,
                     smoke_hash: str | None = "auto") -> dict:
    """Apply the amended G1 rule. Inputs: eval rows (manifest), ``response-<ckpt stem>.json`` and
    ``smoke-<ckpt stem>.json`` per gate-model seed."""
    response_dir = Path(response_dir) if response_dir else base / "results" / "response"
    smoke_dir = Path(smoke_dir) if smoke_dir else base / "results" / "smoke"
    if smoke_hash == "auto":
        smoke_hash = _expected_smoke_hash()
    by_id, models, lam_excluded, warns, dropped = _select(mrows, model, ckpt_contains, split, base)
    short = []
    for name in list(models):
        for e in list(models[name]):
            if any(ol.metric_at(e, key, k) is None for key, _, _ in G1_METRICS for k in AMEND_KS):
                models[name].remove(e)
                short.append(f"{name} eval {e.run_id}: no finite value at k = {' or '.join(map(str, AMEND_KS))}; excluded")
        if not models[name]:
            del models[name]
    gm, ref = models.get(model, []), models.get(AMEND_REF, [])
    missing: list[str] = []
    seeds = []
    for e in gm:
        st = _stem(e.ckpt)
        rp, sp = response_dir / f"response-{st}.json", smoke_dir / f"smoke-{st}.json"
        resp, smk = _read_json(rp), _read_json(sp)
        row = {"seed": e.seed, "eval": e.run_id, "stem": st, "response_file": rp.name, "smoke_file": sp.name,
               "response": None, "smoke": None, "smoke_crashes": None, "smoke_reasons": None}
        if resp is None:
            missing.append(f"seed {e.seed}: `{rp.name}` missing or unreadable")
        elif _stem(str(resp.get("ckpt", ""))) != st or resp.get("model") != model:
            missing.append(f"seed {e.seed}: `{rp.name}` is for ckpt {resp.get('ckpt')!r} / model "
                           f"{resp.get('model')!r}, not {st} / {model}")
        else:
            row["response"] = check_response(resp)
        if smk is None:
            missing.append(f"seed {e.seed}: `{sp.name}` missing or unreadable")
        else:
            ok, why = check_smoke(smk, model, smoke_hash)
            if not ok:
                missing.append(f"seed {e.seed}: `{sp.name}` not a valid gate input ({why})")
            else:
                row["smoke"] = smk["n_crashes"] == 0
                row["smoke_crashes"] = int(smk["n_crashes"])
                row["smoke_reasons"] = {k: v for k, v in sorted(smk.get("crash_reasons", {}).items()) if v}
        seeds.append(row)
    comp = {}
    for k in AMEND_KS:
        for key, label, unit in G1_METRICS:
            g = [ol.metric_at(e, key, k) for e in gm]
            n = [ol.metric_at(e, key, k) for e in ref]
            if g and n:
                gmean, nmean = sum(g) / len(g), sum(n) / len(n)
                rng = max(g) - min(g)
                comp[(k, label)] = {"unit": unit, "model_mean": gmean, "model_range": rng, "ref_mean": nmean,
                                    "ref_n": len(n), "margin": nmean - gmean, "pass": (nmean - gmean) > rng,
                                    "gated": label == "pos"}
            else:
                comp[(k, label)] = None
    reasons = []
    if len(gm) < G1_MIN_SEEDS:
        reasons.append(f"{len(gm)} `{model}` seeds (need {G1_MIN_SEEDS})")
    if not ref:
        reasons.append(f"no `{AMEND_REF}` eval")
    if missing:
        reasons.append("missing response or smoke inputs")
    if reasons:
        verdict = "INSUFFICIENT"
    else:
        resp_ok = all(s["response"]["pass"] for s in seeds)
        smoke_ok = all(s["smoke"] for s in seeds)
        cmp_ok = all(comp[(k, "pos")]["pass"] for k in AMEND_KS)
        verdict = "PASS" if (resp_ok and smoke_ok and cmp_ok) else "FAIL"
    context = {name: es for name, es in models.items() if name not in (model, AMEND_REF)}
    return {"verdict": verdict, "model": model, "models": models, "seeds": seeds, "comp": comp,
            "context": context, "missing": missing, "insufficient": reasons, "lam_excluded": sorted(lam_excluded),
            "warnings": warns + short, "dropped": dropped, "by_id": by_id, "ckpt_contains": ckpt_contains,
            "split": split, "response_dir": response_dir, "smoke_dir": smoke_dir, "smoke_hash": smoke_hash}


def _amend_cmd(cc: str | None, model: str, rule_only: bool = False) -> str:
    return ("python3 -m latmpc.analysis.gates g1amend" + (f" --ckpt-contains {cc}" if cc else "")
            + f" --model {model}" + (" --rule-only" if rule_only else ""))


def _amend_rule_lines(model: str) -> list[str]:
    lo, hi = AMEND_RATIO
    return [
        f"Amended G1 (WORKPLAN L-37, verbatim up to ASCII symbols, model `{model}`): {AMEND_RULE}", "",
        "As implemented in `latmpc/analysis/gates.py` (`g1amend`); [assume] marks a builder reading:", "",
        f"1. **Causal soundness, per seed** of `{model}`: `results/response/response-<ckpt stem>.json` "
        "(`python3 -m latmpc.analysis.response`), collective response at k = 10 and k = 20 "
        f"(`collective10`, `collective20`): in each of the three mass terciles the median ratio is in [{lo}, {hi}] "
        f"and the sign agreement is >= {AMEND_SIGN_MIN}; the mass slope over all windows has |slope| < "
        f"{AMEND_SLOPE_MAX}. [assume] The slope is the all-window one (L-23 step 3 reported one slope per model; "
        "per-tercile slopes span a third of the mass range and are reported only). Roll (`roll5`, `roll10`) is "
        "reported, not gated.",
        f"2. **Closed-loop smoke, per seed**: `results/smoke/smoke-<ckpt stem>.json` "
        "(`python3 -m latmpc.analysis.smoke --ckpt <ckpt>`): a full 24-episode run (12 platforms x 2 references) "
        "with the hover warm start and the settings of `configs/data_5k.yaml` (settings hash checked) has 0 "
        "crashes. Crash = non-finite state, position error > `max_pos_err` or tilt > `max_tilt_deg`, or an "
        "exception, at any executed tick.",
        f"3. **Comparison with NominalPhysics** (model `{AMEND_REF}`, the deterministic nominal eval): at k = "
        f"{' and k = '.join(map(str, AMEND_KS))}, margin = mean(`{AMEND_REF}`) - seed-mean(`{model}`) of the "
        f"`pos_rmse` curve must exceed the seed range (max - min) of `{model}` (strict), at both k (D-039 = a). "
        "Attitude (`att_rms_deg`) is computed the same way and reported, not gated. [assume] \"its seed range\" "
        f"is the range of `{model}`; with one nominal row the nominal range is 0.",
        f"- Rows: `kind=eval`, `--split test`, the checkpoint filter, one eval per (model, seed) with the latest run "
        f"winning (as G1); `{model}` evals count only when their train run says `lam_sig=0.08` (D-035, as L-22).",
        f"- **PASS** iff 1, 2 and 3 hold for every `{model}` seed. **INSUFFICIENT** if fewer than {G1_MIN_SEEDS} "
        f"`{model}` seeds, no `{AMEND_REF}` eval, or a seed's response or smoke file is missing or invalid. "
        "Otherwise **FAIL**. The PredictiveGRU is an open-loop baseline here (context only, not gated).",
    ]


def render_g1amend(res: dict | None, *, manifest_label: str, model: str, ckpt_contains: str | None,
                   rule_only: bool = False) -> str:
    """The marked ``g1.md`` section. ``rule_only``: the rule and the command, with the result pending."""
    L = [AMEND_BEGIN, "", "## Amended rule (L-37, D-036 a)", "",
         f"Generated by `{_amend_cmd(ckpt_contains, model, rule_only)}` from `{manifest_label}`; do not edit by "
         "hand. The rule is fixed by WORKPLAN L-37 and stated before any number; the result below it is computed "
         "by code. It replaces L-22's comparison with the PredictiveGRU under D-036 = (a).", "",
         "### Rule", ""] + _amend_rule_lines(model) + [""]
    if rule_only:
        L += ["### Result", "",
              "Pending L-22c. L-22c first runs the smoke on each `g1long-jepa_p2-s<s>` checkpoint and commits its "
              "output (`python3 -m latmpc.analysis.smoke --ckpt weights/ckpt/g1long-jepa_p2-s<s>.pt`, s = 0, 1, 2), "
              "then runs:", "",
              f"    {_amend_cmd('g1long-', model)}", "",
              "and records the verdict in the confirmed section with run IDs. No verdict is stated here.", "",
              "Harness check (L-37): the true-parameter oracle's smoke with the hover warm start and with the "
              "reference feed-forward warm start is in `results/smoke/smoke-oracle.md` and "
              "`results/smoke/smoke-oracle-ws_ref.md` (`python3 -m latmpc.analysis.smoke --ckpt oracle "
              "[--warm-start ref]`).", "",
              AMEND_END, ""]
        return "\n".join(L)
    by_id = res["by_id"]
    L += ["### Inputs", "",
          f"- Manifest `{manifest_label}`, checkpoint filter `--ckpt-contains {ckpt_contains}`, split `{res['split']}`.",
          f"- Response files from `{_rel(res['response_dir'])}`, smoke files from `{_rel(res['smoke_dir'])}`; "
          f"expected smoke settings hash `{res['smoke_hash']}`."]
    L.append("- Excluded by the `lam_sig=0.08` filter (D-035): " + (
        "; ".join(f"eval `{e}` (train `{t}`, lam_sig {v})" for e, t, v in res["lam_excluded"]) + "."
        if res["lam_excluded"] else "none."))
    L += [f"- {x}" for x in ol._dropped_lines(res["dropped"])]
    L += [f"- Warning: {w}" for w in res["warnings"]]
    L += [f"- Missing or invalid: {m}." for m in res["missing"]]
    L += ["", "| eval run | model | seed | train run | eval commit |", "| --- | --- | --- | --- | --- |"]
    for name in [model, AMEND_REF]:
        for e in res["models"].get(name, []):
            tr = e.train_run if e.train_run in by_id else (e.train_run or "none")
            L.append(f"| `{e.run_id}` | {name} | {e.seed} | `{tr}` | {_commit(by_id, e.run_id)} |")
    L += ["", "### Numbers", "", "1. Causal soundness (collective; per seed, tercile):", "",
          "| seed | response | k | tercile | median ratio | sign agree | ok | tercile slope (reported) |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in res["seeds"]:
        if s["response"] is None:
            L.append(f"| {s['seed']} | `{s['response_file']}` | - | - | missing | missing | - | - |")
            continue
        by = {}
        for key, t, what, v, ok in s["response"]["checks"]:
            by.setdefault((key, t), []).append((what, v, ok))
        for (key, t), items in by.items():
            if t == "all":
                continue
            r = next((v for w, v, _ in items if w.startswith("ratio")), None)
            sa = next((v for w, v, _ in items if w.startswith("sign")), None)
            L.append(f"| {s['seed']} | `{s['response_file']}` | {key[-2:]} | {t} | {_f(r)} | {_f(sa)} | "
                     f"{'yes' if all(ok for _, _, ok in items) else 'no'} | "
                     f"{_f(s['response']['tercile_slope'].get((key, t)))} |")
    L += ["", "| seed | k | all-window slope | abs slope < 0.3 |", "| --- | --- | --- | --- |"]
    for s in res["seeds"]:
        for key, t, what, v, ok in (s["response"] or {}).get("checks", []):
            if t == "all":
                L.append(f"| {s['seed']} | {key[-2:]} | {_f(v)} | {'yes' if ok else 'no'} |")
    L += ["", "Roll (reported, not gated): median ratio per tercile:", "",
          "| seed | k | tercile | median ratio | slope | sign agree |", "| --- | --- | --- | --- | --- | --- |"]
    for s in res["seeds"]:
        for key, t, r, sl, sa in (s["response"] or {}).get("roll", []):
            L.append(f"| {s['seed']} | {key} | {t} | {_f(r)} | {_f(sl)} | {_f(sa)} |")
    L += ["", "2. Closed-loop smoke (hover warm start, 24 episodes):", "",
          "| seed | smoke file | crashes | reasons | ok |", "| --- | --- | --- | --- | --- |"]
    for s in res["seeds"]:
        if s["smoke"] is None:
            L.append(f"| {s['seed']} | `{s['smoke_file']}` | missing or invalid | - | - |")
        else:
            rs = ", ".join(f"{k} {v}" for k, v in s["smoke_reasons"].items()) or "none"
            L.append(f"| {s['seed']} | `{s['smoke_file']}` | {s['smoke_crashes']} / {AMEND_SMOKE_N} | {rs} | "
                     f"{'yes' if s['smoke'] else 'no'} |")
    L += ["", f"3. Comparison with NominalPhysics (per seed, then the rule):", "",
          "| model | seed | k | pos RMSE (m) | att RMS (deg) | eval run |", "| --- | --- | --- | --- | --- | --- |"]
    for name in [model, AMEND_REF]:
        for e in res["models"].get(name, []):
            for k in AMEND_KS:
                L.append(f"| {name} | {e.seed} | {k} | {_f(ol.metric_at(e, 'pos_rmse', k))} | "
                         f"{_f(ol.metric_at(e, 'att_rms_deg', k))} | `{e.run_id}` |")
    L += ["", f"| k | metric | {model} seed mean | {model} seed range | {AMEND_REF} mean (n) | margin | margin > range | gated |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in AMEND_KS:
        for _, label, unit in G1_METRICS:
            c = res["comp"][(k, label)]
            if c is None:
                L.append(f"| {k} | {label} | n/a | n/a | n/a | n/a | n/a | {'yes' if label == 'pos' else 'no (reported)'} |")
            else:
                L.append(f"| {k} | {label} ({unit}) | {_f(c['model_mean'])} | {_f(c['model_range'])} | "
                         f"{_f(c['ref_mean'])} ({c['ref_n']}) | {_f(c['margin'])} | {'yes' if c['pass'] else 'no'} | "
                         f"{'yes' if c['gated'] else 'no (reported)'} |")
    L += ["", "Context only (never changes the verdict), seed means at k = 20 / 60:", ""]
    if res["context"]:
        L += ["| model | n | pos k=20 (m) | pos k=60 (m) | att k=20 (deg) | att k=60 (deg) |",
              "| --- | --- | --- | --- | --- | --- |"]
        for name, es in res["context"].items():
            cells = []
            for key in ("pos_rmse", "att_rms_deg"):
                for k in AMEND_KS:
                    v = [ol.metric_at(e, key, k) for e in es]
                    cells.append(_f(sum(v) / len(v)))
            L.append(f"| {name} | {len(es)} | " + " | ".join(cells) + " |")
    else:
        L.append("- none present.")
    v = res["verdict"]
    L += ["", "### Verdict (computed by the command above)", "", f"**{v}**", ""]
    if v == "INSUFFICIENT":
        L.append("Why: " + "; ".join(res["insufficient"]) + ". No verdict until the inputs exist.")
    else:
        failed = []
        if not all(s["response"]["pass"] for s in res["seeds"]):
            failed.append("causal soundness (" + ", ".join(f"seed {s['seed']}" for s in res["seeds"]
                                                         if not s["response"]["pass"]) + ")")
        if not all(s["smoke"] for s in res["seeds"]):
            failed.append("closed-loop smoke (" + ", ".join(f"seed {s['seed']}" for s in res["seeds"]
                                                          if not s["smoke"]) + ")")
        for k in AMEND_KS:
            if not res["comp"][(k, "pos")]["pass"]:
                failed.append(f"position RMSE vs NominalPhysics at k = {k}")
        if failed:
            L.append("Failed on: " + "; ".join(failed) + ".")
    L += ["", "Status: computed output of the amended rule. The confirmed G1 verdict is recorded by L-22c in its own "
          "section (D-033: mechanical, applied at once, 48 h overrule window); this section alone is not it.", "",
          AMEND_END, ""]
    return "\n".join(L)


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(mf.EXPERIMENT_DIR))
    except ValueError:
        return Path(p).name


def _splice_marked(text: str, section: str, begin: str, end: str) -> str | None:
    """Replace the ``begin``..``end`` block of ``text`` by ``section``; None when the markers are absent."""
    if begin in text and end in text:
        i = text.index(begin)
        j = text.index(end) + len(end)
        tail = text[j:]
        if tail.startswith("\n"):
            tail = tail[1:]
        return text[:i] + section + tail
    return None


def _append(text: str, section: str) -> str:
    sep = "" if not text else ("\n" if text.endswith("\n") else "\n\n")
    return text + sep + section


def _section_of(text: str, begin: str, end: str) -> str | None:
    if begin in text and end in text:
        i = text.index(begin)
        j = text.index(end) + len(end)
        return text[i:j] + "\n"
    return None


def splice_section(text: str, section: str) -> str:
    """Replace the marked g1amend section in ``text`` (or append it after one blank line)."""
    out = _splice_marked(text, section, AMEND_BEGIN, AMEND_END)
    return _append(text, section) if out is None else out


def amend_section_of(text: str) -> str | None:
    return _section_of(text, AMEND_BEGIN, AMEND_END)


_NEXT_BLOCK = re.compile(r"^(?:<!-- |# |## )", re.M)


def splice_confirm(text: str, section: str) -> str:
    """Put the marked confirmed section into ``text``: replace the marked block; else replace the
    unmarked ``## Confirmed verdict (L-22c)`` block (up to the next marker or level-1/2 heading);
    else append. Nothing outside that block changes."""
    out = _splice_marked(text, section, CONFIRM_BEGIN, CONFIRM_END)
    if out is not None:
        return out
    m = re.search("^" + re.escape(CONFIRM_HEADING) + "$", text, re.M)
    if m is None:
        return _append(text, section)
    nxt = _NEXT_BLOCK.search(text, m.end())
    j = nxt.start() if nxt else len(text)
    tail = text[j:]
    return text[:m.start()] + section + ("\n" + tail if tail else "")


def confirm_section_of(text: str) -> str | None:
    return _section_of(text, CONFIRM_BEGIN, CONFIRM_END)


def _confirm_cmd(cc: str | None, model: str) -> str:
    return ("python3 -m latmpc.analysis.gates g1confirm" + (f" --ckpt-contains {cc}" if cc else "")
            + f" --model {model}")


def _seed_mean(es, key: str, k: int) -> float | None:
    v = [ol.metric_at(e, key, k) for e in es]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def l22_rule_on(res: dict, model: str) -> dict | None:
    """L-22's original comparison (k = 60, both metrics, margin > larger seed range) applied to
    ``model`` vs ``pred``; context only, never the verdict. None without both models."""
    gm, pr = res["models"].get(model, []), res["models"].get("pred", [])
    if not gm or not pr:
        return None
    out = {}
    for key, label, unit in G1_METRICS:
        g, p = _metric_summary(gm, key), _metric_summary(pr, key)
        if not g["n"] or not p["n"]:
            return None
        margin, larger = p["mean"] - g["mean"], max(g["range"], p["range"])
        out[label] = {"unit": unit, "margin": margin, "larger_range": larger, "pass": margin > larger}
    out["pass"] = all(out[label]["pass"] for _, label, _ in G1_METRICS)
    return out


def _rel_to(p: Path, base: Path | None) -> str:
    if base is not None:
        try:
            return Path(p).resolve().relative_to(Path(base).resolve()).as_posix()
        except ValueError:
            pass
    return _rel(p)


def render_g1confirm(res: dict, *, manifest_label: str, model: str, ckpt_contains: str | None,
                     base: Path | None = None) -> str:
    """The marked confirmed-verdict section, computed from :func:`evaluate_g1amend` (D-036 = a).
    File paths are shown relative to ``base`` (the manifest's directory) when they lie under it."""
    by_id, v = res["by_id"], res["verdict"]
    resp_dir, smoke_dir = _rel_to(res["response_dir"], base), _rel_to(res["smoke_dir"], base)
    L = [CONFIRM_BEGIN, "", CONFIRM_HEADING, "",
         f"Generated by `{_confirm_cmd(ckpt_contains, model)}` from `{manifest_label}`; do not edit by hand. "
         "It applies the same evaluation as the amended section below (`evaluate_g1amend`).", "",
         f"- Rule in force: the L-37 amended G1 rule (D-036 = a), with D-039 = a: position RMSE vs "
         f"NominalPhysics gated at k = {' and k = '.join(map(str, AMEND_KS))}, attitude reported, not gated; "
         f"causal soundness and the 0-crash closed-loop smoke per seed. Gate model `{model}`, reference "
         f"`{AMEND_REF}`. L-22's original comparison with the PredictiveGRU is not the rule in force.",
         f"- Checkpoint family `--ckpt-contains {ckpt_contains}`, split `{res['split']}`.", "",
         f"**Verdict: {v}**", ""]
    L += ["Runs used (eval run, model, seed, train run, eval commit, response file, smoke file):", "",
          "| eval run | model | seed | train run | eval commit | response | smoke |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    seed_row = {s["eval"]: s for s in res["seeds"]}
    for name in [model, AMEND_REF]:
        for e in res["models"].get(name, []):
            tr = f"`{e.train_run}`" if e.train_run in by_id else "-"
            s = seed_row.get(e.run_id)
            rf = f"`{resp_dir}/{s['response_file']}`" if s else "-"
            sf = f"`{smoke_dir}/{s['smoke_file']}`" if s else "-"
            L.append(f"| `{e.run_id}` | {name} | {e.seed} | {tr} | {_commit(by_id, e.run_id)} | {rf} | {sf} |")
    if res["missing"]:
        L += [""] + [f"- Missing or invalid: {m}." for m in res["missing"]]
    if res["seeds"]:
        resp = [s for s in res["seeds"] if s["response"] is not None]
        smk = [s for s in res["seeds"] if s["smoke"] is not None]
        L += ["", f"- Causal soundness: {sum(s['response']['pass'] for s in resp)} / {len(res['seeds'])} seeds pass. "
              f"Closed-loop smoke: {sum(bool(s['smoke']) for s in smk)} / {len(res['seeds'])} seeds with 0 crashes "
              "(" + ", ".join(f"s{s['seed']} " + (f"{s['smoke_crashes']}/{AMEND_SMOKE_N}" if s["smoke"] is not None
                                                  else "missing") for s in res["seeds"]) + ")."]
    pos = []
    att = []
    for k in AMEND_KS:
        c = res["comp"].get((k, "pos"))
        pos.append(f"k = {k}: n/a" if c is None else
                   f"k = {k}: margin {_f(c['margin'])} m vs `{model}` seed range {_f(c['model_range'])} m "
                   f"({'pass' if c['pass'] else 'fail'})")
        a = res["comp"].get((k, "att"))
        att.append(f"k = {k}: n/a" if a is None else
                   f"k = {k}: `{model}` {_f(a['model_mean'])} deg vs `{AMEND_REF}` {_f(a['ref_mean'])} deg, "
                   f"margin {_f(a['margin'])} deg vs range {_f(a['model_range'])} deg")
    L += ["- Position (gated), margin = mean(`nominal`) - seed-mean(`" + model + "`): " + "; ".join(pos) + ".",
          "- Attitude (reported, not gated; D-039 = a): " + "; ".join(att) + "."]
    ctx = []
    for name in ("pred", "pred_phys"):
        es = res["models"].get(name)
        if es:
            ctx.append(f"`{name}` {_f(_seed_mean(es, 'pos_rmse', G1_K))} m / "
                       f"{_f(_seed_mean(es, 'att_rms_deg', G1_K))} deg (n = {len(es)})")
    gm = res["models"].get(model, [])
    if gm:
        ctx.append(f"`{model}` {_f(_seed_mean(gm, 'pos_rmse', G1_K))} m / "
                   f"{_f(_seed_mean(gm, 'att_rms_deg', G1_K))} deg (n = {len(gm)})")
    l22 = l22_rule_on(res, model)
    if l22 is None:
        l22_line = f"L-22's original rule (vs the PredictiveGRU) cannot be applied to `{model}` here (missing rows)."
    else:
        l22_line = (f"Under L-22's original rule (vs the PredictiveGRU, k = {G1_K}, both metrics), `{model}` would "
                    + ("pass" if l22["pass"] else "not pass") + " (" + "; ".join(
                        f"{lab} margin {_f(l22[lab]['margin'])} {l22[lab]['unit']} vs larger range "
                        f"{_f(l22[lab]['larger_range'])} {l22[lab]['unit']}" for _, lab, _ in G1_METRICS) + ").")
    L += [f"- Context only (never changes the verdict), seed means at k = {G1_K} (pos / att): "
          + ("; ".join(ctx) if ctx else "none present") + ". " + l22_line]
    # Plain-language caveats (L-22c critic): what the gated margins do not show.
    cav = []
    a60 = res["comp"].get((G1_K, "att"))
    if a60 is not None and a60["margin"] < 0 and a60["ref_mean"]:
        cav.append(f"at k = {G1_K} `{model}` is worse than `{AMEND_REF}` on attitude "
                   f"({_f(a60['model_mean'])} vs {_f(a60['ref_mean'])} deg, "
                   f"{100 * -a60['margin'] / a60['ref_mean']:.0f}% worse; not gated under D-039 = a)")
    if l22 is not None:
        worse = [lab for _, lab, _ in G1_METRICS if l22[lab]["margin"] < 0]
        if worse:
            cav.append(f"`{model}` is worse than the PredictiveGRU (`pred`, open loop) on "
                       + " and ".join(worse) + f" at k = {G1_K}; the GRU is not gated because it ignores "
                       "collective thrust and crashed 24/24 in closed-loop MPPI (L-23)")
    if res["models"].get(AMEND_REF) is not None and len(res["models"].get(AMEND_REF) or []) == 1:
        cav.append(f"`{AMEND_REF}` is deterministic (one row), so only the `{model}` seed range enters the margin test (L-37)")
    if cav:
        L += ["- Caveats: " + "; ".join(cav) + "."]
    L += [""]
    if v == "PASS":
        L.append(f"Consequence: JEPA+P2 is the learned model from L-11 on (gate model `{model}`).")
    elif v == "FAIL":
        causal_ok = all(s["response"]["pass"] for s in res["seeds"])
        rec = ("JEPA+P2 (the causal check passed)" if causal_ok
               else "NominalPhysics + mass estimate (L-42), because the causal check failed")
        L.append("Consequence (D-036 = a, FAIL branch): a science call on which model plans, JEPA+P2 vs "
                 f"NominalPhysics + mass estimate (L-42). Recommendation: {rec}.")
    else:
        L.append("Why: " + "; ".join(res["insufficient"]) + ". INSUFFICIENT: no confirmed verdict and no "
                 "consequence; nothing else changes until the inputs exist.")
    if v != "INSUFFICIENT":
        L += ["", "Status (D-033): mechanical gate, applied at once, 48 h overrule window; the decision row is "
              "posted by the build."]
    L += ["", CONFIRM_END, ""]
    return "\n".join(L)


def summary_line_amend(res: dict) -> str:
    parts = []
    for k in AMEND_KS:
        c = res["comp"][(k, "pos")]
        parts.append(f"pos k={k}: n/a" if c is None else
                     f"pos k={k}: margin {c['margin']:.4f} m vs range {c['model_range']:.4f} m")
    resp = [s for s in res["seeds"] if s["response"] is not None]
    smk = [s for s in res["seeds"] if s["smoke"] is not None]
    return (f"G1 amended ({res['ckpt_contains'] or 'all'}, {res['model']}): {res['verdict']} "
            f"(seeds {len(res['seeds'])}; response pass {sum(s['response']['pass'] for s in resp)}/{len(resp)}; "
            f"smoke 0-crash {sum(bool(s['smoke']) for s in smk)}/{len(smk)}; " + "; ".join(parts) + ")")


def _label(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(mf.EXPERIMENT_DIR))
    except ValueError:
        return path.name


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="gate", required=True)
    g1 = sub.add_parser("g1", help="G1 model gate (L-22)")
    g1.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST))
    g1.add_argument("--ckpt-contains", required=True, help="checkpoint family, e.g. g1cpu- or g1long-")
    g1.add_argument("--out", default=str(mf.EXPERIMENT_DIR / "results" / "g1.md"))
    ga = sub.add_parser("g1amend", help="G1 amendment (L-37, D-036 a): its section of --out only")
    ga.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST))
    ga.add_argument("--ckpt-contains", required=True, help="checkpoint family, e.g. g1long-")
    ga.add_argument("--model", default="jepa_p2", help="gate model (L-37: jepa_p2)")
    ga.add_argument("--response-dir", default=None, help="default <manifest dir>/results/response")
    ga.add_argument("--smoke-dir", default=None, help="default <manifest dir>/results/smoke")
    ga.add_argument("--rule-only", action="store_true", help="write the rule and the pending result only")
    ga.add_argument("--out", default=str(mf.EXPERIMENT_DIR / "results" / "g1.md"))
    gc = sub.add_parser("g1confirm", help="G1 confirmed verdict (L-22c, amended rule): its section of --out only")
    gc.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST))
    gc.add_argument("--ckpt-contains", required=True, help="checkpoint family, e.g. g1long-")
    gc.add_argument("--model", default="jepa_p2", help="gate model (L-37: jepa_p2)")
    gc.add_argument("--response-dir", default=None, help="default <manifest dir>/results/response")
    gc.add_argument("--smoke-dir", default=None, help="default <manifest dir>/results/smoke")
    gc.add_argument("--out", default=str(mf.EXPERIMENT_DIR / "results" / "g1.md"))
    a = ap.parse_args(argv)
    try:
        man = Path(a.manifest)
        if not man.exists():
            raise FileNotFoundError(f"manifest {man} not found")
        out = Path(a.out)
        old = out.read_text(encoding="utf-8") if out.exists() else ""
        if a.gate == "g1":
            mrows = mf.read_manifest(man)
            res = evaluate_g1(mrows, ckpt_contains=a.ckpt_contains, base=man.resolve().parent)
            text = render_g1(res, manifest_label=_label(man))
            keep_c = confirm_section_of(old)      # the L-22c section survives a G1 re-run
            if keep_c:
                text = splice_confirm(text, keep_c)
            keep = amend_section_of(old)          # the L-37 section survives a G1 re-run
            if keep:
                text = splice_section(text, keep)
            line = summary_line(res)
        elif a.gate == "g1confirm":
            mrows = mf.read_manifest(man)
            res = evaluate_g1amend(mrows, ckpt_contains=a.ckpt_contains, model=a.model,
                                   base=man.resolve().parent, response_dir=a.response_dir, smoke_dir=a.smoke_dir)
            section = render_g1confirm(res, manifest_label=_label(man), model=a.model,
                                       ckpt_contains=a.ckpt_contains, base=man.resolve().parent)
            text = splice_confirm(old, section)
            line = "G1 confirmed (L-22c, amended rule): " + summary_line_amend(res)
        else:
            if a.rule_only:
                res = None
                section = render_g1amend(None, manifest_label=_label(man), model=a.model,
                                         ckpt_contains=a.ckpt_contains, rule_only=True)
                line = f"G1 amended: rule written, result pending ({a.model})"
            else:
                mrows = mf.read_manifest(man)
                res = evaluate_g1amend(mrows, ckpt_contains=a.ckpt_contains, model=a.model,
                                       base=man.resolve().parent, response_dir=a.response_dir,
                                       smoke_dir=a.smoke_dir)
                section = render_g1amend(res, manifest_label=_label(man), model=a.model,
                                         ckpt_contains=a.ckpt_contains)
                line = summary_line_amend(res)
            text = splice_section(old, section)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"gates {a.gate}: error: {exc}", file=sys.stderr)
        return 1
    print(line)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
