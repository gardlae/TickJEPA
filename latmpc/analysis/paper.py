"""Paper generators (results-registry.yaml), called by paper/tools/gen_results.py.

Signatures: number ``fn(rows, rid) -> (value_str, [run_id, ...])``; figure
``fn(rows, rid, out_pdf) -> [run_id, ...]``; table ``fn(rows, rid, out_tex_path) -> [run_id, ...]``.
``rows`` are manifest rows (dicts of strings) already filtered by the registry query. Every
generator returns the run_ids it used and raises ValueError when the rows cannot support a value.
Import-light: numpy only at import; matplotlib is imported inside the figure generators.
"""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

import numpy as np
from collections import Counter

from latmpc.analysis import timing_card as tc


def timing_card_table(rows, rid, out_tex_path) -> list[str]:
    """``tab_timing_card``: write the booktabs timing card, compacted to its key cells; return the manifest
    run_ids it used.

    The full card (every S, U, what and precision) is released as data. The paper's table keeps, per
    configuration (mode, backend, precision, CUDA graphs) of the planning model, the ``plan`` call at one
    horizon (the most common U): p50 at the smallest S of the card, p50 and p95 at the largest S, the
    energy per call at the largest S and the configuration's idle power. Modes that differ by a clock
    setting (``+jetson_clocks``) are separate rows, never pooled."""
    table = tc.build_table(rows)
    if not table:
        raise ValueError(f"{rid}: no usable kind=timing rows")
    planning = [t for t in table if t["model"].startswith("jepa_p2")] or table
    plan = [t for t in planning if t["what"] == "plan"] or planning
    us = Counter(t["U"] for t in plan)
    u = max(us, key=lambda k: (us[k], -k))
    plan = [t for t in plan if t["U"] == u]
    by_conf: dict[tuple, set] = {}
    for t in plan:
        by_conf.setdefault((t["mode"], t["backend"], t["precision"], t["graphs"]), set()).add(t["S"])
    shared = set.intersection(*by_conf.values()) if by_conf else set()   # S values every configuration has
    if not shared:
        cover = Counter(t["S"] for t in plan)
        shared = {S for S, n in cover.items() if n >= max(1, len(by_conf) // 2)} or set(cover)
    s_lo, s_hi = min(shared), max(shared)
    conf: dict[tuple, dict] = {}
    for t in plan:
        key = (t["mode"], t["backend"], t["precision"], t["graphs"])
        c = conf.setdefault(key, {"idle_w": t["idle_w"], "ids": []})
        if t["S"] == s_lo:
            c["lo"] = t
        if t["S"] == s_hi:
            c["hi"] = t
        c["ids"] += [i for i in (t["run_id"], t["idle_run_id"]) if i]
    head = ["mode", "backend", "prec.", "graphs", rf"p50 (ms), $S={s_lo}$", rf"p50 (ms), $S={s_hi}$",
            rf"p95 (ms), $S={s_hi}$", r"$\Lambda_{100}$", rf"J/call, $S={s_hi}$", "idle W"]
    lines = [r"\begin{tabular}{llllrrrrrr}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    used: list[str] = []
    for key in sorted(conf):
        c = conf[key]
        lo, hi = c.get("lo"), c.get("hi")
        f = lambda t, k, nd=1: "" if t is None or t.get(k) is None else f"{t[k]:.{nd}f}"
        lines.append(" & ".join(tc._tex(x) for x in [key[0], key[1], key[2], "yes" if key[3] else "no"]) + " & "
                     + " & ".join([f(lo, "p50_ms"), f(hi, "p50_ms"), f(hi, "p95_ms"), f(hi, "lambda_100hz", 2),
                                   f(hi, "j_per_call", 3), "" if c["idle_w"] is None else f"{c['idle_w']:.2f}"]) + r" \\")
        used += [i for i in c["ids"] if i not in used]
    lines += [r"\midrule", rf"\multicolumn{{{len(head)}}}{{l}}{{Planning call of the planning model at $U={u}$; "
              r"$\Lambda_{100}$ is p95 over the 10\,ms period. Back-to-back calls: live rows define $\Lambda$.} \\",
              r"\bottomrule", r"\end{tabular}", ""]
    out = Path(out_tex_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    return used


# --------------------------------------------------------------------------- L-07a open-loop (G1)


# L-42b, D-056 (a): the paper's open-loop numbers cite one training recipe, the 5080 full recipe
# (checkpoints ``weights/ckpt/g1gpu-<model>-s<seed>.pt``). An eval whose checkpoint file name names another
# G1 recipe (``g1<recipe>-``, e.g. the CPU recipe ``g1long-``, on which G1 was confirmed) is dropped before
# the latest-run rule and counted in tab_openloop's footer as CPU-recipe G1 evidence; the CPU preview
# (``g1cpu-``) stays excluded and uncounted, as before. Checkpoint-free models (openloop.NO_CKPT_MODELS:
# config.ckpt equals the model name) belong to no recipe and are kept.
# [assume] a checkpoint whose file name names no G1 recipe (hand-named or synthetic, e.g. ``x.pt``) is kept;
# the tracked manifest has none (tests/test_l42b_recipe.py checks it).
OPENLOOP_RECIPE = "g1gpu-"
OPENLOOP_RECIPE_LABEL = "5080 full recipe"
_G1_RECIPE = re.compile(r"^g1[a-z0-9]*-")


def _ckpt_of(row) -> str | None:
    """config.ckpt from an eval row's results JSON; None when it cannot be read (openloop drops the row)."""
    import json
    from latmpc.analysis import openloop as ol

    rp = ol.results_path(row.get("notes", ""))
    try:
        return str(json.loads(rp.read_text(encoding="utf-8"))["config"].get("ckpt", "")) if rp else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def recipe_split(rows):
    """Eval rows -> (kept, other): ``other`` holds the evals of another G1 recipe than OPENLOOP_RECIPE
    (the CPU preview excluded from both lists' count: it is dropped later by the preview filter)."""
    from latmpc.analysis import openloop as ol

    kept, other = [], []
    for r in rows:
        ck = _ckpt_of(r) if r.get("kind") == "eval" else None
        name = Path(ck).name if ck else ""
        if ck is None or ck in ol.NO_CKPT_MODELS or not _G1_RECIPE.match(name) \
                or name.startswith(OPENLOOP_RECIPE) or ol.is_preview(ck):
            kept.append(r)
        else:
            other.append(r)
    return kept, other


def _openloop_models(rows, rid, *, with_other: bool = False):
    """Eval rows -> {model: [Entry]} of OPENLOOP_RECIPE (plus checkpoint-free models), the CPU preview
    dropped (openloop.py [assume]). ``with_other`` also returns the other recipes' eval rows."""
    from latmpc.analysis import openloop as ol

    kept, other = recipe_split(rows)
    entries, _ = ol.load_entries(kept, exclude_preview=True, split="test")
    models = ol.by_model(entries)
    if not models:
        raise ValueError(f"{rid}: no usable {OPENLOOP_RECIPE.rstrip('-')} or checkpoint-free kind=eval rows "
                         f"(results JSON missing, preview-only or another recipe: {len(other)} rows)")
    return (ol, models, other) if with_other else (ol, models)


def _tex_pm(m, s, prec: int = 3) -> str:
    if m is None:
        return "--"
    return f"${m:.{prec}g} \\pm {s:.{prec}g}$" if s is not None else f"${m:.{prec}g}$"


def openloop_table(rows, rid, out_tex_path) -> list[str]:
    """``tab_openloop``: booktabs fragment, one row per model, k = 60, mean +- std over seeds."""
    ol, models, other = _openloop_models(rows, rid, with_other=True)
    k = 60
    lines = ["% GENERATED by latmpc.analysis.paper.openloop_table; do not edit.",
             "\\begin{tabular}{lrrrrr}", "\\toprule",
             f"Model & Seeds & Pos.\\ RMSE (m) & Att.\\ RMS (deg) & CR$_{{{k}}}$ & ER$_{{{k}}}$ \\\\", "\\midrule"]
    used: list[str] = []
    for name, es in models.items():
        cells = []
        for key in ("pos_rmse", "att_rms_deg", "CR", "ER"):
            m, s, _n, runs = ol.stat_at(es, key, k)
            cells.append(_tex_pm(m, s))
            used += runs
        label = "\\texttt{" + name.replace("_", "\\_") + "}"
        lines.append(f"{label} & {len(es)} & " + " & ".join(cells) + " \\\\")
    if not used:
        raise ValueError(f"{rid}: no cell has data")
    rec = OPENLOOP_RECIPE.rstrip("-")
    foot = f"Trained models: {OPENLOOP_RECIPE_LABEL} (\\texttt{{{rec}}}); nominal models have no checkpoint."
    if other:
        names = ", ".join(sorted({_G1_RECIPE.match(Path(_ckpt_of(r)).name).group(0).rstrip("-") for r in other}))
        foot += f" {len(other)} eval{'s' if len(other) != 1 else ''} of other recipes (\\texttt{{{names}}}) excluded"
        foot += ("; the CPU-recipe \\texttt{g1long} evals are G1 evidence, not tabulated." if "g1long" in names
                 else ".")
    # a wrapping p{} cell (critic, L-42b): an l cell widened the table to ~690pt and halved its scale
    # (raw count of other-recipe eval rows; equals the deduplicated count on the tracked manifest)
    lines += ["\\midrule", f"\\multicolumn{{6}}{{p{{11cm}}}}{{\\footnotesize {foot}}} \\\\", "\\bottomrule", "\\end{tabular}"]
    out = Path(out_tex_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sorted(set(used))


def openloop_pos_k60(rows, rid) -> tuple[str, list[str]]:
    """``openloop_*_pos_k60``: position RMSE at k = 60 (m), mean over seeds (+- std if >= 2)."""
    ol, models = _openloop_models(rows, rid)
    if len(models) != 1:
        raise ValueError(f"{rid}: expected one model, got {sorted(models)} (fix the registry query)")
    es = next(iter(models.values()))
    m, s, _n, runs = ol.stat_at(es, "pos_rmse", 60)
    if m is None:
        raise ValueError(f"{rid}: no pos_rmse at k = 60")
    return (f"${m:.3g} \\pm {s:.2g}$" if s is not None else f"{m:.3g}"), sorted(runs)


# --------------------------------------------------------------------------- L-29: L-16 generators
#
# Numbers: ``fn(rows, rid) -> (value_str, [run_id, ...])``; figures: ``fn(rows, rid, out_pdf)``;
# tables: ``fn(rows, rid, out_tex)``. Each one calls the L-16a/L-16b modules (envelope, ranking,
# crossover, energy, figures) and raises ValueError when the rows cannot support the value.
# matplotlib is imported only inside the figure generators.

PRIMARY_DEVICE = "orin-nano"
# [assume] The paper's ranking (L2) is judged against the LIVE rows of one device. When LIVE rows
# span several devices, they are pinned to PRIMARY_DEVICE (proxy rows are kept, ranking.match_rows);
# the envelope figure holds this device out.
REFERENCE_CLOCK = "LIVE"
# [assume, to be fixed by PREREG] The "Fixed" baseline of the policy table is, per (device, power
# mode), the single Fixed(S, U) present in the rows (miss policy shift, uncontended, LIVE). When a
# (device, mode) holds several Fixed settings (e.g. an S sweep), the generators raise unless
# FIXED_BASELINE pins one, e.g. (256, 10) as in configs/orin/live_*.yaml.
FIXED_BASELINE: tuple | None = None
MISS_POLICY = "shift"
UNCONTENDED = ("", "none")     # "" is the runtime default (loop.run_episode)
GAP_POLICIES = ("anytime", "feedback")
# crossover bootstrap: the module defaults (fixed RNG seed -> identical values on every call)
N_BOOT = 2000
BOOT_SEED = 0
PRECISIONS = ("fp32", "fp16", "int8")
_PREC_RE = re.compile(r"-(fp32|fp16|int8)$")
CONFIRMATORY = "confirmatory"
NO_CONFIRMATORY = "no confirmatory rows (PREREG not frozen; pre-freeze rows are exploratory, D-046)"


def confirmatory(rows, rid) -> list:
    """The rows whose notes carry ``phase=confirmatory`` (set by the frozen PREREG configs, L-13/L-15).
    Every L1-L6 generator below reads its rows through this, so a pre-freeze row (exploratory, D-046: the
    shakedown, the P-04 grid, smoke runs) never reaches a bet's number, figure or table. Exempt: the
    open-loop G1 entries (eval rows), the timing card (calibration data) and the L-44 shakedown entries
    (exploratory by design, captioned so). ValueError when no row is left, so the entry stays TBD."""
    out = [r for r in rows if tc.parse_notes(r.get("notes", "")).get("phase") == CONFIRMATORY]
    if not out:
        raise ValueError(f"{rid}: {NO_CONFIRMATORY}")
    return out


def model_family(name: str) -> str:
    """Model family of a manifest ``model`` label: ONNX/TRT exports are named
    ``<model.name>-<ckpt stem>-<hash8>[-trt-<precision>|-ort]`` (runtime/model_factory.py), and
    model names themselves never contain ``-`` (jepa, jepa_p2, pred, pred_phys, nominal, exact),
    so the family is the part before the first ``-``. Precision is :func:`precision_of`."""
    return (name or "").split("-", 1)[0]


def _pick_family(families, rid):
    from latmpc.analysis import crossover as xo

    fams = sorted(set(families))
    if not fams:
        raise ValueError(f"{rid}: no model rows")
    try:
        return fams[0] if len(fams) == 1 else xo.pick_jepa(fams)
    except ValueError as e:
        raise ValueError(f"{rid}: {e}") from e


def _one_precision(precs, rid, what: str) -> str:
    """fp32 if present, else the only precision present; ValueError if ambiguous."""
    ps = sorted(set(precs))
    if "fp32" in ps:
        return "fp32"
    if len(ps) == 1:
        return ps[0]
    raise ValueError(f"{rid}: {what}: no fp32 rows and several precisions {ps}: ambiguous")


def _fnum(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _fin(v) -> bool:
    return v is not None and v == v and math.isfinite(v)


def _num(v, nd: int = 3) -> str:
    return f"{v:.{nd}f}" if _fin(v) else "--"


def _pct(v, nd: int = 0) -> str:
    return f"{100 * v:.{nd}f}\\%"


def _texs(s: str) -> str:
    return s.replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def _write_tex(out_tex_path, lines) -> None:
    out = Path(out_tex_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _no_minor_labels(ax) -> None:
    from matplotlib.ticker import NullFormatter
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())


def _place(written: list, out_pdf) -> None:
    """figures.* write ``<dir>/<name>.pdf``; move it to the registry's path if the names differ."""
    out = Path(out_pdf)
    if written[0].resolve() != out.resolve():
        os.replace(written[0], out)


# ---- envelope (PL1, PL2)

def _envelope_rows(rows, rid, surface: str = "failure_aware"):
    """LIVE episode rows of one model family ([assume] one family per surface, D-036: JEPA + P2;
    picked with crossover.pick_jepa over families, so TRT/ORT exports of it are kept).
    [assume] All precisions of the family are pooled: L6 claims they share the surface at their
    own B; fig_precision tests that. Needs >= 2 devices.

    ``surface`` (L-53): ``failure_aware`` (primary; envelope.failure_aware_rows: every episode kept,
    a crash at the 5 m penalty) or ``survivor`` (sensitivity; envelope.survivors, the crash rate apart).
    The family is picked over every loadable row, so both surfaces describe the same model."""
    from latmpc.analysis import envelope as env

    from latmpc import manifest as mf

    ers, _ = env.load_episode_rows(confirmatory(rows, rid), clock=REFERENCE_CLOCK, trace_base=mf.EXPERIMENT_DIR,
                                   target=env.FA_TARGET)
    if not ers:
        raise ValueError(f"{rid}: no usable {REFERENCE_CLOCK} episode rows")
    model = _pick_family([model_family(r.model) for r in ers], rid)
    if surface == "survivor":
        ers, _ = env.load_episode_rows(confirmatory(rows, rid), clock=REFERENCE_CLOCK,
                                       trace_base=mf.EXPERIMENT_DIR)
    ers = [r for r in env.surface_rows(ers, surface) if model_family(r.model) == model]
    if surface == "survivor":
        # an unknown-status row with rmse_pos above the 5 m threshold crossed it at some tick: a crash,
        # as the failure-aware surface treats it (capped at the penalty there)
        ers = [r for r in ers if not (r.crashed is None and r.y > env.FAILURE_PENALTY_M)]
    if not ers:
        raise ValueError(f"{rid}: no usable {REFERENCE_CLOCK} {surface} episode rows of {model}")
    devs = sorted({r.device for r in ers})
    if len(devs) < 2:
        raise ValueError(f"{rid}: envelope needs >= 2 devices, got {devs}")
    return ers, model, devs


def _lodo(rows, rid, surface: str = "failure_aware"):
    from latmpc.analysis import envelope as env

    ers, model, devs = _envelope_rows(rows, rid, surface)
    try:
        lodo = env.leave_one_device_out(ers)
        dv = env.device_variance(ers)
    except (env.EnvelopeError, np.linalg.LinAlgError) as e:
        raise ValueError(f"{rid}: {e}") from e
    return ers, model, lodo, dv


def _median_ratio(lodo, rid) -> float:
    ratios = [v["ratio"] for v in lodo.values() if _fin(v["ratio"])]
    if not ratios:
        raise ValueError(f"{rid}: no held-out device has a finite ratio "
                         + "; ".join(f"{d}: {v['note']}" for d, v in lodo.items()))
    return float(np.median(ratios))


def lodo_ratio(rows, rid):
    """``lodo_err_over_seed_spread`` / ``abs_lodo``: median over held-out devices of
    (RMS log prediction error) / (device seed spread) [assume: median, as the text says], on the
    failure-aware surface (L-53, the L1 prediction target)."""
    ers, _, lodo, _ = _lodo(rows, rid)
    return f"{_median_ratio(lodo, rid):.2f}", sorted(r.run_id for r in ers)


def lodo_ratio_survivor(rows, rid):
    """``lodo_err_over_seed_spread_survivor``: :func:`lodo_ratio` on the survivor-only surface
    (L-53 sensitivity description)."""
    ers, _, lodo, _ = _lodo(rows, rid, "survivor")
    return f"{_median_ratio(lodo, rid):.2f}", sorted(r.run_id for r in ers)


def var_explained_env(rows, rid):
    """``var_explained_env``: R^2 of the failure-aware log RMSE on (log B, log Lambda, m), in percent."""
    ers, _, _, dv = _lodo(rows, rid)
    if not _fin(dv.get("r2_envelope")):
        raise ValueError(f"{rid}: envelope R^2 undefined")
    return _pct(dv["r2_envelope"]), sorted(r.run_id for r in ers)


def var_explained_device(rows, rid):
    """``var_explained_device``: R^2 added by device identity beyond the envelope,
    R^2(envelope + device) - R^2(envelope), in percent [assume: "added by device identity"];
    failure-aware surface."""
    ers, _, _, dv = _lodo(rows, rid)
    a, b = dv.get("r2_envelope_plus_device"), dv.get("r2_envelope")
    if not (_fin(a) and _fin(b)):
        raise ValueError(f"{rid}: envelope + device R^2 undefined ({dv.get('note', '')})")
    return _pct(a - b, 1), sorted(r.run_id for r in ers)


def _crash_2m(rows, ers) -> dict:
    """run_id -> crash status at the 2 m sensitivity threshold (crash_table.row_status_at)."""
    from latmpc import manifest as mf
    from latmpc.analysis import crash_table as ct

    want = {r.run_id for r in ers}
    return {r["run_id"]: ct.row_status_at(r, mf.EXPERIMENT_DIR)[0] for r in rows if r.get("run_id") in want}


def _crash_cell(sts) -> str:
    """``k/n`` crashes over all n rows, ``(u?)`` when u of them are unknown: never a rate over known rows
    (at 2 m a row without a log is known only when it crashed, L-53 critic)."""
    k = sum(1 for c in sts if c is True)
    u = sum(1 for c in sts if c is None)
    return f"{k}/{len(sts)}" + (f" ({u}?)" if u else "")


def lodo_table(rows, rid, out_tex_path):
    """``tab_lodo``: per held-out device, log error vs seed spread on the failure-aware surface
    (primary, L-53), the survivor-surface ratio and the crashes at 5 m and 2 m beside it; the R^2
    split of both surfaces underneath."""
    ers, model, lodo, dv = _lodo(rows, rid)
    if not any(_fin(v["rmse_log_err"]) for v in lodo.values()):
        raise ValueError(f"{rid}: no held-out device could be predicted")
    try:
        s_ers, _, s_lodo, s_dv = _lodo(rows, rid, "survivor")
    except ValueError as e:                               # every episode of a device crashed, say
        s_ers, s_lodo, s_dv, s_note = [], {}, {}, f"survivor surface unavailable: {_texs(str(e))}"
    else:
        s_note = ""
    c2 = _crash_2m(confirmatory(rows, rid), ers)
    L = ["% GENERATED by latmpc.analysis.paper.lodo_table; do not edit.",
         "\\begin{tabular}{lrrrrrrrr}", "\\toprule",
         " & & \\multicolumn{4}{c}{Failure-aware (primary)} & Survivor & \\multicolumn{2}{c}{Crashed} \\\\",
         "\\cmidrule(lr){3-6}\\cmidrule(lr){8-9}",
         "Held-out device & Episodes & RMS log err. & Bias (log) & Seed spread & Ratio & Ratio & 5\\,m & 2\\,m \\\\",
         "\\midrule"]
    for d, v in lodo.items():
        sv = s_lodo.get(d, {})
        dev_rows = [r for r in ers if r.device == d]
        L.append(f"\\texttt{{{_texs(d)}}} & {v['n']} & {_num(v['rmse_log_err'])} & "
                 f"{_num(v['bias_log'])} & {_num(v['seed_spread'])} & {_num(v['ratio'], 2)} & "
                 f"{_num(sv.get('ratio'), 2)} & {_crash_cell([r.crashed for r in dev_rows])} & "
                 f"{_crash_cell([c2.get(r.run_id) for r in dev_rows])} \\\\")
    surv_r2 = (f"; survivor surface: envelope {_num(s_dv.get('r2_envelope'))}, envelope + device "
               f"{_num(s_dv.get('r2_envelope_plus_device'))}" if s_dv else "")
    L += ["\\midrule",
          f"\\multicolumn{{9}}{{l}}{{$R^2$: envelope {_num(dv['r2_envelope'])}, device only "
          f"{_num(dv.get('r2_device_only'))}, envelope + device {_num(dv.get('r2_envelope_plus_device'))}; "
          f"partial $R^2$ of device {_num(dv.get('partial_r2_device'))}{surv_r2}}} \\\\",
          f"\\multicolumn{{9}}{{l}}{{Failure-aware: a crashed episode enters at {env_penalty()}\\,m (crash threshold); "
          "survivor: crashed episodes left out; crashed $k/n$ over all episodes, ($u$?) of unknown status.} \\\\",
          f"\\multicolumn{{9}}{{l}}{{Model \\texttt{{{_texs(model)}}}, {REFERENCE_CLOCK} clock.}} \\\\"]
    if s_note:
        L.append(f"\\multicolumn{{9}}{{l}}{{{s_note}}} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    _write_tex(out_tex_path, L)
    return sorted({r.run_id for r in ers} | {r.run_id for r in s_ers})


def env_penalty() -> str:
    from latmpc.analysis import envelope as env

    return f"{env.FAILURE_PENALTY_M:g}"


def fig_envelope(rows, rid, out_pdf):
    """``fig1_envelope``: failure-aware RMSE (primary, L-53) vs B and vs Lambda, one marker per LIVE
    episode coloured by device (crashed episodes, at the 5 m penalty, as open markers); the envelope
    is refitted without PRIMARY_DEVICE (else the last device) and its predictions for the held-out
    device are overlaid as crosses. A third, secondary panel shows the survivor-only surface vs B
    with its own held-out predictions."""
    from latmpc.analysis import envelope as env
    from latmpc.analysis import figures as fg

    ers, model, devs = _envelope_rows(rows, rid)
    held = PRIMARY_DEVICE if PRIMARY_DEVICE in devs else devs[-1]

    def held_out(rs, what):
        train = [r for r in rs if r.device != held]
        test = [r for r in rs if r.device == held]
        try:
            f = env.fit(train)
        except env.EnvelopeError as e:
            raise ValueError(f"{rid}: {what} fit without {held} failed: {e}") from e
        return f, test, np.exp(env.predict(f, test))

    f, test, pred = held_out(ers, "failure-aware")
    surv, _, _ = _envelope_rows(rows, rid, "survivor")
    s_f, s_test, s_pred = held_out(surv, "survivor")
    import matplotlib
    with matplotlib.rc_context(fg.RC):
        fig, axes = fg._new(3, width_per=2.3, height=2.5)
        panels = ((axes[0], "B", "B (rollout steps per tick)", ers, test, pred, "failure-aware RMSE (m)"),
                  (axes[1], "lam", "Lambda (p95 latency / 10 ms)", ers, test, pred, "failure-aware RMSE (m)"),
                  (axes[2], "B", "B (rollout steps per tick)", surv, s_test, s_pred, "survivor RMSE (m)"))
        for ax, key, label, rs_all, tst, pr, ylab in panels:
            for i, d in enumerate(devs):
                rs = [r for r in rs_all if r.device == d]
                ok = [r for r in rs if r.crashed is not True]
                bad = [r for r in rs if r.crashed is True]
                ax.scatter([max(getattr(r, key), env.LAMBDA_FLOOR) for r in ok], [r.y for r in ok],
                           s=8, color=f"C{i}", alpha=0.7, label=d)
                if bad:
                    ax.scatter([max(getattr(r, key), env.LAMBDA_FLOOR) for r in bad], [r.y for r in bad],
                               s=10, facecolors="none", edgecolors=f"C{i}", lw=0.7)
            ax.scatter([max(getattr(r, key), env.LAMBDA_FLOOR) for r in tst], pr, s=14,
                       marker="x", color="k", lw=0.8, label=f"{held} predicted")
            ax.set_xscale("log")
            ax.set_yscale("log")
            _no_minor_labels(ax)
            ax.set_xlabel(label)
            ax.set_ylabel(ylab)
        n_crash = sum(1 for r in ers if r.crashed is True)
        axes[0].legend(loc="best")
        axes[0].set_title(f"{model}, {REFERENCE_CLOCK}: fit without {held}")
        axes[1].set_title(f"R^2 (train) = {f.r2:.3f}; {n_crash} crashed")
        axes[2].set_title(f"survivors (secondary): R^2 = {s_f.r2:.3f}")
    _place(fg._save(fig, Path(out_pdf).parent, Path(out_pdf).stem, ("pdf",)), out_pdf)
    return sorted(r.run_id for r in ers)


# ---- clock ranking (PL3)

def _live_device(rows, rid):
    live = sorted({r.get("device", "") for r in rows
                   if r.get("kind") == "episode" and r.get("clock") == REFERENCE_CLOCK})
    if not live:
        raise ValueError(f"{rid}: no {REFERENCE_CLOCK} episode rows to rank against")
    if len(live) == 1:
        return live[0]
    if PRIMARY_DEVICE in live:
        return PRIMARY_DEVICE
    raise ValueError(f"{rid}: {REFERENCE_CLOCK} rows span {live} and {PRIMARY_DEVICE} is not one")


def _ranking(rows, rid):
    """(ranking report, config means) with LIVE rows pinned to one device (see _live_device)."""
    from latmpc.analysis import envelope as env
    from latmpc.analysis import ranking as rk

    rows = confirmatory(rows, rid)
    dev = _live_device(rows, rid)
    rep = rk.analyse(rows, device=dev)
    ers, _ = env.load_episode_rows(rows, cell_keys=("device",) + tuple(rk.CONFIG_KEYS))
    ers, _, _ = rk.match_rows(ers, rk.CONFIG_KEYS, REFERENCE_CLOCK, dev)
    return rep, rk.config_means(ers)


def _shared_ids(means, clk) -> list[str]:
    ref, prox = means.get(REFERENCE_CLOCK, {}), means.get(clk, {})
    ids = []
    for c in set(ref) & set(prox):
        ids += ref[c]["run_ids"] + prox[c]["run_ids"]
    return sorted(ids)


def _spearman(rows, rid, clk):
    from latmpc.analysis import ranking as rk

    rep, means = _ranking(rows, rid)
    rho = rk.spearman_for(rep, clk)
    if rho is None:
        c = rep["clocks"].get(clk)
        raise ValueError(f"{rid}: Spearman {clk} vs {REFERENCE_CLOCK} undefined"
                         + (f" ({c['note'] or str(c['n_shared']) + ' shared configs'})" if c
                            else f" (no {clk} rows)"))
    return f"{rho:.2f}", _shared_ids(means, clk)


def spearman_constant(rows, rid):
    """``spearman_constant`` / ``abs_clock``: Spearman of CONSTANT-clock config means vs LIVE."""
    return _spearman(rows, rid, "CONSTANT")


def spearman_quantile(rows, rid):
    return _spearman(rows, rid, "QUANTILE")


def spearman_replay(rows, rid):
    return _spearman(rows, rid, "REPLAY")


def fig_clock_rank(rows, rid, out_pdf):
    from latmpc.analysis import figures as fg

    rows = confirmatory(rows, rid)
    rep, means = _ranking(rows, rid)
    ids = sorted({i for clk in rep["clocks"] for i in _shared_ids(means, clk)})
    if not ids:
        raise ValueError(f"{rid}: no configuration shared between {REFERENCE_CLOCK} and a proxy clock")
    if not any(c.get("spearman") is not None for c in rep["clocks"].values()):
        raise ValueError(f"{rid}: Spearman undefined for every proxy clock (< 2 shared configurations)")
    _place(fg.fig_clock_rank(rows, Path(out_pdf).parent, ("pdf",), rep=rep), out_pdf)
    return ids


# ---- crossover (PL4). Pin one sweep in the registry query (device, clock, policy, contention):
# the module withholds B* for rows pooled over devices or clocks, and so do these generators.

def _crossover(rows, rid):
    """-> (crossover module, report, rows used). Models are reduced to their family
    (:func:`model_family`) at one precision per family (:func:`_one_precision`); only the JEPA
    family and the reference family (crossover.pick_reference) are kept."""
    from latmpc.analysis import crossover as xo
    from latmpc.analysis import envelope as env

    ep = [r for r in confirmatory(rows, rid) if r.get("kind") == "episode"]
    fams: dict = {}
    for r in ep:
        fams.setdefault(model_family(r.get("model", "")), set()).add(precision_of(r))
    jepa = _pick_family(fams, rid)
    prec = {f: _one_precision(ps, rid, f"model family {f}") for f, ps in fams.items()}
    normed = [{**r, "model": model_family(r.get("model", ""))} for r in ep
              if precision_of(r) == prec[model_family(r.get("model", ""))]]
    ers, _ = env.load_episode_rows(normed)
    try:
        ref = xo.pick_reference(xo.curves(ers), jepa)
    except (ValueError, KeyError) as e:
        raise ValueError(f"{rid}: no reference model for {jepa}: {e}") from e
    used = [r for r in normed if r["model"] in (jepa, ref)]
    rep = xo.analyse(used, jepa=jepa, reference=ref, n_boot=N_BOOT, seed=BOOT_SEED)
    if rep.get("pooled") and not rep.get("allow_pool"):
        raise ValueError(f"{rid}: rows pool {rep['pooled']}: B* withheld; pin them in the query")
    if not rep.get("result"):
        raise ValueError(f"{rid}: no JEPA/reference pair: " + "; ".join(rep["notes"]))
    return xo, rep, used


def _crossover_ids(used, rep) -> list[str]:
    from latmpc.analysis import crossover as xo
    from latmpc.analysis import envelope as env

    ers, _ = env.load_episode_rows(used)
    Bs = set(rep["result"]["B"])
    return sorted(r.run_id for r in ers if xo.b_level(r.B) in Bs)


def bstar(rows, rid):
    """``bstar`` / ``abs_crossover``: B* (rollout steps per tick), integer-rounded."""
    xo, rep, used = _crossover(rows, rid)
    b = xo.bstar_value(rep)
    if b is None:
        raise ValueError(f"{rid}: no finite B* (status {rep['result']['status']})")
    return f"{b:.0f}", _crossover_ids(used, rep)


def bstar_ci(rows, rid):
    """``bstar_ci``: 95% paired-bootstrap percentile interval; an open bound is written as
    0 (lower: no crossover in the replicate) or infinity (upper: JEPA never wins)."""
    xo, rep, used = _crossover(rows, rid)
    if xo.bstar_value(rep) is None:
        raise ValueError(f"{rid}: no finite B* (status {rep['result']['status']}): no interval")
    ci = xo.bstar_ci(rep)
    if ci is None:
        raise ValueError(f"{rid}: CI unavailable ({(rep.get('ci') or {}).get('unavailable')})")
    lo, hi = ci
    lo_s = "(0" if lo is None else f"[{lo:.0f}"
    hi_s = "\\infty)" if hi is None else f"{hi:.0f}]"
    return f"${lo_s}, {hi_s}$", _crossover_ids(used, rep)


def fig_crossover(rows, rid, out_pdf):
    from latmpc.analysis import figures as fg

    _, rep, used = _crossover(rows, rid)
    _place(fg.fig_crossover(used, Path(out_pdf).parent, ("pdf",), rep=rep), out_pdf)
    return sorted(rep["run_ids"])


# ---- policy table (PL5)

def _policy_gaps(rows, rid) -> tuple[str, dict]:
    """Per (device, power mode) -- Table is a per-(device, mode) oracle (method.tex) -- the paired
    means of Fixed, Table and each GAP_POLICY and the fraction of the Fixed - Table gap each
    closes, ``(F - X) / (F - T)``.

    Rows: LIVE, uncontended, miss policy shift, the JEPA model family at one precision per
    (device, mode) (:func:`_one_precision`). Pairs are (ref_id, seed) keys common to Fixed, Table
    and X (a key recorded twice keeps the latest run_id). The Fixed baseline is
    [assume, PREREG] the single Fixed(S, U) of the (device, mode), or FIXED_BASELINE if set.
    ValueError when any (device, mode) in the rows lacks the Fixed baseline or Table rows, or
    holds several Fixed settings without FIXED_BASELINE. A fraction is None when Table is not
    better than Fixed.
    """
    ep = []
    for r in confirmatory(rows, rid):
        y = _fnum(r.get("rmse_pos"))
        if (r.get("kind") == "episode" and r.get("clock") == REFERENCE_CLOCK and y is not None
                and y > 0 and r.get("contention", "") in UNCONTENDED):
            pol, _, miss = (r.get("policy") or "").partition("/")
            if miss == MISS_POLICY:
                ep.append((r, pol, y))
    if not ep:
        raise ValueError(f"{rid}: no uncontended {REFERENCE_CLOCK} episode rows with miss policy {MISS_POLICY}")
    model = _pick_family([model_family(r.get("model", "")) for r, _, _ in ep], rid)
    groups: dict = {}
    for r, pol, y in ep:
        if model_family(r.get("model", "")) == model:
            groups.setdefault((r.get("device", ""), r.get("device_mode", "")), []).append((r, pol, y))
    out: dict = {}
    missing: list[str] = []
    for (dev, mode), G in sorted(groups.items()):
        label = f"{dev}/{mode or '-'}"
        prec = _one_precision([precision_of(r) for r, _, _ in G], rid, label)
        by: dict = {}
        settings = set()
        for r, pol, y in sorted(G, key=lambda t: t[0].get("run_id", "")):
            if precision_of(r) != prec:
                continue
            if pol == "fixed":
                S, U = _fnum(r.get("S")), _fnum(r.get("U"))
                if S is None or U is None:
                    continue
                su = (round(S), round(U))
                if FIXED_BASELINE is not None and su != tuple(FIXED_BASELINE):
                    continue
                settings.add(su)
            by.setdefault(pol, {})[(r.get("ref_id", ""), r.get("seed", ""))] = (y, r["run_id"])
        if len(settings) > 1:
            raise ValueError(f"{rid}: {label} has several Fixed settings {sorted(settings)}: "
                             "set paper.FIXED_BASELINE")
        lack = [p for p in ("fixed", "table") if p not in by]
        if lack:
            missing.append(f"{label} lacks {'/'.join(lack)}")
            continue
        res = {"precision": prec, "fixed_su": next(iter(settings))}
        for pol in GAP_POLICIES:
            keys = sorted(set(by["fixed"]) & set(by["table"]) & set(by.get(pol, {})))
            if not keys:
                res[pol] = None
                continue
            F, T, X = (float(np.mean([by[p][k][0] for k in keys])) for p in ("fixed", "table", pol))
            res[pol] = {"frac": (F - X) / (F - T) if F - T > 0 else None, "F": F, "T": T, "X": X,
                        "n_pairs": len(keys),
                        "run_ids": sorted(by[p][k][1] for p in ("fixed", "table", pol) for k in keys)}
        out[(dev, mode)] = res
    if missing:
        raise ValueError(f"{rid}: policy comparison incomplete ({model}): " + "; ".join(missing)
                         + (f" (Fixed baseline pinned to {FIXED_BASELINE})" if FIXED_BASELINE else ""))
    return model, out


def policy_table(rows, rid, out_tex_path):
    """``tab_policy``: per (device, power mode), Fixed and Table RMSE and the gap fraction Anytime
    and Feedback close (paired means)."""
    model, gaps = _policy_gaps(rows, rid)
    L = ["% GENERATED by latmpc.analysis.paper.policy_table; do not edit.",
         "\\begin{tabular}{lllrrrrr}", "\\toprule",
         "Device & Mode & Prec. & Pairs & Fixed RMSE (m) & Table RMSE (m) & Anytime gap & Feedback gap \\\\",
         "\\midrule"]
    used: list[str] = []
    for (dev, mode), g in gaps.items():
        cells, F, T, n = [], None, None, 0
        for pol in GAP_POLICIES:
            v = g.get(pol)
            if v is None:
                cells.append("--")
                continue
            used += v["run_ids"]
            F, T, n = v["F"], v["T"], max(n, v["n_pairs"])
            cells.append(_pct(v["frac"]) if v["frac"] is not None else "--")
        L.append(f"\\texttt{{{_texs(dev)}}} & {_texs(mode) or '--'} & {g['precision']} & {n} & "
                 f"{_num(F)} & {_num(T)} & " + " & ".join(cells) + " \\\\")
    if not used:
        raise ValueError(f"{rid}: no (device, mode) has a paired Anytime or Feedback comparison")
    L += ["\\bottomrule", "\\end{tabular}"]
    _write_tex(out_tex_path, L)
    return sorted(set(used))


def anytime_gap_min(rows, rid):
    """``anytime_gap_closed_min``: the smallest Anytime gap fraction over every (device, mode);
    ValueError if any of them lacks a defined Anytime fraction ("every device")."""
    _, gaps = _policy_gaps(rows, rid)
    bad = [f"{d}/{m or '-'}" for (d, m), g in gaps.items()
           if not g.get("anytime") or g["anytime"]["frac"] is None]
    if bad:
        raise ValueError(f"{rid}: Anytime gap undefined on {bad}")
    k = min(gaps, key=lambda k: gaps[k]["anytime"]["frac"])
    ids = sorted({i for g in gaps.values() for i in g["anytime"]["run_ids"]})
    return _pct(gaps[k]["anytime"]["frac"]), ids


# ---- energy (PL6)

def fig_energy(rows, rid, out_pdf):
    from latmpc.analysis import energy as en
    from latmpc.analysis import figures as fg

    rows = confirmatory(rows, rid)
    rep = en.analyse(rows)
    if not rep["devices"]:
        raise ValueError(f"{rid}: no episode rows with j_per_s")
    _place(fg.fig_energy(rows, Path(out_pdf).parent, ("pdf",), rep=rep), out_pdf)
    return sorted(rep["run_ids"])


# ---- precision (PL7)

def precision_of(row) -> str:
    """``precision=`` in the notes, else the ``-fp16`` / ``-int8`` suffix model_factory gives
    TensorRT models, else fp32 [assume: torch and onnxruntime backends run FP32]."""
    from latmpc.analysis import timing_card as tc

    p = tc.parse_notes(row.get("notes", "")).get("precision")
    if p:
        return p.lower()
    m = _PREC_RE.search(row.get("model", "") or "")
    return m.group(1) if m else "fp32"


def fig_precision(rows, rid, out_pdf):
    """``fig_precision``: LIVE rows of the JEPA model family (any backend) on one device: the
    failure-aware envelope (L-53) is fitted on the FP32 rows; each precision's points are plotted against B and as
    observed vs FP32-envelope prediction (on the surface = on the diagonal)."""
    from latmpc.analysis import envelope as env
    from latmpc.analysis import figures as fg

    raw = [r for r in confirmatory(rows, rid) if r.get("kind") == "episode" and r.get("clock") == REFERENCE_CLOCK]
    devs = sorted({r.get("device", "") for r in raw})
    if len(devs) != 1:
        raise ValueError(f"{rid}: expected one device, got {devs} (fix the registry query)")
    fam = _pick_family([model_family(r.get("model", "")) for r in raw], rid)
    prec = {r["run_id"]: precision_of(r) for r in raw if model_family(r.get("model", "")) == fam}
    from latmpc import manifest as mf

    # L-53: the failure-aware surface (every episode, a crash at the 5 m penalty), as fig1_envelope
    ers, _ = env.failure_aware_rows([r for r in raw if r["run_id"] in prec], trace_base=mf.EXPERIMENT_DIR)
    by = {p: [r for r in ers if prec[r.run_id] == p] for p in sorted(set(prec.values()),
                                                                     key=lambda p: (PRECISIONS.index(p) if p in PRECISIONS else 9, p))}
    by = {p: v for p, v in by.items() if v}
    if "fp32" not in by or len(by) < 2:
        raise ValueError(f"{rid}: need FP32 rows and at least one other precision, got {sorted(by)}")
    try:
        f = env.fit(by["fp32"])
    except env.EnvelopeError as e:
        raise ValueError(f"{rid}: FP32 envelope fit failed: {e}") from e
    import matplotlib
    with matplotlib.rc_context(fg.RC):
        fig, axes = fg._new(2, width_per=2.6, height=2.5)
        lo, hi = math.inf, 0.0
        for i, (p, rs) in enumerate(by.items()):
            pr = np.exp(env.predict(f, rs))
            ys = [r.y for r in rs]
            axes[0].scatter([r.B for r in rs], ys, s=8, color=f"C{i}", alpha=0.7, label=p)
            axes[1].scatter(pr, ys, s=8, color=f"C{i}", alpha=0.7, label=p)
            lo, hi = min(lo, float(min(pr)), min(ys)), max(hi, float(max(pr)), max(ys))
        axes[1].plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls="--")
        for ax in axes:
            ax.set_xscale("log")
            ax.set_yscale("log")
            _no_minor_labels(ax)
            ax.set_ylabel("failure-aware RMSE (m)")
        axes[0].set_xlabel("B (rollout steps per tick)")
        axes[1].set_xlabel("FP32 envelope prediction (m)")
        axes[0].legend(loc="best")
        axes[0].set_title(f"{fam} on {devs[0]}, {REFERENCE_CLOCK}")
        axes[1].set_title(f"FP32 fit R^2 = {f.r2:.3f} (n = {f.n})")
    _place(fg._save(fig, Path(out_pdf).parent, Path(out_pdf).stem, ("pdf",)), out_pdf)
    return sorted(r.run_id for rs in by.values() for r in rs)


# --------------------------------------------------------------------------- L-44: V2 device shakedown
#
# devpoint-v0 rows only (latmpc.analysis.shakedown.select: LIVE episodes with the protocol note, timing rows
# in run_device_point.sh's trace layout), never the P-04 grid, the Orin card, run_live_check.sh or REPLAY rows.
# Exploratory: each output says "shakedown before pre-registration". Each raises ValueError when the rows
# hold no devpoint-v0 row of its kind, so on a manifest without them the entry stays TBD.

def timing_devices_table(rows, rid, out_tex_path):
    """``tab_timing_devices``: p50 / p95 plan latency per device and timing key (model, backend, precision,
    CUDA graphs, exact substep, threads, U), S as columns; cells with p95 > 3 x p50 marked. The episode
    rows (query ``kind=timing|episode``) only give each session's status (superseded, incomplete)."""
    from latmpc.analysis import shakedown as sd

    try:
        sel = sd.select(rows)
        lines, ids = sd.timing_latex(sel["timing"], sd.sessions(sel["live"]))
    except ValueError as e:
        raise ValueError(f"{rid}: {e}") from e
    _write_tex(out_tex_path, lines)
    return ids


def live_devices_table(rows, rid, out_tex_path):
    """``tab_live_devices``: per device, model and S, the seed mean [min, max] of miss rate, Lambda, stale
    fraction and position RMSE, and the per-seed p50 range; unstable cells marked."""
    from latmpc.analysis import shakedown as sd

    try:
        lines, ids = sd.live_latex(sd.live_cells(sd.select(rows)["live"]))
    except ValueError as e:
        raise ValueError(f"{rid}: {e}") from e
    _write_tex(out_tex_path, lines)
    return ids


def fig_envelope_shakedown(rows, rid, out_pdf):
    """``fig_envelope_shakedown``: position RMSE against B, Lambda, m and stale fraction, one marker per
    devpoint-v0 LIVE episode (marker = compute unit, colour = model), unstable cells left out, a line at
    Lambda = replan_ticks; the figure's title says "shakedown before pre-registration, exploratory"."""
    from latmpc.analysis import shakedown as sd

    out = Path(out_pdf)
    try:
        written, ids = sd.figure(sd.live_cells(sd.select(rows)["live"]), out.parent, out.stem, ("pdf",))
    except ValueError as e:
        raise ValueError(f"{rid}: {e}") from e
    _place(written, out_pdf)
    return ids

