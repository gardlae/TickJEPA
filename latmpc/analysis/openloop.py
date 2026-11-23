"""L-07a: generated open-loop report for the G1 model gate (and the paper's open-loop table).

CLI::

    python3 -m latmpc.analysis.openloop --manifest manifest.csv [--data-run ID] \
        [--ckpt-contains STR] --out results/openloop.md

Reads the ``kind=eval`` manifest rows. Each row's ``notes`` carries ``results=<path>.json`` (written
by ``latmpc.eval``); the JSON holds the per-k curves. Rows are grouped by model (``jepa``, ``pred``,
``pred_phys``, ``nominal``) and the report gives mean +- std over seeds of pos RMSE (m), attitude RMS
(deg), CR_k and ER_k at k in {1, 5, 10, 20, 40, 60}, every number with its eval run IDs, then a
"G1 evidence" block: per seed and in the mean, whether ``jepa`` has lower pos AND attitude RMSE at
k = 60 than ``pred``, and the terms of L-22's margin (each model's seed range at k = 60, the gap
between the means, whether the gap exceeds the larger range). It reports evidence only; G1 is
judged by L-22 (``latmpc/analysis/gates.py``, D-033), not here.

[assume] list
-------------
* **Seed** of a model = the ``seed`` of its ``train`` row (found through the JSON's ``train_run_id``)
  when the manifest has it; otherwise the eval row's own ``seed`` (queue commands pass the training
  seed to ``eval --seed``; the eval is deterministic, the seed only labels the row). A disagreement
  between the two is a warning.
* std is the sample standard deviation (ddof = 1); with one seed it is shown as "n/a (n=1)".
* Several eval rows for one (model, seed): the latest ``run_id`` is used (run IDs start with a
  timestamp); the others are listed as superseded.
* ``--data-run ID`` keeps only evals whose ``config.data`` is the file named by that ``kind=data``
  row's ``trace_path`` (compared by resolved path, then by file name). ``--ckpt-contains STR`` keeps
  evals whose checkpoint path contains STR, which separates the GPU recipe (``g1-``) from the CPU
  preview (``g1cpu-``).
* Eval JSONs record the data path, not a hash of the file: a data file regenerated at the same
  path, or another file with the same name, is not told apart by these path comparisons.
* The checkpoint-free evals (``NO_CKPT_MODELS``: ``config.ckpt`` is ``'nominal'`` or ``'nominal_mhat'``,
  L-42b) are shared references and belong to no checkpoint family: each passes ``--ckpt-contains`` when
  its split equals, and its data matches
  (same resolved path or same file name, as for ``--data-run``), those of a kept eval (after the
  latest-run rule); otherwise that filter drops it. The window count is not part of the match; a
  kept checkpoint-free eval whose recorded (split, data, n_windows) is not that of any kept jepa/pred
  eval is a warning. ``--split`` and ``--data-run`` apply to it as to every eval.
* Coverage lists, per model, the evals each filter dropped, with run IDs. An eval is charged to the
  first filter it fails, in the order: results JSON missing/unreadable, ``--split``,
  ``--data-run``, ``--ckpt-contains``, the paper's preview filter. "Absent" means no eval rows at all.
* Means at k = 60 for the G1 comparison use each model's own available seeds; a "paired" per-seed
  line is only given for seeds present in both models. Missing models/seeds are named, never filled.
* L-22's margin terms, per metric (pos, attitude) at k = 60: a model's seed range is max - min over
  its seeds (0 with one seed; n is printed); the gap is pred mean - jepa mean (positive when jepa is
  lower); the block states whether the gap exceeds the larger of the two ranges. The rule itself
  (both metrics, gap above the larger range) is applied by L-22, not here.
* ``--split`` (default ``test``): only evals on that split are used (``eval.py`` records train/val/test in
  ``config.split``); a jepa/pred difference in split, data or window count is a warning (recorded
  strings and counts compared as they are), and so is a checkpoint-free one (above).
* Paper generators (``paper.py``) drop eval rows whose checkpoint name starts with ``g1cpu`` or
  contains ``preview`` (the CPU preview must not enter the paper), and (L-42b, D-056) keep one training
  recipe, ``paper.OPENLOOP_RECIPE`` (``g1gpu-``), plus the checkpoint-free models.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

from latmpc import manifest as mf

KS = (1, 5, 10, 20, 40, 60)
MODEL_ORDER = ("jepa", "pred", "pred_phys", "nominal")
PREVIEW_MARKERS = ("g1cpu", "preview")
NO_CKPT_MODELS = ("nominal", "nominal_mhat")     # eval --ckpt <model>: no checkpoint, no recipe


@dataclasses.dataclass
class Entry:
    model: str
    seed: str
    run_id: str
    train_run: str
    ckpt: str
    data: str
    n_windows: int
    curves: dict
    split: str = ""


def results_path(notes: str, base: Path = mf.EXPERIMENT_DIR) -> Path | None:
    m = re.search(r"results=(\S.*?\.json)", notes or "")
    if not m:
        return None
    p = Path(m.group(1))
    return p if p.is_absolute() else base / p


def is_preview(ckpt: str) -> bool:
    name = Path(ckpt).name.lower()
    return name.startswith("g1cpu") or any(s in name for s in PREVIEW_MARKERS)


def _same_file(a: str, b: str, base: Path) -> bool:
    pa, pb = Path(a), Path(b)
    pa = pa if pa.is_absolute() else base / pa
    pb = pb if pb.is_absolute() else base / pb
    return pa.resolve() == pb.resolve() or pa.name == pb.name


@dataclasses.dataclass(frozen=True)
class Dropped:
    """An eval row a filter removed; ``by`` names the filter (e.g. ``--split test``)."""
    model: str
    run_id: str
    by: str
    detail: str = ""


def _latest(found: Sequence[Entry], warns: list[str]) -> list[Entry]:
    """One entry per (model, seed): the latest run ID wins, the others are warned as superseded."""
    best: dict[tuple, Entry] = {}
    for e in sorted(found, key=lambda e: e.run_id):
        key = (e.model, e.seed)
        if key in best:
            warns.append(f"{e.model} seed {e.seed}: {best[key].run_id} superseded by {e.run_id}")
        best[key] = e
    return list(best.values())


def select_entries(rows: Iterable[dict], *, manifest_rows: Sequence[dict] | None = None,
                   data_run: str | None = None, ckpt_contains: str | None = None, split: str | None = "test",
                   exclude_preview: bool = False, base: Path = mf.EXPERIMENT_DIR
                   ) -> tuple[list[Entry], list[str], list[Dropped]]:
    """Eval rows -> (entries, warnings, dropped). One entry per (model, seed), latest run wins;
    ``dropped`` names every eval row a filter removed (module docstring: Coverage).

    ``split`` keeps only evals on that split (default 'test', the held-out windows; None = all)."""
    warns: list[str] = []
    dropped: list[Dropped] = []
    train_seed = {r["run_id"]: r["seed"] for r in (manifest_rows or []) if r.get("kind") == "train"}
    data_path = None
    if data_run:
        drow = next((r for r in (manifest_rows or []) if r.get("kind") == "data" and r["run_id"] == data_run), None)
        if drow is None or not drow.get("trace_path"):
            raise ValueError(f"--data-run {data_run!r}: no kind=data row with a trace_path in the manifest")
        data_path = drow["trace_path"]
    found: list[Entry] = []
    held: list[tuple[Entry, list[str]]] = []      # checkpoint-free evals awaiting the split/data match
    for r in rows:
        if r.get("kind") != "eval":
            continue
        rid = str(r.get("run_id", ""))
        rp = results_path(r.get("notes", ""), base)
        if rp is None or not rp.exists():
            warns.append(f"eval {rid}: results JSON missing ({rp}); skipped")
            dropped.append(Dropped(r.get("model") or "?", rid, "a missing results JSON"))
            continue
        try:
            res = json.loads(rp.read_text(encoding="utf-8"))
            cfg = res["config"]
            curves = res["curves"]
        except (OSError, ValueError, KeyError) as exc:
            warns.append(f"eval {rid}: unreadable results ({exc!r}); skipped")
            dropped.append(Dropped(r.get("model") or "?", rid, "an unreadable results JSON"))
            continue
        model = res.get("model") or r.get("model", "")
        if split and str(cfg.get("split", "")) != split:
            dropped.append(Dropped(model, rid, f"--split {split}"))
            continue
        ckpt = str(cfg.get("ckpt", ""))
        if data_path and not _same_file(str(cfg.get("data", "")), data_path, base):
            dropped.append(Dropped(model, rid, f"--data-run {data_run}"))
            continue
        tr = str(res.get("train_run_id", "") or "")
        seed = str(r.get("seed", ""))
        notes: list[str] = []
        if tr in train_seed:
            if train_seed[tr] != seed:
                notes.append(f"eval {rid}: eval seed {seed} != train seed {train_seed[tr]}; train seed used")
            seed = train_seed[tr]
        e = Entry(model, seed, rid, tr, ckpt, str(cfg.get("data", "")), int(res.get("n_windows", 0)),
                  curves, str(cfg.get("split", "")))
        if ckpt_contains and ckpt_contains not in ckpt:
            if ckpt in NO_CKPT_MODELS:
                held.append((e, notes))
            else:
                dropped.append(Dropped(model, rid, f"--ckpt-contains {ckpt_contains}"))
            continue
        if exclude_preview and is_preview(ckpt):
            dropped.append(Dropped(model, rid, "the preview filter"))
            continue
        warns += notes
        found.append(e)
    out = _latest(found, warns)
    ok = []
    for e, notes in held:
        if any(e.split == f.split and _same_file(e.data, f.data, base) for f in out):
            warns += notes
            ok.append(e)
        else:
            dropped.append(Dropped(e.model, e.run_id, f"--ckpt-contains {ckpt_contains}",
                                   "its split and data match no kept eval"))
    out += _latest(ok, warns)
    mj = {(e.split, e.data, e.n_windows) for e in out if e.model == "jepa"}
    mp = {(e.split, e.data, e.n_windows) for e in out if e.model == "pred"}
    if mj and mp and mj != mp:
        warns.append(f"G1 comparison: jepa and pred evals differ in (split, data, n_windows): jepa {sorted(mj)} vs pred {sorted(mp)}")
    for e in out:
        if e.ckpt in NO_CKPT_MODELS and (mj | mp) and (e.split, e.data, e.n_windows) not in mj | mp:
            warns.append(f"{e.model} reference: eval {e.run_id} has (split, data, n_windows) "
                         f"{(e.split, e.data, e.n_windows)}, which no kept jepa/pred eval has: {sorted(mj | mp)}")
    return out, warns, dropped


def load_entries(rows: Iterable[dict], **kwargs) -> tuple[list[Entry], list[str]]:
    """:func:`select_entries` without the dropped list: (entries, warnings)."""
    entries, warns, _ = select_entries(rows, **kwargs)
    return entries, warns


def by_model(entries: Iterable[Entry]) -> dict[str, list[Entry]]:
    out: dict[str, list[Entry]] = {}
    for e in entries:
        out.setdefault(e.model, []).append(e)
    for v in out.values():
        v.sort(key=lambda e: (_seed_key(e.seed), e.run_id))
    return dict(sorted(out.items(), key=lambda kv: (MODEL_ORDER.index(kv[0]) if kv[0] in MODEL_ORDER else 99, kv[0])))


def _seed_key(s: str):
    return (0, int(s)) if str(s).lstrip("-").isdigit() else (1, 0)


def metric_at(e: Entry, key: str, k: int) -> float | None:
    c = e.curves.get(key)
    if c is None or len(c) < k:
        return None
    v = float(c[k - 1])
    return v if math.isfinite(v) else None


def mean_std(vals: Sequence[float]) -> tuple[float | None, float | None, int]:
    n = len(vals)
    if n == 0:
        return None, None, 0
    m = sum(vals) / n
    if n < 2:
        return m, None, n
    return m, math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1)), n


def stat_at(es: Sequence[Entry], key: str, k: int):
    """(mean, std, n, run_ids) over the entries that have the metric at k."""
    pairs = [(metric_at(e, key, k), e.run_id) for e in es]
    pairs = [(v, r) for v, r in pairs if v is not None]
    m, s, n = mean_std([v for v, _ in pairs])
    return m, s, n, [r for _, r in pairs]


def _cell(m, s, n, prec: int = 4) -> str:
    if m is None:
        return "n/a"
    return f"{m:.{prec}g} +- {s:.{prec}g}" if s is not None else f"{m:.{prec}g} (n=1, std n/a)"


G1_METRICS = (("pos_rmse", "pos", "m"), ("att_rms_deg", "att", "deg"))


def g1_margin(j: Sequence[Entry], p: Sequence[Entry], k: int = 60) -> dict:
    """L-22's margin terms per metric (facts, no verdict): each model's seed range (max - min over
    its seeds) at k, the gap pred mean - jepa mean, and whether the gap exceeds the larger range.
    A metric with no values for either model maps to None."""
    out: dict = {}
    for key, label, unit in G1_METRICS:
        vj = [v for v in (metric_at(e, key, k) for e in j) if v is not None]
        vp = [v for v in (metric_at(e, key, k) for e in p) if v is not None]
        if not vj or not vp:
            out[label] = None
            continue
        rj, rp = max(vj) - min(vj), max(vp) - min(vp)
        gap = sum(vp) / len(vp) - sum(vj) / len(vj)
        larger = max(rj, rp)
        out[label] = {"unit": unit, "range_jepa": rj, "n_jepa": len(vj), "range_pred": rp, "n_pred": len(vp),
                      "gap": gap, "larger_range": larger, "gap_exceeds": gap > larger}
    return out


def g1_evidence(models: dict[str, list[Entry]], k: int = 60) -> dict:
    """Facts for the G1 line (no judgement): per seed and mean, jepa vs pred pos and att at k,
    and L-22's margin terms (:func:`g1_margin`)."""
    out = {"k": k, "per_seed": [], "mean": None, "missing": [], "margin": None}
    j, p = models.get("jepa", []), models.get("pred", [])
    if not j:
        out["missing"].append("jepa")
    if not p:
        out["missing"].append("pred")
    if out["missing"]:
        return out
    jd, pd_ = {e.seed: e for e in j}, {e.seed: e for e in p}
    for s in sorted(set(jd) | set(pd_), key=_seed_key):
        if s not in jd or s not in pd_:
            out["per_seed"].append({"seed": s, "missing": "jepa" if s not in jd else "pred"})
            continue
        a, b = jd[s], pd_[s]
        jp, jt = metric_at(a, "pos_rmse", k), metric_at(a, "att_rms_deg", k)
        pp, pt = metric_at(b, "pos_rmse", k), metric_at(b, "att_rms_deg", k)
        if None in (jp, jt, pp, pt):
            out["per_seed"].append({"seed": s, "missing": f"curve value at k={k}"})
            continue
        out["per_seed"].append({"seed": s, "jepa_pos": jp, "pred_pos": pp, "jepa_att": jt, "pred_att": pt,
                                "pos_lower": jp < pp, "att_lower": jt < pt, "both_lower": jp < pp and jt < pt,
                                "runs": [a.run_id, b.run_id]})
    mj, _, nj, rj = stat_at(j, "pos_rmse", k)
    mp, _, npp, rp = stat_at(p, "pos_rmse", k)
    tj, _, _, _ = stat_at(j, "att_rms_deg", k)
    tp, _, _, _ = stat_at(p, "att_rms_deg", k)
    if None not in (mj, mp, tj, tp):
        out["mean"] = {"jepa_pos": mj, "pred_pos": mp, "jepa_att": tj, "pred_att": tp,
                       "pos_lower": mj < mp, "att_lower": tj < tp, "both_lower": mj < mp and tj < tp,
                       "n_jepa": nj, "n_pred": npp, "runs": rj + rp,
                       "same_seeds": {e.seed for e in j} == {e.seed for e in p}}
    out["margin"] = g1_margin(j, p, k)
    return out


def _yn(b: bool) -> str:
    return "yes" if b else "no"


def _dropped_lines(dropped: Sequence[Dropped]) -> list[str]:
    """'pred: 1 eval excluded by --ckpt-contains g1cpu- (RUNID)', grouped per model and filter."""
    groups: dict[tuple[str, str, str], list[str]] = {}
    for d in dropped:
        groups.setdefault((d.model, d.by, d.detail), []).append(d.run_id)
    order = lambda key: (MODEL_ORDER.index(key[0]) if key[0] in MODEL_ORDER else 99,) + key
    out = []
    for (model, by, detail), rids in sorted(groups.items(), key=lambda kv: order(kv[0])):
        n = len(rids)
        out.append(f"{model}: {n} eval{'' if n == 1 else 's'} excluded by {by} ({', '.join(sorted(rids))})"
                   + (f"; {detail}" if detail else "") + ".")
    return out


def render(entries: Sequence[Entry], warns: Sequence[str], *, manifest: str, data_run: str | None,
           ckpt_contains: str | None, dropped: Sequence[Dropped] = ()) -> str:
    models = by_model(entries)
    L = ["# Open-loop report (L-07a, generated)", "",
         f"Generated by `python3 -m latmpc.analysis.openloop` from `{manifest}`"
         + (f", data run `{data_run}`" if data_run else "")
         + (f", checkpoints containing `{ckpt_contains}` (plus the checkpoint-free references "
            f"{', '.join(NO_CKPT_MODELS)} when their split and data match)" if ckpt_contains else "")
         + ". Metrics: `latmpc/eval.py` (SkyJEPA Eq. 28-30). Mean +- sample std (ddof 1) over seeds; "
         "every number lists its eval run IDs. This report is evidence only: G1 is judged by L-22 "
         "(`latmpc/analysis/gates.py`, D-033), not here.", ""]
    if not entries:
        L += ["**No usable `kind=eval` rows.** Nothing to report.", ""]
    datas = sorted({e.data for e in entries})
    wins = sorted({e.n_windows for e in entries})
    if entries:
        L += [f"Data: {', '.join(f'`{d}`' for d in datas)}; windows per eval: {', '.join(map(str, wins))}.", ""]
    for name, es in models.items():
        seeds = ", ".join(e.seed for e in es)
        L += [f"## {name}", "", f"Seeds present: {seeds} (n = {len(es)}). Eval runs: "
              + ", ".join(f"seed {e.seed}: `{e.run_id}`" for e in es) + ".", "",
              "| k | pos RMSE (m) | attitude RMS (deg) | CR_k | ER_k |", "| --- | --- | --- | --- | --- |"]
        for k in KS:
            cells = []
            for key in ("pos_rmse", "att_rms_deg", "CR", "ER"):
                m, s, n, _ = stat_at(es, key, k)
                cells.append(_cell(m, s, n) + ("" if n == len(es) else f" [n={n}]"))
            L.append(f"| {k} | " + " | ".join(cells) + " |")
        L.append("")
    ev = g1_evidence(models)
    ej, ep = models.get("jepa", []), models.get("pred", [])
    sd = sorted({(e.split or "?", e.data) for e in ej + ep})
    L += ["## G1 evidence (k = 60)", "",
          "Evals: " + ("; ".join(f"split `{s}`, data `{d}`" for s, d in sd) or "none") + ".",
          "Question: is JEPA+prober (`jepa`) below the predictive baseline (`pred`) in position AND attitude RMSE? "
          "Facts only; no pass/fail is stated here.", ""]
    if ev["missing"]:
        L.append(f"- **Cannot compare: no eval rows for {', '.join(ev['missing'])}.**")
    else:
        for r in ev["per_seed"]:
            if "missing" in r:
                L.append(f"- seed {r['seed']}: not paired (missing {r['missing']}).")
            else:
                L.append(f"- seed {r['seed']}: pos jepa {r['jepa_pos']:.4g} vs pred {r['pred_pos']:.4g} m "
                         f"(jepa lower: {_yn(r['pos_lower'])}); att jepa {r['jepa_att']:.4g} vs pred {r['pred_att']:.4g} deg "
                         f"(jepa lower: {_yn(r['att_lower'])}); both lower: **{_yn(r['both_lower'])}**; runs `{r['runs'][0]}`, `{r['runs'][1]}`.")
        m = ev["mean"]
        if m is None:
            L.append("- mean: not computable (missing curve values).")
        else:
            L.append(f"- mean over seeds (jepa n={m['n_jepa']}, pred n={m['n_pred']}"
                     + ("" if m["same_seeds"] else "; **seed sets differ**") + f"): pos {m['jepa_pos']:.4g} vs {m['pred_pos']:.4g} m "
                     f"(jepa lower: {_yn(m['pos_lower'])}); att {m['jepa_att']:.4g} vs {m['pred_att']:.4g} deg "
                     f"(jepa lower: {_yn(m['att_lower'])}); both lower: **{_yn(m['both_lower'])}**; runs "
                     + ", ".join(f"`{r}`" for r in m["runs"]) + ".")
        npair = sum(1 for r in ev["per_seed"] if "both_lower" in r)
        nboth = sum(1 for r in ev["per_seed"] if r.get("both_lower"))
        L.append(f"- summary: jepa lower in both metrics in {nboth} of {npair} paired seeds.")
        L.append(f"- margin terms of L-22's rule at k = {ev['k']} (seed range = max - min over a model's seeds; "
                 "gap = pred mean - jepa mean):")
        for _, label, _unit in G1_METRICS:
            g = ev["margin"][label]
            if g is None:
                L.append(f"  - {label}: not computable (missing curve values).")
                continue
            u = g["unit"]
            L.append(f"  - {label}: seed range jepa {g['range_jepa']:.4g} {u} (n={g['n_jepa']}), pred "
                     f"{g['range_pred']:.4g} {u} (n={g['n_pred']}); gap {g['gap']:.4g} {u}; gap exceeds the "
                     f"larger range ({g['larger_range']:.4g} {u}): **{_yn(g['gap_exceeds'])}**.")
    seen = set(models) | {d.model for d in dropped}
    absent = [m for m in MODEL_ORDER if m not in seen]
    L += ["", "## Coverage", "", f"- models present: {', '.join(models) or 'none'}; "
          f"models absent (no eval rows at all): {', '.join(absent) or 'none'}."]
    L += [f"- {s}" for s in _dropped_lines(dropped)]
    L += [f"- {w}" for w in warns]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST))
    ap.add_argument("--data-run", help="keep evals on the data file of this kind=data run")
    ap.add_argument("--ckpt-contains", help="keep evals whose checkpoint path contains this string")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"),
                    help="keep evals on this split (default test = held-out windows)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    mrows = mf.read_manifest(a.manifest)
    entries, warns, dropped = select_entries([r for r in mrows if r["kind"] == "eval"], manifest_rows=mrows,
                                             data_run=a.data_run, ckpt_contains=a.ckpt_contains, split=a.split)
    text = render(entries, warns, manifest=a.manifest, data_run=a.data_run, ckpt_contains=a.ckpt_contains,
                  dropped=dropped)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"{out}: {len(entries)} evals, {len(by_model(entries))} models, {len(dropped)} dropped by filters, "
          f"{len(warns)} warnings", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
