"""Clock ranking (L-16b, bet L2): do proxy clocks rank configurations the way LIVE runs do?

    python3 -m latmpc.analysis.ranking --manifest manifest.csv [--target rmse_pos] [--out dir]

Reads the ``kind=episode`` rows of a manifest (DESIGN §3.6) with
:func:`latmpc.analysis.envelope.load_episode_rows` and

* :func:`config_means`: groups rows into *configurations* (the envelope cell minus ``clock``) and
  averages the target over seeds, per clock;
* :func:`compare_clocks`: for each non-LIVE clock, ranks the configurations it shares with LIVE
  and reports Spearman's rho (:func:`spearman`, average ranks for ties) and MMRV (:func:`mmrv`);
  configurations present under only one of the two clocks are listed as skipped;
* :func:`latency_regression`: L2's regression, log(target) on log mean latency vs log p95 vs miss
  rate, one predictor at a time (R^2 each).

L2's kill criterion (README §2): the mean (CONSTANT) clock reaches Spearman >= 0.9 against LIVE.
This module reports the numbers; it does not apply the criterion.

Modelling choices marked ``[assume]`` are this module's, not the plan's. Pure numpy. The CLI only
reads the manifest. :func:`read_raw` and :func:`write_report` are shared with the other L-16b
modules (crossover, energy, figures).

Crashed episodes are not removed here: their RMSE (often tens of metres) enters the means as is. The envelope fit leaves them out and reports a crash table (:func:`latmpc.analysis.envelope.crash_table`); read this module's results next to it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from latmpc.analysis.envelope import _f, _jsonable, _n, load_episode_rows

REFERENCE_CLOCK = "LIVE"
PROXY_ORDER = ("CONSTANT", "QUANTILE", "REPLAY")   # report order; other clocks follow, sorted
# [assume] (final key set fixed by L-13 PREREG) A configuration is matched across clocks on
# configuration-level fields only, plus a named ref_id: not on S / U (per-episode means of
# S_used / U_used, so they differ between clocks) and not on device (proxy rows carry their own
# label, e.g. synthetic-injector). device_mode is left out too: proxy rows leave it empty.
# Override with ``config_keys``; tie proxy device labels to LIVE devices with ``device_map``.
CONFIG_KEYS = ("model", "policy", "contention")
# [assume] The manifest has no mean-latency column (DESIGN §3.6 lists p50/p95/p99), so the first
# of these that parses stands in for "mean latency"; with today's schema that is p50 (median).
MEAN_LATENCY_COLUMNS = ("lat_mean", "mean_latency", "p50")
DEFAULT_RESULTS = Path(__file__).resolve().parents[2] / "results"


# --------------------------------------------------------------------------- shared IO

def read_raw(source) -> list[dict]:
    """Manifest path or iterable of row dicts -> list of dicts (the file is opened read-only)."""
    if isinstance(source, (str, Path)):
        with open(source, newline="", encoding="utf-8") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    return [dict(r) for r in source]


def write_report(out, name: str, rep: dict, md: str, manifest=None) -> dict:
    """Write ``<out>/<name>.json`` and ``<out>/<name>.md``; refuses to overwrite the manifest."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / f"{name}.json", "md": out / f"{name}.md"}
    if manifest is not None:
        man = Path(manifest).resolve()
        if any(p.resolve() == man for p in paths.values()):
            raise SystemExit("refusing to overwrite the manifest")
    paths["json"].write_text(json.dumps(_jsonable(rep), indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
    paths["md"].write_text(md, encoding="utf-8")
    return paths


def rows_banner(run_ids: Sequence[str]) -> str:
    """The first line every L-16b markdown report carries: which episode rows it used."""
    ids = list(run_ids)
    return f"Rows: {len(ids)} episode rows; run IDs: {', '.join(ids) if ids else 'none'}"


def cell_label(cell: tuple, keys: Sequence[str] = CONFIG_KEYS) -> str:
    """Readable configuration name: the non-empty ``key=value`` parts of a cell tuple."""
    parts = [f"{k}={v}" for k, v in zip(keys, cell) if v != ""]
    if len(cell) > len(keys) and cell[len(keys)]:
        parts.append(f"ref_id={cell[len(keys)]}")
    return ",".join(parts)


# --------------------------------------------------------------------------- statistics

def rankdata(x) -> np.ndarray:
    """Ranks 1..n with ties given their average rank (scipy's ``method='average'``)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    """Spearman's rho = Pearson correlation of average ranks; NaN if n < 2 or a side is constant."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("length mismatch")
    if len(a) < 2:
        return float("nan")
    ra, rb = rankdata(a), rankdata(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = math.sqrt(float(ra @ ra) * float(rb @ rb))
    return float(ra @ rb) / den if den > 0 else float("nan")


def mmrv(ref, proxy) -> float:
    """Mean maximum rank violation (SIMPLER / RoboArena).

    ``MMRV = (1/N) sum_i max_j |r_i - r_j| * 1[sign(p_i - p_j) != sign(r_i - r_j)]`` with
    reference values ``r`` (LIVE) and proxy values ``p``, in the units of ``r``. 0 for a proxy
    that orders every pair as the reference does; a tie on one side only counts as a violation.
    NaN for N = 0.
    """
    r, p = np.asarray(ref, dtype=float), np.asarray(proxy, dtype=float)
    if len(r) != len(p):
        raise ValueError("length mismatch")
    if len(r) == 0:
        return float("nan")
    dr = r[:, None] - r[None, :]
    viol = np.sign(p[:, None] - p[None, :]) != np.sign(dr)
    return float(np.mean(np.max(np.abs(dr) * viol, axis=1)))


def r2_simple(x, y) -> float:
    """R^2 of the OLS fit y ~ a + b x (NaN if n < 3 or x or y is constant)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    X = np.column_stack([np.ones(len(x)), x])
    c, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ c
    return 1.0 - float(res @ res) / float(((y - y.mean()) ** 2).sum())


# --------------------------------------------------------------------------- configurations

def config_means(rows) -> dict:
    """``{clock: {cell: {"mean", "n_seeds", "run_ids"}}}`` from rows loaded with CONFIG_KEYS cells.

    [assume] The configuration value is the arithmetic mean of the target over seeds (episodes);
    Spearman is unaffected by the choice, MMRV is in the target's units (m for rmse_pos).
    """
    groups: dict = {}
    for r in rows:
        groups.setdefault(r.clock, {}).setdefault(r.cell, []).append(r)
    return {clk: {cell: {"mean": float(np.mean([r.y for r in rs])), "n_seeds": len(rs),
                         "run_ids": [r.run_id for r in rs]}
                  for cell, rs in sorted(cells.items())}
            for clk, cells in sorted(groups.items())}


def _proxy_clocks(clocks) -> list:
    rest = sorted(c for c in clocks if c not in PROXY_ORDER and c != REFERENCE_CLOCK)
    return [c for c in PROXY_ORDER if c in clocks] + rest


def compare_clocks(means: Mapping, reference: str = REFERENCE_CLOCK,
                   keys: Sequence[str] = CONFIG_KEYS) -> dict:
    """Per non-reference clock: Spearman and MMRV against the reference over shared configs.

    Returns ``{clock: {n_shared, spearman, mmrv, configs: [{config, ref, proxy}], skipped:
    [{config, reason}], note}}``. Skipped entries are configurations present under only one of
    the two clocks. Spearman is NaN below two shared configurations.
    """
    ref = means.get(reference, {})
    out = {}
    for clk in _proxy_clocks(means):
        prox = means[clk]
        shared = sorted(set(ref) & set(prox))
        skipped = ([{"config": cell_label(c, keys), "reason": f"only under {reference}"}
                    for c in sorted(set(ref) - set(prox))]
                   + [{"config": cell_label(c, keys), "reason": f"only under {clk}"}
                      for c in sorted(set(prox) - set(ref))])
        r = [ref[c]["mean"] for c in shared]
        p = [prox[c]["mean"] for c in shared]
        note = ""
        if len(shared) < 2:
            note = f"{len(shared)} shared configuration(s): ranking undefined"
        out[clk] = {"n_shared": len(shared), "spearman": spearman(r, p) if shared else float("nan"),
                    "mmrv": mmrv(r, p), "configs": [{"config": cell_label(c, keys), "ref": a, "proxy": b}
                                                    for c, a, b in zip(shared, r, p)],
                    "skipped": skipped, "note": note}
    return out


# --------------------------------------------------------------------------- L2 regression

def _mean_latency(raw: Mapping):
    for k in MEAN_LATENCY_COLUMNS:
        v = _f(raw.get(k))
        if v is not None and v > 0:
            return v, k
    return None, None


def _p95(raw: Mapping):
    v = _f(raw.get("p95"))
    if v is not None and v > 0:
        return v
    lam = _f(raw.get("lambda"))      # Lambda = p95 / 0.01 s (DESIGN §3.5)
    return lam * 0.01 if lam is not None and lam > 0 else None


def latency_regression(rows, raw_by_id: Mapping, clock: str | None = REFERENCE_CLOCK) -> dict:
    """R^2 of log(target) on each of log mean latency, log p95 and miss rate, one at a time.

    [assume] Episode rows (not configuration means) of one clock, LIVE by default: the measured
    latency statistics belong to the LIVE runs; ``clock=None`` pools all clocks. Rows without a
    usable latency column are counted in ``n_missing``; all three fits use the same rows.
    """
    use = [r for r in rows if clock is None or r.clock == clock]
    xs = {"log_mean_latency": [], "log_p95": [], "miss_rate": []}
    ys, cols, missing = [], set(), 0
    for r in use:
        raw = raw_by_id.get(r.run_id, {})
        mean, col = _mean_latency(raw)
        p95 = _p95(raw)
        if mean is None or p95 is None:
            missing += 1
            continue
        cols.add(col)
        xs["log_mean_latency"].append(math.log(mean))
        xs["log_p95"].append(math.log(p95))
        xs["miss_rate"].append(r.m)
        ys.append(math.log(r.y))
    out = {"clock": clock, "n": len(ys), "n_missing": missing,
           "mean_latency_column": sorted(cols), "r2": {k: r2_simple(v, ys) for k, v in xs.items()}}
    finite = {k: v for k, v in out["r2"].items() if v == v}
    out["best"] = max(finite, key=finite.get) if finite else None
    return out


# --------------------------------------------------------------------------- report

def match_rows(rows, config_keys: Sequence[str] = CONFIG_KEYS, reference: str = REFERENCE_CLOCK,
               device: str | None = None, device_map: Mapping | None = None):
    """Rows loaded with cells ``(device,) + config_keys (+ ref)`` -> ``(rows, skipped, keys)``.

    ``device``: keep only the reference-clock rows of that device (proxy rows are kept).
    ``device_map``: proxy device label -> reference device; when given, the (mapped) device is
    part of the match key, so each proxy device only matches its own LIVE device.
    """
    out, skipped = [], []
    for r in rows:
        if device is not None and r.clock == reference and r.device != device:
            skipped.append({"run_id": r.run_id, "reason": f"{reference} device={r.device} filtered"})
            continue
        if device_map is not None:
            dev = r.device if r.clock == reference else device_map.get(r.device, r.device)
            out.append(replace(r, cell=(dev,) + r.cell[1:]))
        else:
            out.append(replace(r, cell=r.cell[1:]))
    keys = (("device",) if device_map is not None else ()) + tuple(config_keys)
    return out, skipped, keys


def analyse(source, target: str = "rmse_pos", reference: str = REFERENCE_CLOCK,
            regression_clock: str | None = REFERENCE_CLOCK,
            config_keys: Sequence[str] = CONFIG_KEYS, device: str | None = None,
            device_map: Mapping | None = None) -> dict:
    """All L2 numbers from a manifest path or row dicts (non-finite numbers become None).

    See :func:`match_rows` for ``device`` / ``device_map``; ``config_keys`` overrides
    CONFIG_KEYS.
    """
    raw = read_raw(source)
    rows, skipped = load_episode_rows(raw, target=target,
                                      cell_keys=("device",) + tuple(config_keys))
    rows, sk2, keys = match_rows(rows, config_keys, reference, device, device_map)
    skipped += sk2
    means = config_means(rows)
    rep = {"target": target, "reference": reference, "n_rows": len(rows), "skipped_rows": skipped,
           "run_ids": [r.run_id for r in rows], "config_keys": list(keys),
           "device": device, "device_map": dict(device_map) if device_map else None,
           "n_configs": {c: len(v) for c, v in means.items()}, "notes": []}
    if reference not in means:
        rep["notes"].append(f"no {reference} rows: nothing to rank against")
    live_devs = sorted({r.device for r in rows if r.clock == reference})
    if len(live_devs) > 1 and device_map is None:
        rep["notes"].append(f"WARNING {reference} rows pooled across devices "
                            f"({', '.join(live_devs)}): pass device= or device_map=")
    rep["clocks"] = compare_clocks(means, reference, keys)
    rep["regression"] = latency_regression(rows, {r.get("run_id", ""): r for r in raw},
                                           regression_clock)
    return _jsonable(rep)


def spearman_for(rep: dict, clock: str):
    """Spearman of ``clock`` against LIVE from an :func:`analyse` report (None if undefined)."""
    return (rep.get("clocks", {}).get(clock) or {}).get("spearman")


def to_markdown(rep: dict) -> str:
    L = [f"# Clock ranking vs {rep['reference']} ({rep['target']}, configuration means over seeds)",
         "", rows_banner(rep["run_ids"]), "", "Match key: " + ", ".join(rep["config_keys"])
         + (f"; device map {rep['device_map']}" if rep.get("device_map") else "") + ".",
         "", f"Rows used: {rep['n_rows']}; skipped rows: {len(rep['skipped_rows'])}; configurations "
         "per clock: " + (", ".join(f"{k} {v}" for k, v in rep["n_configs"].items()) or "none") + "."]
    L += [f"- note: {n}" for n in rep["notes"]]
    L += ["", "| clock | shared configs | Spearman | MMRV | skipped configs | note |",
          "|---|---|---|---|---|---|"]
    for clk, c in rep["clocks"].items():
        L.append(f"| {clk} | {c['n_shared']} | {_n(c['spearman'])} | {_n(c['mmrv'], 4)} | "
                 f"{len(c['skipped'])} | {c['note']} |")
    for clk, c in rep["clocks"].items():
        if c["skipped"]:
            L += ["", f"Skipped for {clk}:"] + [f"- {s['config']}: {s['reason']}" for s in c["skipped"]]
    g = rep["regression"]
    L += ["", f"L2 regression, log({rep['target']}) on one predictor (clock {g['clock'] or 'all'}, "
          f"n = {g['n']}, rows without latency columns: {g['n_missing']}; mean latency from "
          f"{', '.join(g['mean_latency_column']) or 'n/a'}):", "",
          "| predictor | R^2 |", "|---|---|"]
    L += [f"| {k} | {_n(v)} |" for k, v in g["r2"].items()]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--target", default="rmse_pos")
    ap.add_argument("--reference", default=REFERENCE_CLOCK)
    ap.add_argument("--device", default=None, help=f"keep only this device's {REFERENCE_CLOCK} rows")
    ap.add_argument("--device-map", default=None,
                    help="proxy=live device pairs, comma-separated, e.g. synthetic-injector=cloud-x86")
    ap.add_argument("--config-keys", default=",".join(CONFIG_KEYS))
    ap.add_argument("--out", default=str(DEFAULT_RESULTS / "ranking"))
    a = ap.parse_args(argv)
    dmap = (dict(kv.split("=", 1) for kv in a.device_map.split(",") if kv)
            if a.device_map else None)
    rep = analyse(a.manifest, a.target, a.reference, device=a.device, device_map=dmap,
                  config_keys=[k for k in a.config_keys.split(",") if k])
    rep["manifest"] = str(a.manifest)
    md = to_markdown(rep)
    print(md)
    paths = write_report(a.out, "ranking", rep, md, a.manifest)
    print("wrote " + ", ".join(str(p) for p in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
