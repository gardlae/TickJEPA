"""One device point, summarised from the manifest (P-04, written for the RTX 5080 window of 2026-11-13/14).

    python3 -m latmpc.analysis.device_point --manifest manifest.csv --device rtx5080 \\
        --episodes-dir results/episodes/rtx5080 --out results/device/rtx5080

Writes ``summary.md``, ``timing.csv``, ``live.csv`` and four figures (pdf + png) into ``--out``:

* timing: one line per (model, what, CUDA graphs used, backend, precision, power mode, exact substep, torch
  threads, trace root, S, U), latest run kept (the key of ``latmpc.analysis.timing_card``, L-44 fix A: runs of
  another protocol, substep, thread count or session directory are other cells, not re-runs); p50/p95/p99 in
  ms, Lambda at 100 Hz (p95 / 10 ms), J per call and mean W (``j_per_s``) from the row, the idle W of the device.
* live: LIVE ``episode`` rows grouped by (model variant, policy, contention, S); mean and sample std over seeds
  of miss rate, Lambda, position and attitude RMSE, the run IDs. The model variant appends ``+graphs`` when the
  row's config is a ``*_graphs.yaml``. GPU energy per episode: the NVML counter (``power_*.csv`` in
  ``--episodes-dir``, from ``latmpc.timing.nvml``) differenced over the closed-loop window that the row's notes
  carry (``loop_unix0`` / ``loop_unix1``); mean W is that energy over the window. GPU board only, not the host.

Every number in ``summary.md`` sits next to its manifest run IDs. Reads only; appends nothing.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

from latmpc.analysis.timing_card import parse_notes, trace_root

DEADLINE_S = 0.010
SHORT_WINDOW_S = 2.0   # energy windows shorter than this are not reported (critic, P-04)
# Categorical slots 1-5 of the dataviz reference palette, in fixed order (blue, orange, aqua, yellow,
# magenta), plus a marker and line style per slot so identity never rests on colour alone.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6")
MARKERS = ("o", "s", "^", "D", "v", "P")
STYLES = ("-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)))
MODEL_ORDER = ("exact", "nominal", "jepa", "jepa_p2", "jepa_p2+graphs", "pred")
# Colour follows the entity, never its position in a figure: one fixed (colour, marker, line style) per model
# variant, the same in every figure; "+graphs" variants keep their model's hue with a dash-dot line.
ENTITY = {"exact": (SERIES[0], "o", "-"), "jepa_p2": (SERIES[1], "s", "--"), "jepa_p2+graphs": (SERIES[1], "^", "-."),
          "pred": (SERIES[3], "D", ":"), "jepa": (SERIES[2], "v", "--"), "jepa+graphs": (SERIES[2], "P", "-."),
          "pred_phys": (SERIES[4], "X", ":"), "nominal": (SERIES[5], "h", "-")}


def _style(name: str):
    return ENTITY.get(name, ("#5f5e5a", "o", "-"))


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def read_manifest(path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _order(name: str) -> tuple:
    return (MODEL_ORDER.index(name) if name in MODEL_ORDER else len(MODEL_ORDER), name)


# ---------------------------------------------------------------- timing

def timing_table(rows: list[dict], device: str) -> tuple[list[dict], dict | None]:
    cells: dict[tuple, dict] = {}
    idle = None
    for r in sorted((r for r in rows if r.get("kind") == "timing" and r.get("device") == device),
                    key=lambda r: r.get("run_id", "")):
        if r.get("policy") == "idle":
            idle = {"w": _f(r.get("j_per_s")), "run_id": r["run_id"]}
            continue
        n = parse_notes(r.get("notes", ""))
        p50, p95, p99, S, U = (_f(r.get(k)) for k in ("p50", "p95", "p99", "S", "U"))
        if None in (p50, p95, p99, S, U):
            continue
        graphs = n.get("graphs_used", "").strip() == "1"
        key = (r.get("model", ""), n.get("what", ""), graphs, n.get("backend", ""), n.get("precision", ""),
               r.get("device_mode", ""), n.get("exact_dt_sim", ""), n.get("torch_threads", ""),
               trace_root(r.get("trace_path", "")), int(S), int(U))
        cells[key] = {"model": key[0], "what": key[1], "graphs": int(graphs), "backend": key[3],
                      "precision": key[4], "mode": key[5], "substep": key[6], "threads": key[7], "root": key[8],
                      "S": key[9], "U": key[10], "p50_ms": p50 * 1e3, "p95_ms": p95 * 1e3,
                      "p99_ms": p99 * 1e3, "lambda_100hz": p95 / DEADLINE_S,
                      "j_per_call": _f(n.get("j_per_call")), "mean_w": _f(r.get("j_per_s")),
                      "graphs_asked": int(n.get("cuda_graphs", "").strip() == "1"),
                      "window_s": _f(r.get("wall_s")), "run_id": r["run_id"]}
    out = [cells[k] for k in sorted(cells, key=lambda k: (_order(k[0]),) + k[1:9] + (k[10], k[9]))]
    return out, idle


SERIES_KEY = ("model", "graphs", "backend", "precision", "mode", "substep", "threads", "root")
ALT_MARKERS = ("x", "*", "<", ">", "p")          # none of them is a model variant's (ENTITY)
ALT_STYLES = (":", (0, (1, 1)), (0, (5, 2, 1, 2)), (0, (2, 2)), (0, (6, 1, 1, 1, 1, 1)))


def series_key(c: dict) -> tuple:
    """A timing cell's line in the figure: its key without S and U."""
    return tuple(c[k] for k in SERIES_KEY)


# ---------------------------------------------------------------- power log

def load_power(ep_dir) -> list[tuple]:
    """(t_unix, energy_mJ, power_mW) from every ``power_*.csv`` in ``ep_dir``, time-sorted."""
    pts = []
    for p in sorted(Path(ep_dir).glob("power_*.csv")) if ep_dir else []:
        with open(p, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                t, e, w = _f(r.get("t_unix")), _f(r.get("energy_mj")), _f(r.get("power_mw"))
                if t is not None and e is not None:
                    pts.append((t, e, w))
    pts.sort()
    return pts


def mean_power_reading(pts, t0: float, t1: float) -> float | None:
    """Mean of NVML's power readings (W) with t0 <= t <= t1: the second estimate beside the counter.
    On the RTX 5080 the two agree at steady load (148.7 vs 149.1 W) but not under the bursty LIVE load (counter
    about 0.8x the readings, 2026-11-14), with no reference meter to say which is right."""
    v = [p[2] for p in pts if t0 <= p[0] <= t1 and len(p) > 2 and p[2] is not None]
    return st.fmean(v) / 1000.0 if v else None


def energy_between(pts, t0: float, t1: float) -> float | None:
    """J between unix times t0 and t1 by linear interpolation of the counter; None outside the log.
    Two power files never overlap in time (one per live phase), but the counter is monotonic over the driver
    lifetime, so interpolation across a gap between files would still be correct; a window must not span a gap
    longer than 1 s, which is refused (None)."""
    if not pts or t1 <= t0:
        return None
    ts = [p[0] for p in pts]

    def at(t):
        i = bisect.bisect_left(ts, t)
        if i == 0 or i == len(ts):
            return None
        (ta, ea), (tb, eb) = pts[i - 1][:2], pts[i][:2]
        if tb - ta > 1.0:
            return None
        return ea + (eb - ea) * (t - ta) / (tb - ta)

    e0, e1 = at(t0), at(t1)
    return None if e0 is None or e1 is None else (e1 - e0) / 1000.0


# ---------------------------------------------------------------- live

def variant(r: dict) -> str:
    """Model name, plus ``+graphs`` when the row says CUDA graphs ran (notes ``graphs_used=1``, P-04) or, for
    rows without that note, when its device_mode carries ``+cudagraphs``."""
    n = parse_notes(r.get("notes", ""))
    if "graphs_used" in n:
        g = n["graphs_used"].strip() == "1"
    else:
        g = "+cudagraphs" in (r.get("device_mode") or "")
    out = r.get("model", "") + ("+graphs" if g else "")
    notes = r.get("notes", "")
    # "ckpt=weights/ckpt/g1gpu-jepa_p2-s1.pt" (P-04 rows) or "ckpt=g1long-jepa_p2-s0" (devpoint-v0 rows)
    m = re.search(r"ckpt=\S*?(g1\w*)-\w+-s(\d+)(?:\.pt)?(?:\s|;|$)", notes)
    if m and m.group(1) != "g1gpu":   # another training recipe (e.g. devpoint-v0's g1long checkpoints)
        out += f" {m.group(1)}"
    if m and m.group(2) != "0":       # rows without a ckpt note used the configs' seed-0 checkpoints
        out += f" ckpt-s{m.group(2)}"
    proto = re.search(r"protocol=([\w.-]+)", notes)
    if proto:                         # a fixed protocol's rows (run_device_point.sh) stay apart from the grid
        out += f" [{proto.group(1)}]"
    return out


def session(r: dict) -> str:
    """LIVE session: N for episodes logged under a ``sessionN`` directory (run_5080_device.sh phases live2, gru3),
    else "1"."""
    m = re.search(r"/session(\d+)/", r.get("trace_path") or "")
    return m.group(1) if m else "1"


def index_variant(key: str) -> str:
    """run_5080_device.sh model key -> variant name: ``jepa_p2_graphs@s1`` -> ``jepa_p2+graphs ckpt-s1``."""
    base, _, seed = key.partition("@s")
    base = {"jepa_p2_graphs": "jepa_p2+graphs"}.get(base, base)
    return base + (f" ckpt-s{seed}" if seed and seed != "0" else "")


def load_failures(ep_dir) -> dict[tuple, int]:
    """Failed episodes per (variant, policy, contention, S) from ``episodes_index.csv`` (they have no row)."""
    f = Path(ep_dir or "") / "episodes_index.csv"
    out: dict[tuple, int] = defaultdict(int)
    if not ep_dir or not f.exists():
        return out
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r.get("status", "ok") != "ok":
                S = r.get("S", "")
                key = (index_variant(r.get("model", "")), r.get("policy", ""),
                       r.get("contention", "") or "none", "anytime" if S == "anytime" else int(S),
                       (re.search(r"/session(\d+)/", r.get("log_dir", "")) or [None, "1"])[1])
                out[key] += 1
    return out


def ref_kernels(r: dict) -> str:
    """Which references a LIVE row flew (L-47): its ``ref_kernels=`` note; rows without it predate L-47 and
    flew ``DEFAULT_KERNELS`` (mean speed 0.34 m/s), not the calibrated 2.0 m/s of the training data."""
    return parse_notes(r.get("notes", "")).get("ref_kernels", "default")


def live_table(rows: list[dict], device: str, power=None, failures=None) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("kind") != "episode" or r.get("device") != device or r.get("clock") != "LIVE":
            continue
        pol = r.get("policy", "").split("/")[0]
        S = _f(r.get("S"))
        Sk = "anytime" if pol == "anytime" else (int(round(S)) if S is not None else "")
        groups[(variant(r), pol, r.get("contention", "") or "none", Sk, session(r), ref_kernels(r))].append(r)
    out = []

    def ms(vals):
        v = [x for x in vals if x is not None]
        if not v:
            return None, None
        return st.fmean(v), (st.stdev(v) if len(v) > 1 else None)

    for key in sorted(groups, key=lambda k: (_order(k[0].split()[0]), k[0], k[1], k[2] != "none", k[2],
                                             k[3] if isinstance(k[3], int) else 10 ** 9, k[4], k[5])):
        g = sorted(groups[key], key=lambda r: r["run_id"])
        e_w, p_w = [], []
        for r in g:
            n = parse_notes(r.get("notes", ""))
            t0, t1 = _f(n.get("loop_unix0")), _f(n.get("loop_unix1"))
            e = energy_between(power, t0, t1) if (power and t0 and t1) else None
            e_w.append(None if e is None else e / (t1 - t0))
            p_w.append(mean_power_reading(power, t0, t1) if (power and t0 and t1) else None)
        row = {"model": key[0], "policy": key[1], "contention": key[2], "S": key[3], "session": key[4],
               "ref": key[5], "n": len(g), "failed": (failures or {}).get(key[:5], 0),
               "S_used": ms([_f(r.get("S")) for r in g])[0]}
        for col, name in (("miss_rate", "miss"), ("lambda", "lambda"), ("rmse_pos", "rmse_pos"),
                          ("rmse_att", "rmse_att"), ("p95", "p95")):
            row[name + "_mean"], row[name + "_sd"] = ms([_f(r.get(col)) for r in g])
        row["gpu_w_mean"], row["gpu_w_sd"] = ms(e_w)
        row["gpu_w_read_mean"], row["gpu_w_read_sd"] = ms(p_w)
        row["run_ids"] = " ".join(r["run_id"] for r in g)
        out.append(row)
    return out


# ---------------------------------------------------------------- output

def _fmt(v, nd=3):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return f"{v:.{nd}g}" if abs(v) < 1e4 else f"{v:.0f}"


def _pm(m, s, nd=3):
    if m is None:
        return ""
    return _fmt(m, nd) + ("" if s is None else f" ± {_fmt(s, 2)}")


def write_csv(path, table: list[dict]) -> None:
    if not table:
        Path(path).write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]), lineterminator="\n")
        w.writeheader()
        for r in table:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def summary_md(device: str, timing, idle, live) -> str:
    L = [f"# Device point: {device}", "",
         "Generated by `python3 -m latmpc.analysis.device_point` from `manifest.csv`; every value names its run.",
         "Exploratory: recorded before the PREREG freeze (L-13), so none of this is a pilot or sweep result.", ""]
    L += ["## Timing card (torch, latest run per cell)", ""]
    if idle:
        L += [f"Idle GPU board power: {_fmt(idle['w'])} W (`{idle['run_id']}`). J per call is not idle-subtracted and "
              "comes from the NVML energy counter, which read about 20 % below NVML's power readings under bursty "
              "load on this GPU (see the LIVE section): an uncertain estimate, not calibrated against a meter.", ""]
    L += [f"J/call and W are blank where the measured window was under {SHORT_WINDOW_S:g} s: the NVML counter "
          "advances about every 100 ms, so such windows carry errors of tens of per cent.", ""]
    roots = len({c["root"] for c in timing}) > 1         # show the trace root only when there are several
    L += ["A cell is (model, what, graphs, backend, precision, mode, substep, threads, trace root, S, U): runs that "
          "differ in any of them are separate lines, never re-runs of one another. substep: the exact model's "
          "integration step (`exact_dt_sim`, blank = the config's); threads: torch's intra-op threads in the timing "
          "process; trace root: the run's session directory (the part of `trace_path` before `/timing/`, else its "
          "directory)" + (", a column because this device has several." if roots else "."), ""]
    L += ["| model | what | graphs | backend | precision | mode | substep s | threads | " + ("root | " if roots else "")
          + "S | U | p50 ms | p95 ms | p99 ms | Λ@100 Hz | J/call | W | run |",
          "|---|---|---|---|---|---|---:|---:|" + ("---|" if roots else "") + "---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for c in timing:
        g = "yes" if c["graphs"] else ("asked, fell back" if c["graphs_asked"] else "no")
        short = c["window_s"] is not None and c["window_s"] < SHORT_WINDOW_S
        jc, w = (None, None) if short else (c["j_per_call"], c["mean_w"])
        L.append(f"| {c['model']} | {c['what']} | {g} | {c['backend']} | {c['precision']} | {c['mode']} | "
                 f"{c['substep']} | {c['threads']} | " + (f"`{c['root']}` | " if roots else "")
                 + f"{c['S']} | {c['U']} | {_fmt(c['p50_ms'])} | "
                 f"{_fmt(c['p95_ms'])} | {_fmt(c['p99_ms'])} | {_fmt(c['lambda_100hz'])} | {_fmt(jc)} | "
                 f"{_fmt(w)} | `{c['run_id']}` |")
    L += ["", "## LIVE closed loop at 100 Hz (mean ± sd over seeds; S = samples per call, anytime = mean used)", "",
          "GPU W: NVML GPU-board power over the closed-loop window, two ways: from the energy counter (`ctr`) and "
          "as the mean of the power readings (`read`). They agree at steady load but differ by about 20 % under this "
          "bursty load and there is no reference meter, so treat either as uncertain by that much. Under "
          "contention both include the neighbour. `failed` counts episodes that wrote no row (episodes_index.csv).",
          ""]
    if any(r["ref"] == "default" for r in live):
        L += ["**Slow references (L-47):** rows with ref `default` flew `DEFAULT_KERNELS` references (mean speed "
              "0.34 m/s), not the calibrated 2.0 m/s of the training data and the paper, because the episode loop "
              "passed no kernels before L-47. Their miss rate and Λ stand; their tracking errors are not comparable "
              "with rows that flew calibrated references (ref `calibrated`).", ""]
    L += ["| model | policy | contention | S | session | ref | n | failed | miss rate | Λ | pos. RMSE m | att. RMSE deg | "
          "GPU W ctr | GPU W read | runs |",
          "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in live:
        S = r["S"] if r["S"] != "anytime" else f"anytime ({_fmt(r['S_used'])})"
        L.append(f"| {r['model']} | {r['policy']} | {r['contention']} | {S} | {r['session']} | {r['ref']} | {r['n']} | {r['failed']} | "
                 f"{_pm(r['miss_mean'], r['miss_sd'])} | {_pm(r['lambda_mean'], r['lambda_sd'])} | "
                 f"{_pm(r['rmse_pos_mean'], r['rmse_pos_sd'])} | {_pm(r['rmse_att_mean'], r['rmse_att_sd'])} | "
                 f"{_pm(r['gpu_w_mean'], r['gpu_w_sd'])} | {_pm(r['gpu_w_read_mean'], r['gpu_w_read_sd'])} | "
                 f"`{r['run_ids'].split()[0]}` … ({r['n']}) |")
    L.append("")
    return "\n".join(L)


def figures(device: str, timing, live, out, formats=("pdf", "png")) -> list[Path]:
    from latmpc.analysis.figures import _empty, _new, _save, legend_below
    paths = []
    # 1. p95 plan latency vs S at U = 10, one line per timing key without S (series_key): cells of another
    #    precision, mode, substep or thread count get their own line (same colour as their model, own marker)
    plan10 = [c for c in timing if c["what"] == "plan" and c["U"] == 10]
    series = sorted({series_key(c) for c in plan10}, key=lambda k: (_order(k[0]), k[1:]))
    vary = [i for i in range(2, len(SERIES_KEY) - 1) if len({k[i] for k in series}) > 1]   # the root: below
    unit = {"substep": "dt {} s", "threads": "{} thr"}
    labels = [k[0] + (" + CUDA graphs" if k[1] else "")
              + (f" ({', '.join(unit.get(SERIES_KEY[i], '{}').format(k[i]) for i in vary if k[i] != '')})"
                 if any(k[i] != "" for i in vary) else "") for k in series]
    labels = [lb + (f" [{k[-1]}]" if labels.count(lb) > 1 else "")    # same settings, another trace root
              for lb, k in zip(labels, series)]
    below = max(map(len, labels), default=0) > 28     # long labels: legend under the plot, two columns
    fig, (ax,) = _new(1, 6.4 if below else 4.6, 2.6 + (0.16 * math.ceil(len(series) / 2) if below else 0.0))
    seen: dict[str, int] = defaultdict(int)
    for k, label in zip(series, labels):
        name = k[0] + ("+graphs" if k[1] else "")
        col, mk, ls = _style(name)
        j = seen[name]
        seen[name] += 1
        if j:       # another line of the same model variant: a marker and dash no variant uses
            mk, ls = ALT_MARKERS[(j - 1) % len(ALT_MARKERS)], ALT_STYLES[(j - 1) % len(ALT_STYLES)]
        pts = sorted((c["S"], c["p95_ms"]) for c in plan10 if series_key(c) == k)
        ax.plot(*zip(*pts), color=col, marker=mk, ls=ls, lw=2, ms=4, label=label)
    if series:
        ax.axhline(10.0, color="#5f5e5a", lw=1, ls=":")
        ax.text(max(c["S"] for c in timing), 10.0, "10 ms deadline ", ha="right", va="bottom", fontsize=7,
                color="#5f5e5a")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("samples per call S (U = 10)")
        ax.set_ylabel("p95 plan latency (ms)")
        if below:
            legend_below(fig, ax, frameon=False, ncol=2, fontsize=6)
        else:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        ax.grid(alpha=0.25, lw=0.5)
    else:
        _empty(ax, "no timing rows")
    fig.suptitle(f"{device}: MPPI plan latency (p95)", fontsize=8)
    paths += _save(fig, out, f"{device}_timing_p95", formats)

    # 2-4. LIVE, no contention, Fixed policy: miss rate, position RMSE, GPU power vs S
    fixed = [r for r in live if r["policy"] == "fixed" and r["contention"] == "none" and isinstance(r["S"], int)
             and r["session"] == "1" and " ckpt-s" not in r["model"]]
    models = sorted({r["model"] for r in fixed}, key=_order)
    for name, col, ylabel, logy in (("live_miss", "miss", "deadline miss rate", False),
                                    ("live_rmse_pos", "rmse_pos", "position RMSE (m)", True),
                                    ("live_gpu_w", "gpu_w", "GPU board power (W)", False)):
        fig, (ax,) = _new(1, 4.6, 2.6)
        any_pts = False
        for m in models:
            pts = sorted((r["S"], r[col + "_mean"], r[col + "_sd"] or 0.0) for r in fixed
                         if r["model"] == m and r[col + "_mean"] is not None)
            if not pts:
                continue
            any_pts = True
            x, y, e = zip(*pts)
            colour, mk, ls = _style(m)
            ax.errorbar(x, y, yerr=e, color=colour, marker=mk, ls=ls, lw=2, ms=4, capsize=2, elinewidth=1,
                        label=m.replace("+graphs", " + CUDA graphs"))
        if any_pts:
            ax.set_xscale("log", base=2)
            if logy:
                ax.set_yscale("log")
            ax.set_xlabel("samples per call S (U = 10)")
            ax.set_ylabel(ylabel)
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0))
            ax.grid(alpha=0.25, lw=0.5)
        else:
            _empty(ax, "no LIVE rows")
        fig.suptitle(f"{device}: LIVE 100 Hz, no contention, Fixed(S); mean ± sd over seeds", fontsize=8)
        paths += _save(fig, out, f"{device}_{name}", formats)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--device", required=True)
    ap.add_argument("--episodes-dir", default=None, help="holds power_*.csv from latmpc.timing.nvml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--formats", default="pdf,png")
    a = ap.parse_args(argv)
    rows = read_manifest(a.manifest)
    timing, idle = timing_table(rows, a.device)
    live = live_table(rows, a.device, load_power(a.episodes_dir), load_failures(a.episodes_dir))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "timing.csv", timing)
    write_csv(out / "live.csv", live)
    (out / "summary.md").write_text(summary_md(a.device, timing, idle, live), encoding="utf-8")
    paths = figures(a.device, timing, live, out, tuple(a.formats.split(",")))
    print(f"device_point: {len(timing)} timing cells, {len(live)} LIVE groups -> {out} ({len(paths)} figure files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
