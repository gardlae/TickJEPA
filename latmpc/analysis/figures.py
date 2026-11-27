"""L-16b figures, regenerated from the manifest: clock ranking, crossover, energy.

    python3 -m latmpc.analysis.figures --manifest manifest.csv [--out dir] [--formats pdf,png]

* :func:`fig_clock_rank`: per proxy clock, configuration means under that clock against LIVE
  (bet L2), Spearman and MMRV in each panel title (:mod:`latmpc.analysis.ranking`);
* :func:`fig_crossover`: target vs B per model (seed mean, +-1 std), B* and its CI (bet L3,
  :mod:`latmpc.analysis.crossover`);
* :func:`fig_energy`: per device, J/s vs target with the Pareto front, and the B-normalised view
  (arm L5, :mod:`latmpc.analysis.energy`).

Each takes a manifest path (or row dicts) and an output directory and returns the written paths.
Output is deterministic: no pyplot global state, the Agg canvas, fixed sizes, and no timestamps
or version strings in the file metadata, so the same manifest gives byte-identical files on the
same matplotlib/freetype install. The only module of L-16b that imports matplotlib.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from latmpc.analysis import crossover as xo  # noqa: E402
from latmpc.analysis import energy as en  # noqa: E402
from latmpc.analysis import ranking as rk  # noqa: E402
from latmpc.analysis.envelope import _n  # noqa: E402

FORMATS = ("pdf", "png")
METADATA = {"pdf": {"CreationDate": None, "ModDate": None, "Creator": None, "Producer": None},
            "png": {"Software": None}}
RC = {"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "svg.hashsalt": "latmpc",
      "pdf.compression": 6, "path.simplify": False}
DPI = 150
# fig.legend(loc="outside ...") is new in matplotlib 3.7. The Orin's venv sees Ubuntu 22.04's 3.5.1
# (--system-site-packages, setup_orin.sh); there legend_below falls back.
OUTSIDE_LEGEND = matplotlib.__version_info__ >= (3, 7)


def _new(ncols: int, width_per: float = 2.6, height: float = 2.4):
    fig = Figure(figsize=(max(ncols, 1) * width_per, height), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, max(ncols, 1), squeeze=False)[0]
    return fig, axes


def _save(fig, out, name: str, formats: Sequence[str]) -> list[Path]:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        if fmt not in METADATA:
            raise ValueError(f"format {fmt!r}: one of {sorted(METADATA)}")
        p = out / f"{name}.{fmt}"
        with matplotlib.rc_context(RC):
            fig.savefig(p, format=fmt, dpi=DPI, metadata=METADATA[fmt])
        paths.append(p)
    return paths


def legend_below(fig, ax, **kw):
    """A figure legend under the axes, ``fig.legend(loc="outside lower center", **kw)``, which constrained
    layout makes room for. Before matplotlib 3.7 (:data:`OUTSIDE_LEGEND` false) an Axes legend right of ``ax``
    instead, one column, with the entries fig.legend would collect: that version's constrained layout makes
    room for an Axes legend but not for a figure legend. Paper figures come from a current matplotlib."""
    if OUTSIDE_LEGEND:
        return fig.legend(loc="outside lower center", **kw)
    kw.pop("ncol", None)
    kw.setdefault("handles", [h for a in fig.axes for h in a.get_legend_handles_labels()[0]])
    return ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), **kw)


def _empty(ax, text: str):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_clock_rank(source, out, formats: Sequence[str] = FORMATS, rep: dict | None = None):
    rep = rep or rk.analyse(source)
    clocks = rep["clocks"]
    with matplotlib.rc_context(RC):
        fig, axes = _new(len(clocks))
        if not clocks:
            _empty(axes[0], "no proxy clock rows")
        for ax, (clk, c) in zip(axes, clocks.items()):
            if not c["configs"]:
                _empty(ax, f"{clk}: no configuration shared with {rep['reference']}")
                continue
            r = [x["ref"] for x in c["configs"]]
            p = [x["proxy"] for x in c["configs"]]
            ax.scatter(r, p, s=12, color="C0")
            lo, hi = min(r + p), max(r + p)
            ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls="--")
            ax.set_xlabel(f"{rep['reference']} {rep['target']}")
            ax.set_ylabel(f"{clk} {rep['target']}")
            ax.set_title(f"{clk}: rho={_n(c['spearman'], 2)}, MMRV={_n(c['mmrv'], 3)} "
                         f"(n={c['n_shared']})")
        return _save(fig, out, "fig_clock_rank", formats)


def fig_crossover(source, out, formats: Sequence[str] = FORMATS, rep: dict | None = None,
                  **kw):
    rep = rep or xo.analyse(source, **kw)
    with matplotlib.rc_context(RC):
        fig, axes = _new(1, width_per=3.4, height=2.6)
        ax = axes[0]
        if not rep["curves"]:
            _empty(ax, "no episode rows")
        for i, (m, c) in enumerate(rep["curves"].items()):
            std = [s if s is not None else 0.0 for s in c["std"]]
            ax.errorbar(c["B"], c["mean"], yerr=std, marker="o", ms=3, lw=1, capsize=2,
                        color=f"C{i}", label=m)
        res, ci = rep.get("result"), rep.get("ci")
        withheld = bool(rep.get("pooled")) and not rep.get("allow_pool")
        if res and res["status"] == "crossover" and not withheld:
            ax.axvline(res["bstar"], color="k", lw=0.8, ls="--", label="B*")
            if ci and not ci.get("unavailable"):
                lo = ci["lo"] if ci["lo"] is not None else res["bstar"]
                hi = ci["hi"] if ci["hi"] is not None else res["bstar"]
                if hi > lo:
                    ax.axvspan(lo, hi, color="0.85", zorder=0)
                # an open bound is drawn as an arrow from B* towards it, never shaded to the edge
                for is_open, sign in ((ci["lo_open"], -1), (ci["hi_open"], 1)):
                    if is_open:
                        ax.annotate("", xy=(0.5 + 0.45 * sign, 0.92), xycoords="axes fraction",
                                    xytext=(res["bstar"], 0.92),
                                    textcoords=("data", "axes fraction"),
                                    arrowprops={"arrowstyle": "->", "color": "0.4"})
        if rep["curves"]:
            ax.set_xscale("log")
            ax.set_xlabel("B (rollout steps per tick)")
            ax.set_ylabel(rep["target"])
            ax.legend(loc="best")
            st = res["status"] if res else "no JEPA/reference pair"
            if withheld:
                st = "pooled over " + "/".join(rep["pooled"]) + ": B* withheld"
            ax.set_title(f"B* = {_n(xo.bstar_value(rep), 0)} ({st})")
        return _save(fig, out, "fig_crossover", formats)


def fig_energy(source, out, formats: Sequence[str] = FORMATS, rep: dict | None = None):
    rep = rep or en.analyse(source)
    devs = rep["devices"]
    with matplotlib.rc_context(RC):
        fig, axes = _new(2, width_per=3.0)
        if not devs:
            for ax in axes:
                _empty(ax, "no rows with j_per_s")
        for i, (d, v) in enumerate(devs.items()):
            for ax, key, front in ((axes[0], "j_per_s", v["front"]),
                                   (axes[1], "j_per_B", v["front_B_normalised"])):
                P = v["points"]
                ax.scatter([p[key] for p in P], [p["target"] for p in P], s=10, color=f"C{i}",
                           alpha=0.6, label=d)
                fx = [P[j][key] for j in front]
                fy = [P[j]["target"] for j in front]
                ax.step(fx, fy, where="post", color=f"C{i}", lw=1)
        if devs:
            axes[0].set_xlabel("J/s")
            axes[1].set_xlabel("J/s per unit B")
            for ax in axes:
                ax.set_ylabel(rep["target"])
                if all(p["j_per_s"] > 0 for v in devs.values() for p in v["points"]):
                    ax.set_xscale("log")
                    ax.xaxis.set_minor_formatter(NullFormatter())
            axes[0].legend(loc="best")
            axes[0].set_title("Pareto front per device")
            axes[1].set_title("B-normalised")
        return _save(fig, out, "fig_energy", formats)


# Exploratory (2026-11-25): the lateness cliff against the age of the executed plan, from
# results/exploratory/sim-cliff/plan_age.json (its "by_age" block: "<model>/<track>/<miss policy>" -> age -> counts).
PLAN_AGE_SERIES = (("jepa_p2/esc2/shift", "JEPA, 3 m/s", "C0", "-", "o"),
                   ("jepa_p2/esc2/hold", "JEPA, 3 m/s, hold", "C0", ":", "s"),
                   ("jepa_p2/v1/shift", "JEPA, 2 m/s", "C2", "-", "^"),
                   ("jepa_p2/esc/shift", "JEPA, 7 m/s", "C3", "-", "v"),
                   ("exact/esc2/shift", "exact model, 3 m/s", "0.3", "--", "D"))
PLAN_AGE_MAX_MS = 400


def fig_plan_age(by_age: dict, out, formats: Sequence[str] = FORMATS, name: str = "fig_plan_age"):
    """Crash fraction (S 128-512 pooled) against the oldest plan executed, one line per model, track and miss
    policy in :data:`PLAN_AGE_SERIES` that has at least two ages; ages above :data:`PLAN_AGE_MAX_MS` are left out
    (every row there crashed)."""
    with matplotlib.rc_context(RC):
        fig, axes = _new(1, width_per=3.4, height=2.3)
        ax = axes[0]
        drawn = 0
        for key, label, color, ls, marker in PLAN_AGE_SERIES:
            s = by_age.get(key, {}).get("by_age", {})
            pts = sorted((int(a), c["crashed"] / c["n"]) for a, c in s.items() if c["n"] and int(a) <= PLAN_AGE_MAX_MS)
            if len(pts) < 2:
                continue
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, ls=ls, marker=marker, ms=3, lw=1.0,
                    label=label)
            drawn += 1
        if not drawn:
            _empty(ax, "no plan-age rows")
            return _save(fig, out, name, formats)
        ax.set_xlabel("oldest plan executed (ms): realised call interval + latency")
        ax.set_ylabel("fraction of runs crashed")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(40, PLAN_AGE_MAX_MS)
        ax.legend(loc="lower right", frameon=False)
        return _save(fig, out, name, formats)


def all_figures(source, out, formats: Sequence[str] = FORMATS, **crossover_kw) -> list[Path]:
    """All three figures; ``crossover_kw`` (device, policy, clock, jepa, reference, n_boot, ...)
    go to :func:`latmpc.analysis.crossover.analyse`."""
    raw = rk.read_raw(source)
    return (fig_clock_rank(raw, out, formats) + fig_crossover(raw, out, formats, **crossover_kw)
            + fig_energy(raw, out, formats))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--formats", default=",".join(FORMATS))
    ap.add_argument("--out", default=str(rk.DEFAULT_RESULTS / "figures"))
    for k in ("device", "policy", "clock", "jepa", "reference"):
        ap.add_argument(f"--{k}", default=None, help=f"crossover filter/choice: {k}")
    a = ap.parse_args(argv)
    kw = {k: getattr(a, k) for k in ("device", "policy", "clock", "jepa", "reference")}
    paths = all_figures(a.manifest, a.out, [f for f in a.formats.split(",") if f], **kw)
    run_ids = [r.get("run_id", "") for r in rk.read_raw(a.manifest) if r.get("kind") == "episode"]
    files = [{"file": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths]
    rep = {"manifest": str(a.manifest), "matplotlib": matplotlib.__version__,
           "crossover_filters": kw, "run_ids": run_ids, "files": files}
    md = "# L-16b figures\n\n" + rk.rows_banner(run_ids) + "\n\nRegenerated from `" + str(a.manifest) + "` with matplotlib " \
         + matplotlib.__version__ + ".\n\n| file | sha256 |\n|---|---|\n" \
         + "".join(f"| {f['file']} | `{f['sha256'][:16]}` |\n" for f in files)
    print(md)
    rk.write_report(a.out, "figures", rep, md, a.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
