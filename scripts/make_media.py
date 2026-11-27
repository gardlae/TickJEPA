#!/usr/bin/env python3
"""Render the README's figures from real simulator episodes (simulation only; nothing here flew).

  python3 scripts/make_media.py [--out docs/media] [--cliff-json runs/cliff/plan_age.json]

1. ``plan-age.gif``: the 3 m/s figure-eight flown twice by the exact-model MPPI planner (S = 256,
   U = 10, replanning every 50 ms, reference 0, seed 0), once with every plan charged 10 ms
   (the plan being executed is at most 60 ms old) and once charged 60 ms (a plan lands after the
   next replan boundary, so the next call waits for the one after: up to 160 ms old). The crash
   rule is the harness's own (``latmpc.crash``). Each panel shows the age of the plan the drone is
   executing at that moment.
2. ``cliff.png``: the crash fraction against the age of the oldest executed plan, from the
   ``plan_age.json`` that ``make cliff`` writes (``runs/cliff/plan_age.json``), exact model, the
   3 m/s track, pooled over S = 128-512, one line per replan period.

Needs matplotlib and pillow (both in requirements-lock.txt). About a minute on a laptop CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def find_root() -> Path:
    """The release root (this script's parent's parent), or experiments/latent-mpc in the source repo."""
    here = Path(__file__).resolve()
    if (here.parents[1] / "latmpc").is_dir():
        return here.parents[1]
    for p in here.parents:
        if (p / "experiments" / "latent-mpc" / "latmpc").is_dir():
            return p / "experiments" / "latent-mpc"
    raise SystemExit("cannot find the latmpc package above this script")


ROOT = find_root()
sys.path.insert(0, str(ROOT))

GREEN, ORANGE, RED, GREY, INK = "#2a6b55", "#d9480f", "#c92a2a", "#adb5bd", "#212529"
REF = {"kind": "lemniscate", "speed": 3.0, "period": 6.0, "ramp_s": 1.5}
CASES = (("const_lam1.csv", "each plan takes 10 ms"), ("const_lam6.csv", "each plan takes 60 ms"))


def fly(trace: str):
    """One episode under a CONSTANT clock; returns (positions, reference positions, plan age ms, metrics)."""
    import numpy as np
    from latmpc.runtime.loop import TICK_DT, run_from_config

    sets = ["model={kind: exact}", "mppi.S=256", "policy={kind: fixed, S: 256, U: 10}",
            f"clock={{mode: CONSTANT, trace: traces/synthetic/{trace}}}",
            "reference={kind: lemniscate, speed: 3.0, period: 6.0, ramp_s: 1.5}",
            "ref_seed=0", "seed=0", "device_name=sim-cpu"]
    res = run_from_config(ROOT / "configs" / "prereg" / "base_episode.yaml", overrides=sets)
    n = len(res.log["tick"])
    from latmpc.runtime.loop import episode_reference
    from latmpc.sim.quad import load_nominal
    ref, _ = episode_reference({"reference": REF, "ref_seed": 0}, n, load_nominal())
    k = np.arange(n)
    pt = np.asarray(res.log["plan_tick"], dtype=float)
    # Age at the end of tick k of the plan requested at plan_tick (the convention of plan_age.py, where a
    # plan's age at its replacement is the replan interval plus its landing delay).
    age_ms = np.where(pt >= 0, (k - pt + 1) * TICK_DT * 1000.0, np.nan)
    return res.x[:n, :3], ref.p[:n], age_ms, res.metrics


def plan_age_gif(out: Path) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FuncAnimation, PillowWriter
    from latmpc.runtime.loop import TICK_DT

    runs = [fly(trace) for trace, _ in CASES]
    ref = runs[0][1]
    lim_x = (ref[:, 0].min() - 0.8, ref[:, 0].max() + 0.8)
    lim_y = (ref[:, 1].min() - 0.8, ref[:, 1].max() + 0.8)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.0), dpi=90)
    fig.patch.set_facecolor("white")
    artists = []
    for ax, (pos, rp, age, met), (_, title) in zip(axes, runs, CASES):
        ax.plot(rp[:, 0], rp[:, 1], "--", color=GREY, lw=1.2)
        ax.set_xlim(*lim_x)
        ax.set_ylim(*lim_y)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#dee2e6")
        ax.set_title(title, color=INK, fontsize=12, pad=8)
        trail, = ax.plot([], [], color=GREEN, lw=2.0)
        dot, = ax.plot([], [], "o", color=GREEN, ms=9)
        target, = ax.plot([], [], "o", mfc="none", mec=GREY, ms=9, mew=1.5)
        ax.set_clip_on(True)
        txt = ax.text(0.03, -0.03, "", transform=ax.transAxes, va="top", fontsize=10.5, color=INK,
                      family="DejaVu Sans Mono", linespacing=1.5)
        badge = ax.text(0.5, 0.96, "", transform=ax.transAxes, ha="center", va="top", fontsize=15,
                        color=RED, weight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=RED, lw=1.2))
        crash_tick = int(round(met["t_fail_s"] / TICK_DT)) if met.get("crashed") else None
        artists.append((pos, rp, age, crash_tick, trail, dot, target, txt, badge))
    fig.suptitle("The same planner on the same 3 m/s figure-eight, replanning every 50 ms",
                 fontsize=12, color="#495057", y=0.985)
    fig.tight_layout(rect=(0, 0.15, 1, 0.95), w_pad=2.5)

    n = len(runs[0][0])
    stride = 5
    frames = list(range(0, n, stride)) + [n - 1] * 25          # hold the last frame for a second

    def draw(k):
        out_ = []
        for pos, rp, age, ct, trail, dot, target, txt, badge in artists:
            kk = k if ct is None else min(k, ct)
            colour = GREEN if ct is None or k < ct else RED
            lo = max(0, kk - 150)
            trail.set_data(pos[lo:kk + 1, 0], pos[lo:kk + 1, 1])
            trail.set_color(colour)
            dot.set_data([pos[kk, 0]], [pos[kk, 1]])
            dot.set_color(colour)
            target.set_data([rp[k, 0]], [rp[k, 1]])
            a, oldest = age[kk], np.nanmax(age[:kk + 1]) if np.isfinite(age[:kk + 1]).any() else 0.0
            txt.set_text(f"t = {k * TICK_DT:4.1f} s\nplan being flown: {0 if np.isnan(a) else a:3.0f} ms old\n"
                         f"oldest so far:    {oldest:3.0f} ms")
            badge.set_text(f"crashed at {ct * TICK_DT:.1f} s" if ct is not None and k >= ct else "")
            out_ += [trail, dot, target, txt, badge]
        return out_

    anim = FuncAnimation(fig, draw, frames=frames, blit=False)
    anim.save(out, writer=PillowWriter(fps=25))
    plt.close(fig)
    return [{"trace": t, "crashed": bool(m["crashed"]), "t_fail_s": m.get("t_fail_s"),
             "max_plan_age_ms": float(np.nanmax(a))} for (t, _), (_, _, a, m) in zip(CASES, runs)]


def cliff_png(src: Path, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = json.loads(src.read_text())["groups"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=110)
    ax.axvspan(100, 200, color=ORANGE, alpha=0.07, lw=0)
    ax.axvline(100, color=ORANGE, lw=1.2, ls="--")
    ax.text(103, 0.06, "crashes start once plans\nget older than about 100 ms", color=ORANGE, fontsize=10, va="bottom")
    styles = {"rt5": ("replan every 50 ms", GREEN, "o"), "rt10": ("every 100 ms", "#1971c2", "s"),
              "rt15": ("every 150 ms", "#7048e8", "D")}
    for rt, (label, colour, marker) in styles.items():
        g = groups.get(f"exact/esc2/shift/{rt}")
        if not g:
            continue
        pts = sorted((c["plan_age_ms"], c["pooled_128_512"]["frac"], c["pooled_128_512"]["n"]) for c in g.values())
        ax.plot([a for a, _, _ in pts], [f for _, f, _ in pts], marker=marker, color=colour, lw=0, ms=7, label=label)
        for (a0, f0, _), (a1, f1, _) in zip(pts, pts[1:]):   # dotted across ages no run can reach
            ax.plot([a0, a1], [f0, f1], color=colour, lw=1.6, ls="-" if a1 - a0 <= 30 else ":")
    ax.set_xlim(40, 190)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("oldest plan the drone executed (ms)")
    ax.set_ylabel("runs that crashed")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("3 m/s figure-eight, exact model, 18 runs per point (S = 128-512, simulation)",
                 fontsize=10, color="#495057", loc="left")
    fig.tight_layout()
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "media")
    ap.add_argument("--cliff-json", type=Path, default=ROOT / "runs" / "cliff" / "plan_age.json")
    ap.add_argument("--skip-gif", action="store_true")
    a = ap.parse_args()
    a.out, a.cliff_json = a.out.resolve(), a.cliff_json.resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)                      # config and trace paths are relative to the root
    if not a.skip_gif:
        print(json.dumps(plan_age_gif(a.out / "plan-age.gif")))
    if a.cliff_json.is_file():
        cliff_png(a.cliff_json, a.out / "cliff.png")
    else:
        print(f"no {a.cliff_json}: run `make cliff` first for cliff.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
