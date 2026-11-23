"""Contention generators for the edge sweeps (L-12; README §2 bet L2/L4, §3).

* :class:`GpuNeighbour`: a ViT-S/16 inference loop (random weights, batch 1,
  224x224, 30 Hz by default) in a **separate process**, a stand-in for a perception
  stack that shares the GPU with the planner.
* :class:`CpuStressor`: ``N`` worker processes doing numpy matmuls at a duty cycle.
* :class:`Stress` bundles both; every one is a context manager (``start``/``stop``)
  so a sweep script can wrap episodes. Each worker writes a CSV
  (``<log_dir>/<tag>_<kind>[<i>].csv``: ``t_s, latency_s``) and a summary JSON; ``stop``
  returns the summary dicts (achieved Hz, p50/p95 latency, start/end epoch time, pid,
  seed, csv path) that can be quoted in manifest notes.

CLI::

    python3 -m latmpc.runtime.stress --gpu-vit --rate 30 --cpu-workers 2 --duty 0.8 \\
        --duration 60 --log-dir runs/stress

Choices where nothing is specified, each [assume]
-------------------------------------------------
* [assume] Random weights, no download: only the latency matters. The ViT is a
  plain pre-norm transformer (patch-embed conv, cls token, learned positions, 12
  blocks of MHSA + 4x MLP, dim 384, 6 heads, ~22 M parameters), written from the
  published architecture description (Dosovitskiy et al., 2021), no code copied.
* [assume] Rate pacing: one inference every ``1 / rate`` s from a fixed schedule; if
  an inference overruns, the next starts at once and the schedule is re-based (no
  burst catch-up). ``achieved_hz`` is calls / (end - start).
* [assume] CPU duty cycle: a 20 ms period, busy ``duty * 20 ms`` of matmuls
  (128x128 float32, BLAS limited to 1 thread per worker), then sleep. Each period logs
  the busy time of one matmul-batch as ``latency_s`` (a cheap proxy of the slowdown).
* [assume] Seeds: ``seed + worker index`` through :func:`latmpc.utils.seed_all`
  (weights, input image, matmul operands). Scheduling jitter is not seedable.
* ``start()`` returns once every worker is set up and running (a ``.ready`` marker
  beside its summary file), so an episode wrapped in the context manager sees
  full contention from its first step; ``start(wait=False)`` skips that.
* Shutdown: workers are daemon processes, handle SIGTERM (finish the CSV and
  summary, exit) and also exit when the parent disappears; ``stop`` sends SIGTERM, joins
  and kills only if a worker does not exit in time, so no orphans are left.
* The ViT neighbour is CUDA-synchronised per inference; on a machine without CUDA it
  falls back to CPU only when ``device="cpu"`` is asked for (never silently).
* Placement (L-27, off by default): ``GpuNeighbour(..., threads=n, cpus=[...])`` sets the worker's torch
  threads (and ``OMP_NUM_THREADS=1`` at spawn when ``n == 1``) and its CPU affinity before the model is built;
  the summary records ``threads`` and the realised ``cpus``. A failed ``sched_setaffinity`` fails the start.
  ``label`` names the neighbour in manifest notes (``latmpc.sweep``: ``vit30``).
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np

#: L-27 (PREREG amendment A4 draft): contention labels that run a perception neighbour -> its ViT-S/16 rate (Hz).
NEIGHBOURS = {"vit30": 30.0}


def neighbour_placement(ctrl_cpus=None) -> dict:
    """Where a perception neighbour runs (L-27; ``latmpc.sweep`` and ``latmpc.timing.cli --neighbour``): on CUDA
    when this host has it (the Orin's GPU and CPU units), else on the CPU; 1 torch thread; pinned to the unit's
    controller CPUs ``ctrl_cpus`` either way ([assume] the CUDA case too, so the plant's CPUs stay free)."""
    import torch
    cpus = [int(c) for c in (ctrl_cpus or [])]
    return {"device": "cuda" if torch.cuda.is_available() else "cpu", "threads": 1, "cpus": cpus or None}


# --------------------------------------------------------------------------- ViT-S/16


def make_vit(img: int = 224, patch: int = 16, dim: int = 384, depth: int = 12, heads: int = 6):
    """A minimal ViT (pre-norm transformer) in plain torch. Defaults are ViT-S/16."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
            self.fc1, self.fc2 = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

        def forward(self, x):
            B, N, _ = x.shape
            q, k, v = self.qkv(self.n1(x)).view(B, N, 3, heads, dim // heads).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, dim)
            x = x + self.proj(a)
            return x + self.fc2(F.gelu(self.fc1(self.n2(x))))

    class ViT(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Conv2d(3, dim, patch, patch)
            self.cls = nn.Parameter(torch.zeros(1, 1, dim))
            self.pos = nn.Parameter(torch.randn(1, (img // patch) ** 2 + 1, dim) * 0.02)
            self.blocks = nn.ModuleList([Block() for _ in range(depth)])
            self.norm = nn.LayerNorm(dim)

        def forward(self, x):
            x = self.embed(x).flatten(2).transpose(1, 2)
            x = torch.cat((self.cls.expand(x.shape[0], -1, -1), x), 1) + self.pos
            for b in self.blocks:
                x = b(x)
            return self.norm(x)[:, 0]

    return ViT()


_SIZES = {"s": dict(img=224, patch=16, dim=384, depth=12, heads=6),
          "tiny": dict(img=32, patch=16, dim=32, depth=2, heads=2)}   # tiny: tests only


def _percentile(v, q):
    return float(np.percentile(np.asarray(v, dtype=np.float64), q)) if len(v) else float("nan")


# --------------------------------------------------------------------------- workers


class _Stop:
    def __init__(self):
        self.flag = False
        self.ppid = os.getppid()
        signal.signal(signal.SIGTERM, self._h)
        signal.signal(signal.SIGINT, self._h)

    def _h(self, *_):
        self.flag = True

    def __bool__(self):
        return self.flag or os.getppid() != self.ppid


def _ready(kw: dict) -> None:
    Path(kw["summary"] + ".ready").write_text(str(os.getpid()))


def _write(csv_path: str, rows: list, summary: dict, summary_path: str) -> None:
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "latency_s"])
        w.writerows(rows)
    lat = [r[1] for r in rows]
    summary.update(n=len(rows), p50_latency_s=_percentile(lat, 50), p95_latency_s=_percentile(lat, 95),
                   end_time=time.time(), csv=csv_path)
    dur = summary["end_time"] - summary["start_time"]
    summary["achieved_hz"] = len(rows) / dur if dur > 0 else float("nan")
    with open(summary_path, "w") as f:
        json.dump(summary, f)


def _gpu_main(kw: dict) -> None:
    stop = _Stop()
    from latmpc.utils import seed_all
    import torch
    seed_all(kw["seed"])
    if kw.get("cpus"):                       # L-27 placement, before any torch work
        os.sched_setaffinity(0, [int(c) for c in kw["cpus"]])
    if kw.get("threads"):
        torch.set_num_threads(int(kw["threads"]))
    dev = torch.device(kw["device"])
    model = make_vit(**_SIZES[kw["size"]]).to(dev).eval()
    img = _SIZES[kw["size"]]["img"]
    x = torch.randn(1, 3, img, img, device=dev)
    if kw["fp16"]:
        model, x = model.half(), x.half()
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)
    summary = dict(kind="gpu_vit", pid=os.getpid(), seed=kw["seed"], target_hz=kw["rate"],
                   device=str(dev), size=kw["size"], fp16=kw["fp16"], start_time=time.time())
    if kw.get("cpus") or kw.get("threads"):   # L-27: only when placed, so earlier summaries are unchanged
        summary.update(threads=torch.get_num_threads(),
                       cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None)
    rows, period = [], 1.0 / kw["rate"]
    with torch.no_grad():
        for _ in range(3):   # warm-up, not logged
            model(x)
        sync()
        t0 = time.perf_counter()
        nxt = t0
        summary["start_time"] = time.time()
        _ready(kw)
        while not stop:
            t = time.perf_counter()
            model(x)
            sync()
            lat = time.perf_counter() - t
            rows.append((t - t0, lat))
            nxt += period
            now = time.perf_counter()
            if nxt > now:
                time.sleep(nxt - now)
            else:
                nxt = now
    _write(kw["csv"], rows, summary, kw["summary"])


def _cpu_main(kw: dict) -> None:
    stop = _Stop()
    from latmpc.utils import seed_all
    seed_all(kw["seed"])
    rng = np.random.default_rng(kw["seed"])
    a = rng.standard_normal((128, 128), dtype=np.float32)
    b = rng.standard_normal((128, 128), dtype=np.float32)
    period, duty = kw["period"], kw["duty"]
    summary = dict(kind="cpu", pid=os.getpid(), seed=kw["seed"], duty=duty, start_time=time.time())
    rows = []
    t0 = time.perf_counter()
    _ready(kw)
    while not stop:
        t = time.perf_counter()
        end_busy = t + duty * period
        n = 0
        while time.perf_counter() < end_busy:
            a @ b
            n += 1
        busy = time.perf_counter() - t
        rows.append((t - t0, busy / max(n, 1)))   # latency_s: mean time of one matmul
        rest = period - (time.perf_counter() - t)
        if rest > 0:
            time.sleep(rest)
    _write(kw["csv"], rows, summary, kw["summary"])


# --------------------------------------------------------------------------- controllers


class _Procs:
    """Start/stop a set of worker processes; context manager."""

    def __init__(self):
        self.procs: list[mp.Process] = []
        self.summary_paths: list[str] = []
        self.summaries: list[dict] = []

    @property
    def pids(self) -> list[int]:
        return [p.pid for p in self.procs]

    def _spawn(self, target, kw) -> None:
        for f in (kw["summary"], kw["summary"] + ".ready"):   # stale files from an earlier run
            if os.path.exists(f):
                os.remove(f)
        ctx = mp.get_context("spawn")
        saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        if kw.get("one_thread"):
            for k in saved:
                os.environ[k] = "1"
        try:
            p = ctx.Process(target=target, args=(kw,), daemon=True)
            p.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.procs.append(p)
        self.summary_paths.append(kw["summary"])

    def wait_ready(self, timeout: float = 120.0) -> None:
        """Block until every worker finished its set-up (imports, warm-up) and runs."""
        t0 = time.time()
        for p, sp in zip(self.procs, self.summary_paths):
            while not os.path.exists(sp + ".ready"):
                if not p.is_alive() or time.time() - t0 > timeout:
                    raise RuntimeError(f"stress worker {p.pid} did not start (log {sp})")
                time.sleep(0.05)

    def stop(self, timeout: float = 15.0) -> list[dict]:
        for p in self.procs:
            if p.is_alive():
                p.terminate()
        deadline = time.time() + timeout
        for p in self.procs:
            p.join(max(0.0, deadline - time.time()))
            if p.is_alive():   # did not honour SIGTERM in time
                p.kill()
                p.join(5.0)
        out = []
        for sp in self.summary_paths:
            if os.path.exists(sp):
                with open(sp) as f:
                    out.append(json.load(f))
        self.summaries = out
        self.procs, self.summary_paths = [], []
        return out

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()


class GpuNeighbour(_Procs):
    """ViT-S/16 neighbour at ``rate`` Hz. ``size="tiny"`` is for CPU tests only."""

    def __init__(self, log_dir, rate: float = 30.0, seed: int = 0, device: str = "cuda",
                 fp16: bool = False, size: str = "s", tag: str = "stress", threads: int | None = None,
                 cpus=None, label: str = "gpu_vit"):
        super().__init__()
        if size not in _SIZES:
            raise ValueError(f"size must be one of {sorted(_SIZES)}")
        if not rate > 0:
            raise ValueError("rate must be positive")
        if threads is not None and int(threads) < 1:
            raise ValueError("threads must be >= 1")
        self.kw = dict(rate=float(rate), seed=int(seed), device=device, fp16=bool(fp16), size=size)
        if threads is not None:                  # L-27 placement (module docstring); absent = as before
            self.kw.update(threads=int(threads), one_thread=int(threads) == 1)
        if cpus:
            self.kw["cpus"] = [int(c) for c in cpus]
        self.log_dir, self.tag, self.label = Path(log_dir), tag, str(label)

    def start(self, wait: bool = True) -> "GpuNeighbour":
        self.log_dir.mkdir(parents=True, exist_ok=True)
        kw = dict(self.kw, csv=str(self.log_dir / f"{self.tag}_gpu.csv"),
                  summary=str(self.log_dir / f"{self.tag}_gpu.json"))
        self._spawn(_gpu_main, kw)
        if wait:
            try:
                self.wait_ready()
            except BaseException:
                self.stop()      # never leave half-started workers behind (L-12 critic)
                raise
        return self


class CpuStressor(_Procs):
    """``workers`` processes at ``duty`` (0..1) busy fraction of a 20 ms period."""

    def __init__(self, log_dir, workers: int = 2, duty: float = 0.8, seed: int = 0,
                 period_s: float = 0.02, tag: str = "stress"):
        super().__init__()
        if workers < 1 or not 0.0 < duty <= 1.0:
            raise ValueError("need workers >= 1 and 0 < duty <= 1")
        self.workers, self.duty, self.seed, self.period = int(workers), float(duty), int(seed), float(period_s)
        self.log_dir, self.tag = Path(log_dir), tag

    def start(self, wait: bool = True) -> "CpuStressor":
        self.log_dir.mkdir(parents=True, exist_ok=True)
        for i in range(self.workers):
            self._spawn(_cpu_main, dict(duty=self.duty, period=self.period, seed=self.seed + i,
                                        one_thread=True,
                                        csv=str(self.log_dir / f"{self.tag}_cpu{i}.csv"),
                                        summary=str(self.log_dir / f"{self.tag}_cpu{i}.json")))
        if wait:
            try:
                self.wait_ready()
            except BaseException:
                self.stop()      # never leave half-started workers behind (L-12 critic)
                raise
        return self


class Stress(_Procs):
    """GPU neighbour and/or CPU stressor as one context manager."""

    def __init__(self, log_dir, gpu: bool = False, cpu_workers: int = 0, rate: float = 30.0,
                 duty: float = 0.8, seed: int = 0, device: str = "cuda", fp16: bool = False,
                 size: str = "s", tag: str = "stress"):
        super().__init__()
        self.parts: list[_Procs] = []
        if gpu:
            self.parts.append(GpuNeighbour(log_dir, rate, seed, device, fp16, size, tag))
        if cpu_workers > 0:
            self.parts.append(CpuStressor(log_dir, cpu_workers, duty, seed, tag=tag))

    @property
    def pids(self) -> list[int]:
        return [pid for p in self.parts for pid in p.pids]

    def start(self, wait: bool = True) -> "Stress":
        for p in self.parts:
            p.start(wait=False)
        if wait:
            try:
                for p in self.parts:
                    p.wait_ready()
            except BaseException:
                self.stop()      # never leave half-started workers behind (L-12 critic)
                raise
        return self

    def stop(self, timeout: float = 15.0) -> list[dict]:
        out = []
        for p in self.parts:   # SIGTERM everyone first, then join
            for q in p.procs:
                if q.is_alive():
                    q.terminate()
        for p in self.parts:
            out += p.stop(timeout)
        self.summaries = out
        return out


# --------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="GPU (ViT-S) and CPU contention generators (L-12)")
    ap.add_argument("--gpu-vit", action="store_true")
    ap.add_argument("--rate", type=float, default=30.0)
    ap.add_argument("--cpu-workers", type=int, default=0)
    ap.add_argument("--duty", type=float, default=0.8)
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--log-dir", default="runs/stress")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--vit-size", default="s", choices=sorted(_SIZES))
    ap.add_argument("--tag", default="stress")
    a = ap.parse_args(argv)
    if not a.gpu_vit and a.cpu_workers < 1:
        ap.error("nothing to run: pass --gpu-vit and/or --cpu-workers N")
    term = []
    signal.signal(signal.SIGTERM, lambda *_: term.append(1))
    signal.signal(signal.SIGINT, lambda *_: term.append(1))
    s = Stress(a.log_dir, a.gpu_vit, a.cpu_workers, a.rate, a.duty, a.seed, a.device, a.fp16,
               a.vit_size, a.tag)
    s.start()
    Path(a.log_dir, f"{a.tag}_pids.json").write_text(json.dumps({"parent": os.getpid(), "workers": s.pids}))
    t_end = time.time() + a.duration
    try:
        while time.time() < t_end and not term:
            time.sleep(0.1)
    finally:
        out = s.stop()
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
