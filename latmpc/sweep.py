"""Sweep runner (L-21a): one frozen grid config becomes episode jobs on any host.

    python3 -m latmpc.sweep --grid configs/sweep/smoke.yaml --manifest <csv> --log-dir <dir> \
        [--plan --plan-file P [--cap-min N]] [--chunk k --plan-file P] [--worker i/n] [--dry-run] [--threads N]

Run from ``experiments/latent-mpc`` (episode configs name traces relative to it).

Grid config (``configs/sweep/smoke.yaml`` is the example)
---------------------------------------------------------
``name``; ``base`` (an episode config of :func:`latmpc.runtime.loop.run_from_config`, relative to the
experiment dir unless absolute); ``set`` (overrides common to every job, ``dotted.key: value``); ``axes``,
a mapping over :data:`AXES` = (device, model, policy, clock, contention, ref, seed). Each axis is a list of
entries ``{id: <label>, set: {dotted.key: value, ...}}`` (``row_model: <manifest model name>`` optional on
model entries, for the cost model); a bare scalar ``v`` on the ``seed`` axis means ``{id: v, set: {seed: v}}``.
A missing axis is one empty entry. The job of one point of the product is the base config with the grid's
``set`` and then each axis entry's ``set`` applied (axis order as in :data:`AXES`), through the loop's own
``--set`` semantics (:func:`latmpc.runtime.loop.apply_overrides`; values are passed as JSON, which is YAML).

(1) Run keys. ``key`` = sha256 (16 hex) of the canonical JSON of the RESOLVED episode config (base + all
overrides) without ``name`` and ``notes`` (labels), plus the sha256 of the clock's trace file when
``clock.trace`` names one. It depends only on what the episode runs, so it is stable across processes, hosts,
the order of axes / entries in the grid file, and growing the grid (adding a seed does not rename existing
keys). An empty or missing ``contention`` are the same key; so are a missing, empty or ``python`` top-level
``planner`` (L-10h; ``planner: cpp`` is part of the key); a ``clock.trace`` that names a missing file
raises. [assume] A checkpoint is keyed by its path, not its content. Keys do NOT include the code version
(git commit): a key done under older code counts as done; the row's ``git_commit`` says which code ran it. The grid's own hash (``config_hash`` of the
grid file) is recorded next to the key.

(2) Recording and skipping. Each episode row gets ``sweep_key=<key>; sweep_grid=<grid hash>;
sweep_T_s=<T_s>`` in its ``notes`` (the ``key=value; key=value`` format the loop uses; passed through the
episode config's top-level ``notes:``, after any notes the base config already has). A key is done when an
``episode`` row's notes carry ``sweep_key=<key>``; done keys are skipped (re-checked before every episode, so
two hosts running the same share do not duplicate finished keys, though a key both start at once can run twice).

(3) Chunks. Jobs are sorted by key and packed greedily into chunks whose predicted wall time is <= ``cap_min``
minutes (a job predicted above the cap gets a chunk of its own, flagged ``over_cap``). The plan covers ALL keys
of the grid, done or not, so a chunk's contents do not move as the sweep progresses; finished keys are skipped
at run time. Cost model (:class:`CostModel`): wall seconds of one episode =
``T_s * (a + b * S*U / 7680)``, fitted per group on recorded ``episode`` rows (``wall_s``; ``S``, ``U`` as
recorded; ``T_s`` from ``sweep_T_s=`` in the notes, else the per-tick log at ``trace_path``: rows / 100).
Only rows of the job's own (device, model, LIVE or not) group are used (LIVE and offline rows are never
mixed, nor devices); without any such row, the planning numbers (WORKPLAN L-21a): a 5 s episode at S = 512, U = 15 takes 6 s with the JEPA and 10 s with the
exact model on 4 threads, i.e. ``a = 0`` and ``b`` = 1.2 (jepa*, pred*) or 2.0 (exact, nominal, other)
seconds per simulated second at S*U = 7680. [assume] With >= 3 rows and >= 2 distinct S*U values the fit is
least squares on (a, b) clipped at 0, otherwise the median ratio (a = 0); per-episode start-up (model build,
imports) is not modelled. [assume] Rows of this grid (``sweep_grid=<this hash>``) are left out of the fit, so
the plan does not change while its own rows land. Frozen plan: ``--plan --plan-file P`` writes the plan
(grid hash, cap, each chunk's key list, and ``plan_hash`` over those); ``--chunk k`` needs ``--plan-file P``
and runs exactly the keys listed for chunk ``k`` (done keys still skipped), whatever rows land meanwhile. A
missing plan file, a bad ``plan_hash`` or another grid's hash is an error.

(4) ``--worker i/n`` takes the chunk's jobs (in key order) ``i, i+n, i+2n, ...``: disjoint, union = chunk,
independent of which keys are already done.

(5) Episodes run in-process through :func:`latmpc.runtime.loop.run_from_config`, which appends the row via
:mod:`latmpc.manifest`; the per-tick log goes to ``<log-dir>/<name>-<key>_<seed>.csv``. REPLAY episodes are
bit-reproducible (the loop's invariant; tested here on the smoke grid).

(6) Perception neighbour (L-27, PREREG amendment A4 draft; off unless a cell's ``contention`` is a label of
:data:`NEIGHBOURS`). A LIVE cell labelled ``vit30`` runs inside a :class:`latmpc.runtime.stress.GpuNeighbour`
(ViT-S/16, batch 1, 30 Hz schedule, seed = the episode seed), placed by :func:`neighbour_placement`: on CUDA
when this host has it (the Orin's GPU and CPU units), else on the CPU with 1 torch thread; pinned to the
cell's ``ctrl_cpus`` either way [assume: the CUDA case too, so the plant's ``sim_cpus`` stay free]. It is
started with ``start(wait=True)`` before the episode (a failed start fails the episode: no row, counted as
``failed``), stopped by the loop when the closed loop ends, and its summary is appended to the row's notes
(``neighbour=vit30; neighbour_device=...; neighbour_hz=...; neighbour_p50_s=...; neighbour_cpus=...``). Its
per-inference CSV and summary go to ``<log-dir>/neighbour/<grid name>-<key>_gpu.{csv,json}`` (a temporary
directory without ``--log-dir``). A non-LIVE cell with the label runs no neighbour: its latency comes from
its trace (recorded under the neighbour, ``latmpc.timing.cli --neighbour vit30``); the label only matches it
to the LIVE cell. Cells without the label are unchanged.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import itertools
import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

from latmpc import manifest as _manifest
from latmpc.config import canonical_json, config_hash
from latmpc.runtime.stress import NEIGHBOURS   # L-27 (A4): contention label -> neighbour rate (Hz); numpy only

AXES = ("device", "model", "policy", "clock", "contention", "ref", "seed")
KEY_LEN = 16
REF_SU = 512 * 15                       # planning numbers' S*U
PLANNING_B = {"jepa": 1.2, "pred": 1.2, "exact": 2.0}   # wall s per simulated s at REF_SU
PLANNING_B_DEFAULT = 2.0                # [assume] unknown models are costed like the exact model
TICK_DT = 0.01
_KEY_RE = re.compile(r"(?:^|;)\s*sweep_key=([0-9a-f]+)")
_TS_RE = re.compile(r"(?:^|;)\s*sweep_T_s=([0-9.eE+-]+)")


# --------------------------------------------------------------------------- grid -> jobs


@dataclass(frozen=True)
class Job:
    key: str
    ids: tuple                          # ((axis, id), ...) in AXES order
    overrides: tuple                    # "dotted.key=<json>" strings, in application order
    T_s: float
    S: int
    U: int
    seed: int
    device: str                         # manifest device label (device_name)
    model: str                          # manifest model name used by the cost model
    live: bool

    def label(self) -> str:
        return ",".join(f"{a}={i}" for a, i in self.ids if i != "")


@dataclass
class Grid:
    name: str
    base: Path
    hash: str
    jobs: list = field(default_factory=list)   # sorted by key


def _resolve_path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else _manifest.EXPERIMENT_DIR / p


def _entries(axis: str, spec) -> list[dict]:
    if spec is None:
        return [{"id": "", "set": {}}]
    if not isinstance(spec, list) or not spec:
        raise ValueError(f"axis {axis!r} must be a non-empty list")
    out = []
    for e in spec:
        if not isinstance(e, Mapping):
            if axis != "seed":
                raise ValueError(f"axis {axis!r}: entries must be mappings with id/set, got {e!r}")
            e = {"id": str(e), "set": {"seed": int(e)}}
        unknown = set(e) - {"id", "set", "row_model"}
        if unknown:
            raise ValueError(f"axis {axis!r}: unknown entry keys {sorted(unknown)}")
        out.append({"id": str(e.get("id", "")), "set": dict(e.get("set") or {}),
                    "row_model": e.get("row_model")})
    ids = [e["id"] for e in out]
    if len(set(ids)) != len(ids):
        raise ValueError(f"axis {axis!r}: duplicate ids {ids}")
    return out


def _sets(d: Mapping) -> list[str]:
    return [f"{k}={json.dumps(v)}" for k, v in d.items()]


def _file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run_key(resolved: Mapping) -> str:
    """Key of a resolved episode config (module docs, item 1)."""
    c = {k: v for k, v in resolved.items() if k not in ("name", "notes")}
    if c.get("contention") in (None, ""):       # the loop treats both as no contention
        c.pop("contention", None)
    if c.get("planner") in (None, "", "python"):   # L-10h: absent = python in the loop; cpp stays in the key
        c.pop("planner", None)
    payload = {"episode": c}
    tr = (c.get("clock") or {}).get("trace") if isinstance(c.get("clock"), Mapping) else None
    if tr is not None:
        p = Path(str(tr))
        found = [cand for cand in (p, _manifest.EXPERIMENT_DIR / p) if cand.is_file()]
        if not found:
            raise FileNotFoundError(f"clock.trace {tr!r} not found (cwd or {_manifest.EXPERIMENT_DIR})")
        payload["trace_sha256"] = _file_sha(found[0])
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()[:KEY_LEN]


def _row_model(entry_row_model, resolved: Mapping) -> str:
    if entry_row_model:
        return str(entry_row_model)
    kind = str((resolved.get("model") or {}).get("kind", "exact"))
    return {"pred_gru": "pred"}.get(kind, kind)


def load_grid(grid: str | Path | Mapping) -> Grid:
    """Expand a grid config (path or dict) into its jobs, sorted by key."""
    from latmpc.runtime.loop import apply_overrides   # the loop's own --set semantics

    g = yaml.safe_load(Path(grid).read_text()) if not isinstance(grid, Mapping) else copy.deepcopy(dict(grid))
    unknown_axes = set(g.get("axes") or {}) - set(AXES)
    if unknown_axes:
        raise ValueError(f"unknown axes {sorted(unknown_axes)}; axes are {AXES}")
    base = _resolve_path(g["base"])
    base_cfg = yaml.safe_load(base.read_text())
    common = _sets(g.get("set") or {})
    axes = [_entries(a, (g.get("axes") or {}).get(a)) for a in AXES]
    jobs, seen = [], {}
    for combo in itertools.product(*axes):
        ov = list(common)
        for e in combo:
            ov += _sets(e["set"])
        resolved = apply_overrides(copy.deepcopy(base_cfg), ov)
        key = run_key(resolved)
        ids = tuple((a, e["id"]) for a, e in zip(AXES, combo))
        if key in seen:
            raise ValueError(f"grid points {seen[key]} and {ids} resolve to the same episode (key {key})")
        seen[key] = ids
        pol = resolved.get("policy") or {}
        mp = resolved.get("mppi") or {}
        S = int(pol.get("S", pol.get("S_max", mp.get("S", 0))) or mp.get("S", 0))
        U = int(pol.get("U", mp.get("U", 0)))
        jobs.append(Job(
            key=key, ids=ids, overrides=tuple(ov), T_s=float(resolved.get("T_s", 2.0)), S=S, U=U,
            seed=int(resolved.get("seed", 0)), device=str(resolved.get("device_name", "cpu")),
            model=_row_model(combo[AXES.index("model")]["row_model"], resolved),
            live=str((resolved.get("clock") or {}).get("mode", "")).upper() == "LIVE"))
    jobs.sort(key=lambda j: j.key)
    return Grid(name=str(g.get("name", "sweep")), base=base, hash=config_hash(g), jobs=jobs)


# --------------------------------------------------------------------------- manifest: done keys


def done_keys(manifest_path: str | Path, plant_rt_min: float | None = None) -> set[str]:
    """Keys of ``episode`` rows already in the manifest (``sweep_key=`` in notes).

    ``plant_rt_min`` (PREREG A5 draft, ``--plant-rt-min``): a LIVE row whose plant did not keep real time
    (:func:`latmpc.analysis.plant_rt.plant_rt_of` below the bound, or unknown) does not make its key done,
    so the key is run again; a later row of the same key at or above the bound does. ``None`` (default):
    every episode row counts, as before."""
    p = Path(manifest_path)
    if not p.exists():
        return set()
    if plant_rt_min is not None:
        from latmpc.analysis.plant_rt import plant_rt_of
    out = set()
    for r in _manifest.read_manifest(p):
        if r.get("kind") != "episode":
            continue
        if plant_rt_min is not None and r.get("clock") == "LIVE":
            rt = plant_rt_of(r)
            if rt is None or not (rt >= plant_rt_min):     # unknown, slow, or NaN: not done
                continue
        out.update(_KEY_RE.findall(r.get("notes", "")))
    return out


# --------------------------------------------------------------------------- cost model


def _num(s) -> float | None:
    try:
        v = float(s)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _row_T_s(r: Mapping) -> float | None:
    m = _TS_RE.search(r.get("notes", ""))
    if m:
        return _num(m.group(1))
    tp = r.get("trace_path") or ""
    if not tp:
        return None
    for cand in (Path(tp), _manifest.EXPERIMENT_DIR / tp):
        if cand.is_file():
            with open(cand, newline="", encoding="utf-8") as fh:
                n = sum(1 for _ in fh) - 1
            return n * TICK_DT if n > 0 else None
    return None


def _planning_b(model: str) -> float:
    for prefix, b in PLANNING_B.items():
        if model == prefix or model.startswith(prefix):
            return b
    return PLANNING_B_DEFAULT


def _model_match(row_model: str, model: str) -> bool:
    return row_model == model or row_model.startswith(model + "_")


class CostModel:
    """Predicted wall seconds of an episode (module docs, item 3)."""

    def __init__(self, rows: Iterable[Mapping] = (), exclude_grid: str | None = None):
        self.points = []                 # (device, model, live, su_rel, wall_per_sim_s)
        for r in rows:
            if r.get("kind") != "episode":
                continue
            if exclude_grid and f"sweep_grid={exclude_grid}" in (r.get("notes") or ""):
                continue
            S, U, w = _num(r.get("S")), _num(r.get("U")), _num(r.get("wall_s"))
            if not S or not U or not w:
                continue
            T = _row_T_s(r)
            if not T:
                continue
            self.points.append((r.get("device", ""), r.get("model", ""), r.get("clock", "") == "LIVE",
                                S * U / REF_SU, w / T))
        self._cache: dict = {}

    @staticmethod
    def _fit(pts: Sequence[tuple[float, float]]) -> tuple[float, float]:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        if len(pts) >= 3 and len(set(xs)) >= 2:
            mx, my = statistics.fmean(xs), statistics.fmean(ys)
            sxx = sum((x - mx) ** 2 for x in xs)
            b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
            a = my - b * mx
            if b < 0:
                a, b = max(my, 0.0), 0.0
            elif a < 0:
                a, b = 0.0, sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
            return a, b
        return 0.0, statistics.median(y / x for x, y in pts)

    def coeffs(self, device: str, model: str, live: bool) -> tuple[float, float, str]:
        """(a, b, source) for one job group; ``source`` names the group used or ``planning``."""
        ck = (device, model, live)
        if ck in self._cache:
            return self._cache[ck]
        # only rows of the same device, model and LIVE/non-LIVE flag: LIVE wall time is real time plus
        # overhead, offline wall time is compute, and devices differ by orders of magnitude (L-21a critic)
        pts = [(p[3], p[4]) for p in self.points
               if p[0] == device and _model_match(p[1], model) and p[2] == live]
        if pts:
            a, b = self._fit(pts)
            out = (a, b, f"device+model+clock(n={len(pts)})")
        else:
            out = (0.0, _planning_b(model), "planning")
        self._cache[ck] = out
        return out

    def predict(self, job: Job) -> float:
        a, b, _ = self.coeffs(job.device, job.model, job.live)
        return job.T_s * (a + b * job.S * job.U / REF_SU)


# --------------------------------------------------------------------------- chunks and workers


def plan_chunks(jobs: Sequence[Job], cost: CostModel, cap_min: float | None) -> list[dict]:
    """Greedy chunks of ``jobs`` (kept in key order) with predicted wall time <= ``cap_min`` minutes."""
    if cap_min is None:
        return [{"chunk": 0, "jobs": list(jobs), "pred_s": sum(cost.predict(j) for j in jobs),
                 "over_cap": False}]
    if cap_min <= 0:
        raise ValueError("cap_min must be > 0")
    cap = 60.0 * cap_min
    chunks, cur, cur_s = [], [], 0.0
    for j in jobs:
        s = cost.predict(j)
        if cur and cur_s + s > cap:
            chunks.append((cur, cur_s))
            cur, cur_s = [], 0.0
        cur.append(j)
        cur_s += s
    if cur:
        chunks.append((cur, cur_s))
    return [{"chunk": i, "jobs": c, "pred_s": s, "over_cap": s > cap} for i, (c, s) in enumerate(chunks)]


def _plan_hash(body: Mapping) -> str:
    return hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()[:KEY_LEN]


def plan_record(grid: Grid, chunks: Sequence[Mapping], cap_min: float | None) -> dict:
    """The frozen plan written by ``--plan --plan-file`` (module docs, item 3)."""
    body = {"grid": grid.name, "grid_hash": grid.hash, "cap_min": cap_min,
            "chunks": [{"chunk": c["chunk"], "keys": [j.key for j in c["jobs"]]} for c in chunks]}
    return {**body, "plan_hash": _plan_hash(body)}


def write_plan(path: str | Path, rec: Mapping) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return path


def load_plan_chunk(path: str | Path, grid: Grid, chunk: int) -> list[Job]:
    """The jobs of chunk ``chunk`` of a frozen plan, in the plan's order; errors on any mismatch."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"plan file {path} not found (write it with --plan --plan-file)")
    rec = json.loads(path.read_text(encoding="utf-8"))
    body = {k: rec.get(k) for k in ("grid", "grid_hash", "cap_min", "chunks")}
    if rec.get("plan_hash") != _plan_hash(body):
        raise ValueError(f"plan file {path}: plan_hash does not match its contents")
    if rec["grid_hash"] != grid.hash:
        raise ValueError(f"plan file {path} is for grid hash {rec['grid_hash']}, this grid is {grid.hash}")
    chunks = rec["chunks"]
    if not 0 <= chunk < len(chunks):
        raise ValueError(f"--chunk {chunk}: the plan has {len(chunks)} chunks")
    by_key = {j.key: j for j in grid.jobs}
    missing = [k for k in chunks[chunk]["keys"] if k not in by_key]
    if missing:
        raise ValueError(f"plan keys not in the grid: {missing}")
    return [by_key[k] for k in chunks[chunk]["keys"]]


def parse_worker(spec: str | None) -> tuple[int, int]:
    if not spec:
        return 0, 1
    m = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", spec)
    if not m:
        raise ValueError(f"--worker expects i/n, got {spec!r}")
    i, n = int(m.group(1)), int(m.group(2))
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"--worker {spec}: need 0 <= i < n")
    return i, n


def worker_share(jobs: Sequence[Job], i: int, n: int) -> list[Job]:
    """Jobs ``i, i+n, ...`` of the chunk (module docs, item 4)."""
    return list(jobs[i::n])


# --------------------------------------------------------------------------- running


def episode_overrides(grid: Grid, job: Job) -> list[str]:
    """The job's overrides plus the sweep's labels: log name and the notes keys (module docs, item 2)."""
    from latmpc.runtime.loop import apply_overrides
    resolved = apply_overrides(yaml.safe_load(grid.base.read_text()), list(job.overrides))
    prior = str(resolved.get("notes") or "").strip().rstrip(";").strip()
    tag = f"sweep_key={job.key}; sweep_grid={grid.hash}; sweep_T_s={job.T_s:g}"
    notes = f"{prior}; {tag}" if prior else tag
    return list(job.overrides) + [f"name={json.dumps(f'{grid.name}-{job.key}')}",
                                  f"notes={json.dumps(notes)}"]


def neighbour_placement(resolved: Mapping) -> dict:
    """Device, torch threads and CPUs of a cell's perception neighbour (module docs, item 6)."""
    from latmpc.runtime.stress import neighbour_placement as placement
    return placement(resolved.get("ctrl_cpus"))


def make_neighbour(resolved: Mapping, log_dir: str | Path, tag: str, size: str = "s"):
    """The (unstarted) neighbour of a resolved episode config, or None when the cell has none (item 6)."""
    label = str(resolved.get("contention") or "")
    live = str((resolved.get("clock") or {}).get("mode", "")).upper() == "LIVE"
    if label not in NEIGHBOURS or not live:
        return None
    from latmpc.runtime.stress import GpuNeighbour
    pl = neighbour_placement(resolved)
    return GpuNeighbour(log_dir, rate=NEIGHBOURS[label], seed=int(resolved.get("seed", 0)), device=pl["device"],
                        size=size, tag=tag, threads=pl["threads"], cpus=pl["cpus"], label=label)


def run_job(grid: Grid, job: Job, manifest_path: str | Path, log_dir: str | Path | None, power_factory=None,
            neighbour_size: str = "s"):
    """One episode. LIVE jobs get a fresh tegrastats sampler (L-21b: ``j_per_s`` on a Jetson; a no-op
    elsewhere); ``power_factory`` (tests) replaces ``PowerSampler``. A LIVE cell labelled with a key of
    :data:`NEIGHBOURS` runs inside its perception neighbour (item 6; ``neighbour_size="tiny"`` is for tests)."""
    import shutil
    import tempfile
    from latmpc.runtime.loop import apply_overrides, run_from_config
    power = None
    if job.live:
        if power_factory is None:
            from latmpc.timing.tegrastats import PowerSampler as power_factory
        power = power_factory()
    resolved = apply_overrides(yaml.safe_load(grid.base.read_text()), list(job.overrides))
    tmp = None
    nb = None
    if job.live and str(resolved.get("contention") or "") in NEIGHBOURS:
        if log_dir is not None:
            nb_dir = Path(log_dir) / "neighbour"
        else:
            nb_dir = tmp = Path(tempfile.mkdtemp(prefix="latmpc-neighbour-"))
        nb = make_neighbour(resolved, nb_dir, f"{grid.name}-{job.key}", size=neighbour_size)
    try:
        if nb is not None:
            nb.start(wait=True)       # raises when it does not start: the episode fails, never runs without it
        return run_from_config(grid.base, manifest_path, log_dir, overrides=episode_overrides(grid, job),
                               power=power, neighbour=nb)
    finally:
        if nb is not None and nb.procs:   # the loop stops it; this covers an error before the loop
            nb.stop()
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)


def run_share(grid: Grid, jobs: Sequence[Job], manifest_path: str | Path, log_dir: str | Path | None,
              dry_run: bool = False, out=sys.stdout, neighbour_size: str = "s",
              plant_rt_min: float | None = None) -> dict:
    """Run the jobs not yet in the manifest; one JSON line per job on ``out``. Returns counts.
    ``plant_rt_min``: see :func:`done_keys` (a slow-plant LIVE row does not count as done)."""
    counts = {"ran": 0, "skipped": 0, "failed": 0, "would_run": 0}
    for j in jobs:
        if j.key in done_keys(manifest_path, plant_rt_min):
            counts["skipped"] += 1
            print(json.dumps({"key": j.key, "point": j.label(), "status": "done"}), file=out)
            continue
        if dry_run:
            counts["would_run"] += 1
            print(json.dumps({"key": j.key, "point": j.label(), "status": "pending"}), file=out)
            continue
        try:
            res = run_job(grid, j, manifest_path, log_dir, neighbour_size=neighbour_size)
        except Exception as e:     # one failed episode must not stop the share; reported, exit != 0
            counts["failed"] += 1
            print(json.dumps({"key": j.key, "point": j.label(), "status": "failed",
                              "error": f"{type(e).__name__}: {e}"}), file=out)
            continue
        counts["ran"] += 1
        print(json.dumps({"key": j.key, "point": j.label(), "status": "ran",
                          "run_id": res.manifest_row["run_id"] if res.manifest_row else None,
                          "wall_s": round(res.info["wall_s"], 3)}), file=out)
    return counts


def main(argv: Sequence[str] | None = None, out=sys.stdout) -> int:
    ap = argparse.ArgumentParser(description="Expand a grid config into episode jobs and run a share of them")
    ap.add_argument("--grid", required=True)
    ap.add_argument("--manifest", required=True, help="manifest CSV: read for done keys and the cost model, appended to")
    ap.add_argument("--log-dir", default=None, help="per-tick logs (trace_path); none written without it")
    ap.add_argument("--plan", action="store_true", help="print the chunk plan and exit")
    ap.add_argument("--cap-min", type=float, default=None, help="row cap: max predicted minutes per chunk")
    ap.add_argument("--chunk", type=int, default=None, help="run this chunk of the frozen plan (needs --plan-file)")
    ap.add_argument("--plan-file", default=None, help="frozen plan: written by --plan, read by --chunk")
    ap.add_argument("--worker", default=None, help="i/n: run jobs i, i+n, ... of the chunk")
    ap.add_argument("--dry-run", action="store_true", help="list the share's pending keys, run nothing")
    ap.add_argument("--threads", type=int, default=None, help="torch.set_num_threads before running")
    ap.add_argument("--plant-rt-min", type=float, default=None,
                    help="PREREG A5 draft: a LIVE row whose plant ran below this real-time factor (plant_rt in its "
                         "notes, or sweep_T_s / (loop_unix1 - loop_unix0) for older rows) does not count as done, "
                         "so its key runs again (0.95 re-runs every Orin row of Nov 19-22)")
    a = ap.parse_args(argv)
    if a.chunk is not None and not a.plan and a.plan_file is None:
        ap.error("--chunk needs --plan-file (write one with --plan --plan-file)")
    if a.plan and a.plan_file is None:
        ap.error("--plan needs --plan-file")
    grid = load_grid(a.grid)
    done = done_keys(a.manifest, a.plant_rt_min)
    if a.plan:
        rows = _manifest.read_manifest(a.manifest) if Path(a.manifest).exists() else []
        cost = CostModel(rows, exclude_grid=grid.hash)
        chunks = plan_chunks(grid.jobs, cost, a.cap_min)
        rec = plan_record(grid, chunks, a.cap_min)
        write_plan(a.plan_file, rec)
        groups = sorted({(j.device, j.model, j.live) for j in grid.jobs})
        print(json.dumps({"grid": grid.name, "grid_hash": grid.hash, "n_jobs": len(grid.jobs),
                          "n_done": sum(j.key in done for j in grid.jobs), "cap_min": a.cap_min,
                          "cost": [{"device": d, "model": m, "live": lv,
                                    **dict(zip(("a", "b", "source"), cost.coeffs(d, m, lv)))}
                                   for d, m, lv in groups],
                          "chunks": [{"chunk": c["chunk"], "n": len(c["jobs"]),
                                      "n_done": sum(j.key in done for j in c["jobs"]),
                                      "pred_min": round(c["pred_s"] / 60, 3), "over_cap": c["over_cap"],
                                      "keys": [j.key for j in c["jobs"]]} for c in chunks],
                          "plan_file": str(a.plan_file), "plan_hash": rec["plan_hash"]},
                         indent=1), file=out)
        return 0
    if a.chunk is None:           # no plan: the whole grid is one chunk
        k, jobs = 0, list(grid.jobs)
    else:
        k, jobs = a.chunk, load_plan_chunk(a.plan_file, grid, a.chunk)
    i, n = parse_worker(a.worker)
    if a.threads:
        import torch
        torch.set_num_threads(int(a.threads))
    share = worker_share(jobs, i, n)
    counts = run_share(grid, share, a.manifest, a.log_dir, dry_run=a.dry_run, out=out, plant_rt_min=a.plant_rt_min)
    print(json.dumps({"grid": grid.name, "grid_hash": grid.hash, "chunk": k, "worker": f"{i}/{n}",
                      "n_share": len(share), **counts}), file=out)
    return 1 if counts["failed"] else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
