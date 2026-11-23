"""Merge shards of one dataset: ``python3 -m latmpc.data.merge SHARD.h5 ... --out merged.h5``.

Shards come from ``python3 -m latmpc.data.gen --config C --shard i/n``. The merge
checks that they share one config hash, seed and ``n_episodes``, that the shard set is
complete (every ``i`` of ``n`` once) and that the episode keys are exactly ``0..N-1``;
it copies the episodes unchanged (bytes of the arrays and attrs) and RECOMPUTES the
splits from the config by episode index, exactly as an unsharded run would
(:func:`latmpc.data.gen.make_splits`). A sidecar ``<out>.json`` and one ``data``
manifest row are written. Existing outputs are never overwritten. ``git_commit``/``dirty``
are taken when the merge starts (the row's notes get ``git_moved=`` if HEAD moves meanwhile).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import yaml

from latmpc import manifest as mf
from latmpc.config import config_hash, from_dict
from latmpc.data import gen
from latmpc.data.gen import SPLITS, DataGenConfig, make_splits


def merge(shards: Sequence[str | Path], out_path: str | Path, *,
          manifest_path: str | Path = mf.DEFAULT_MANIFEST) -> Path:
    t0 = time.perf_counter()
    commit, dirty = mf.git_state()       # at the start: meta, sidecar and manifest row (git_start)
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists; datasets are never overwritten")
    paths = [Path(p) for p in shards]
    if not paths:
        raise ValueError("no shards given")

    metas, sides = [], []
    for p in paths:
        with h5py.File(p, "r") as f:
            metas.append(dict(f["meta"].attrs))
        side = p.with_suffix(".json")
        sides.append(json.loads(side.read_text(encoding="utf-8")) if side.exists() else {})
    m0 = metas[0]
    for p, m in zip(paths, metas):
        for key in ("config_hash", "seed", "n_episodes", "shard_n"):
            if m.get(key) != m0.get(key):
                raise ValueError(f"{p}: {key} {m.get(key)!r} != {m0.get(key)!r} of {paths[0]}")
    sn = int(m0["shard_n"])
    got = sorted(int(m["shard_i"]) for m in metas)
    if got != list(range(sn)):
        raise ValueError(f"shard set incomplete or duplicated: have {got}, need 0..{sn - 1}")

    cfg = from_dict(DataGenConfig, yaml.safe_load(m0["config_yaml"]))
    if config_hash(cfg) != m0["config_hash"]:
        raise ValueError("config_yaml does not hash to the recorded config_hash")
    n = int(m0["n_episodes"])

    out.parent.mkdir(parents=True, exist_ok=True)
    run_id = mf.new_run_id()
    seen: set[str] = set()
    with h5py.File(out, "w") as fo:
        meta = fo.create_group("meta")
        for k, v in m0.items():
            if k not in ("run_id", "git_commit", "dirty", "shard_i", "n_local_episodes"):
                meta.attrs[k] = v
        meta.attrs.update({
            "run_id": run_id, "git_commit": commit, "dirty": dirty, "shard_n": 1, "shard_i": 0,
            "merged_from": json.dumps([p.name for p in paths]),
            "shard_run_ids": json.dumps([str(m["run_id"]) for m in metas]),
            "shard_git_commits": json.dumps(sorted({str(m["git_commit"]) for m in metas})),
        })
        eg = fo.create_group("episodes")
        for p in paths:
            with h5py.File(p, "r") as f:
                for key in f["episodes"]:
                    if key in seen:
                        raise ValueError(f"episode {key} appears in two shards")
                    seen.add(key)
                    f.copy(f["episodes"][key], eg, name=key)
        if seen != {f"{k:05d}" for k in range(n)}:
            raise ValueError(f"episodes are not exactly 0..{n - 1} ({len(seen)} found)")
        splits = make_splits(n, cfg.split_fracs, cfg.seed)
        sg = fo.create_group("splits")
        for s in SPLITS:
            sg.create_dataset(s, data=splits[s])
        sg.attrs["fracs"] = np.asarray(cfg.split_fracs, dtype=np.float64)
        n_div = sum(bool(eg[k].attrs["diverged"]) for k in eg)
        n_mppi = sum(str(eg[k].attrs["controller"]) == "mppi" for k in eg)

    wall = time.perf_counter() - t0
    side = {"run_id": run_id, "h5": out.name, "sha256": gen._sha256(out),
            "config_hash": m0["config_hash"], "git_commit": commit, "dirty": dirty,
            "seed": int(m0["seed"]), "generator_version": m0.get("generator_version"),
            "n_episodes": n, "n_mppi": n_mppi, "n_diverged": n_div, "config": gen.to_dict(cfg),
            "splits": {s: splits[s].tolist() for s in SPLITS}, "wall_s": wall,
            "merged_from": [p.name for p in paths],
            "shard_run_ids": [str(m["run_id"]) for m in metas],
            "shard_wall_s": [s.get("wall_s") for s in sides]}
    out.with_suffix(".json").write_text(json.dumps(side, indent=1, sort_keys=True), encoding="utf-8")
    try:
        trace = str(out.resolve().relative_to(gen.EXPERIMENT_DIR))
    except ValueError:
        trace = str(out.resolve())
    mf.append_row({
        "run_id": run_id, "kind": "data", "seed": int(m0["seed"]), "device": "cpu",
        "policy": f"merge of {sn} shards", "wall_s": round(wall, 3), "trace_path": trace,
        "notes": (f"{m0.get('generator_version')}; merge n_ep={n} shards={sn} mppi={n_mppi} "
                  f"diverged={n_div}; shard runs {','.join(str(m['run_id']) for m in metas)}; "
                  f"sha256={side['sha256'][:16]}"),
    }, manifest_path, cfg=cfg, git_start=(commit, dirty))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Merge generator shards into one dataset.")
    ap.add_argument("shards", nargs="+", help="shard .h5 files (all n of them)")
    ap.add_argument("--out", required=True, help="merged .h5")
    ap.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST))
    args = ap.parse_args(argv)
    print(merge(args.shards, args.out, manifest_path=args.manifest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
