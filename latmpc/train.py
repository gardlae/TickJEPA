"""Train one dynamics model on a generated dataset; write a checkpoint and one ``train``
manifest row (DESIGN §2, §3.3, §3.6).

CLI::

    python3 -m latmpc.train --config configs/train_smoke.yaml --data runs/data/<file>.h5 \
        [--model jepa|pred|pred_phys] [--steps N] [--seed N] [--ckpt PATH [--force]] \
        [--manifest PATH] [--out DIR] [--jepa-from CKPT] [--resume-dir DIR [--time-budget-min N]]

Models: ``jepa`` (JEPA + PI prober, two stages: ``fit_jepa`` then ``fit_prober``, L-06a),
``pred`` (PredictiveGRU), ``pred_phys`` (PredictiveGRU with the kinematic regulariser).
L-23 (D-036 pending): the YAML may carry ``prober_opts: {thrust_gain: true, drag: true, motor_lag: true,
zero_latent_residual: false}`` (``latmpc.models.prober``); default empty = the paper-form prober.
``--jepa-from CKPT`` skips stage 1: it loads that checkpoint's JEPA (weights and norm buffers) and fits only
the prober with the config's prober settings (``prober_steps`` or ``steps``, ``prober_lr``, ``batch``,
``clip``, ``weight_decay``).
Recipe (§3.3): Adam, weight decay 1e-5, gradient clip 0.5, linear warm-up then cosine
(``lr_at``). Windows come from ``latmpc.data.dataset.windows(h5, H, U, split="train")``.

Checkpoint ``<out>/<name>-<model>-<config hash>-<run id>.pt`` holds the model kind, the
effective config, the state dicts, the loss history and the data path. Manifest row:
``kind=train``, ``config_hash`` of the effective config (CLI overrides applied), ``seed``,
``device``, ``model``, ``U``, ``wall_s``; ``notes`` carries the first/final loss, the
checkpoint path and the data path. ``trace_path`` stays empty (no latency trace).

[assume] list
-------------
* ``--model`` and ``--steps`` override the config before hashing, so the hash describes
  the run. ``--steps N`` also caps the schedule: ``total = min(total, N)`` and
  ``warmup = min(warmup, max(1, N // 10))``; the prober gets ``prober_steps`` (config)
  or N if that is 0.
* L-07a: ``--seed N`` replaces the config seed before hashing (so it enters the hash).
  ``--ckpt PATH`` writes the checkpoint to exactly PATH (parents created) instead of
  ``<out>/<name>-<model>-<hash>-<run id>.pt``; an existing file is refused (checked before
  training) unless ``--force``. The path is not part of the config hash; it is in ``notes``.
* L-07a: ``device: cuda`` (config field ``device``, used for model, batches and the manifest
  ``device`` column). The CPU ``torch.Generator`` that ``fit_jepa`` builds from ``seed`` cannot
  feed CUDA ``randn`` (SIGReg) directly; ``sigreg`` now draws its projections on the generator's
  device and moves them (models/jepa.py), so the seed is kept on CUDA too (coordinator fix). Formerly: on CUDA ``fit_jepa`` got ``seed=None`` and used the
  global CUDA RNG seeded by ``seed_all``. UNTESTED on a GPU (none on the build machine).
* L-23: ``prober_opts`` and ``jepa_from`` enter the config hash only when non-empty
  (``HASH_OMIT_IF_EMPTY``), so existing configs keep their hashes. ``jepa_from`` holds the run ID of the
  ``--jepa-from`` checkpoint (set by ``train`` before hashing). The checkpoint stores ``prober_opts``;
  ``load_model`` rebuilds the prober from it (old checkpoints have none = paper-form). The checkpoint's
  ``model`` stays ``jepa`` (the kind), but a flagged run's manifest ``model`` column is the variant name
  (``jepa_p2``...; plain ``jepa`` when no flag is set). For a refit ``loss_first/final`` are the prober's, the stage-1 loss
  history is carried over from the source, and ``notes`` has ``jepa_from=<run id>``, ``prober_opts=`` and
  ``prober_loss_first/final``. Seed: ``--seed`` seeds the new prober and the shuffling.
* "first loss" / "final loss" in ``notes`` are the means of the first and last
  ``min(10, steps)`` training steps (stage 1 for JEPA; the prober's are reported too).
* Shuffling uses a torch generator seeded with ``seed``; ``seed_all(seed)`` also seeds
  the weights. The batch size is ``min(batch, number of windows)``.
* Batch 2048 and 20k steps are the §3.3 defaults; the "50 epochs" clause is not used
  (steps rule), because the epoch length depends on the dataset size.
* Normalisation buffers are fitted on the training split's states and actions.
* The row's ``git_commit``/``dirty`` are those at the start of training (``mf.git_state()``
  passed as ``git_start``); if HEAD moved during the run, ``notes`` ends with ``git_moved=``.
* L-20a resume (time-sliced training, D-031):
  - ``--time-budget-min N`` (needs ``--resume-dir``) stops N minutes after ``train`` starts. With a
    resume dir, env ``RUNNER_DEADLINE`` (epoch seconds, set by the runner, A-01b) also stops it at
    ``RUNNER_DEADLINE - 5 min`` if that is earlier; without one the variable is ignored (nothing could be
    saved). A non-numeric value is an error. train.py never imports ``runner``.
  - The stop is checked after each completed step, never after a stage's last one, so every chunk
    advances by at least one step. A stop writes ``<resume dir>/train_state.pt`` (atomically) and
    exits 75 (``EXIT_RESUME``); it writes no checkpoint and no manifest row.
  - The state holds the weights (incl. norm buffers, and the prober's even in stage 1), the
    optimiser, the stage (``stage1`` or ``prober``; Predictive models have only ``stage1``) and its
    step, the SIGReg generator, the shuffle generator's state at the start of the current epoch with
    the number of batches handed out since (the resumed epoch draws the same permutation and drops
    those index lists, ``_EpochBatchSampler``), the loss histories and stage-1 ``pred``/``sigreg``
    terms, the run ID, the chunk chain and walls, the start ``git_state``, the checkpoint path and the
    data identity. The batch order is that of the old ``DataLoader(shuffle=True, generator=...)``, so an
    uninterrupted run is bit-identical to the pre-L-20a code, and a stopped and resumed run to an
    uninterrupted one (tests/test_train_resume.py; CPU).
  - A resume must have the same config hash, model, data identity and checkpoint path, else it is
    refused. A resumed run may overwrite its own ``--ckpt`` without ``--force``. On completion the
    state file is deleted.
  - The run ID is the first chunk's; each later chunk gets its own ID. Every train row's notes
    (resumed or not, so the keys match) end with ``data_config_hash`` and ``data_shards`` (the data
    ``/meta`` ``config_hash`` and ``shard_run_ids``, or the file's own ``run_id`` if unsharded; both
    survive a re-merge), ``chunks``, ``resume_chain`` (chunk IDs, first = run ID) and
    ``chunk_wall_s``. ``wall_s`` is the sum of the chunk walls (fetch and re-merge excluded).
    ``git_start`` is the first chunk's, so a commit change between chunks shows as ``git_moved=``.
  - ``train(stop_hook=...)`` (``(stage, step) -> bool``) is the test hook for placing a stop by step.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, ClassVar, Sequence

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

from latmpc import manifest as mf
from latmpc.config import BaseConfig, config_hash, load_yaml, to_dict
from latmpc.data.dataset import windows
from latmpc.models.baselines import PredictiveGRU, fit_predictive
from latmpc.models.jepa import JEPA, fit_jepa
from latmpc.models.prober import JEPAModel, PIProber, check_prober_opts, fit_prober, variant_name
from latmpc.utils import seed_all

MODELS = ("jepa", "pred", "pred_phys")
DEFAULT_OUT_DIR = mf.EXPERIMENT_DIR / "runs" / "train"
EXIT_RESUME = 75                  # L-20a: stopped at the budget/deadline, state saved (runner.cloud EXIT_RESUME)
RESUME_FILE = "train_state.pt"    # in --resume-dir
RESUME_VERSION = 1
DEADLINE_MARGIN_S = 5 * 60        # stop at RUNNER_DEADLINE - 5 min


@dataclasses.dataclass
class TrainConfig(BaseConfig):
    name: str = "train"
    seed: int = 0
    model: str = "jepa"
    H: int = 10                     # DESIGN §3.2
    U: int = 20                     # DESIGN §3.2
    batch: int = 2048               # DESIGN §3.3
    steps: int = 20000              # DESIGN §3.3 (cosine end)
    peak_lr: float = 5e-3
    final_lr: float = 1e-4
    warmup: int = 4000
    total: int = 20000
    weight_decay: float = 1e-5
    clip: float = 0.5
    prober_steps: int = 0           # [assume] 0 = same as steps
    prober_lr: float = 2e-3         # L-06a fit_prober default [assume]
    pred_hidden: int = 32           # [assume] see models/baselines.py
    lam_phys: float = 1.0           # [assume]
    lam_sig: float = 0.02           # DESIGN §3.3
    n_proj: int = 256               # DESIGN §5.2
    device: str = "cpu"
    prober_opts: dict = dataclasses.field(default_factory=dict)   # L-23 flags; {} = paper-form prober
    jepa_from: str = ""             # run ID of the --jepa-from checkpoint (stage-2-only refit)

    HASH_OMIT_IF_EMPTY: ClassVar[tuple] = ("prober_opts", "jepa_from")

    def validate(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}, got {self.model!r}")
        if self.steps < 1 or self.batch < 1:
            raise ValueError("steps and batch must be >= 1")
        check_prober_opts(self.prober_opts)
        if self.prober_opts and self.model != "jepa":
            raise ValueError("prober_opts only apply to model 'jepa'")


def apply_overrides(cfg: TrainConfig, model: str | None = None, steps: int | None = None,
                    seed: int | None = None) -> TrainConfig:
    """CLI overrides (module docstring [assume])."""
    kw = {}
    if seed is not None:
        kw["seed"] = int(seed)
    if model is not None:
        kw["model"] = model
    if steps is not None:
        n = int(steps)
        kw.update(steps=n, total=min(cfg.total, n), warmup=min(cfg.warmup, max(1, n // 10)))
    cfg = dataclasses.replace(cfg, **kw)
    cfg.validate()
    return cfg


def _head_tail(hist: list[float], n: int = 10) -> tuple[float, float]:
    m = max(1, min(n, len(hist)))
    return sum(hist[:m]) / m, sum(hist[-m:]) / m


def build_model(kind: str, cfg: TrainConfig):
    if kind == "jepa":
        return JEPA(lam_sig=cfg.lam_sig, n_proj=cfg.n_proj), PIProber(**check_prober_opts(cfg.prober_opts))
    return PredictiveGRU(hidden=cfg.pred_hidden, phys_reg=(kind == "pred_phys"), lam_phys=cfg.lam_phys), None


# --------------------------------------------------------------------------- L-20a resume helpers


def _attr_str(v) -> str:
    if isinstance(v, bytes):
        return v.decode("utf-8")
    return "" if v is None else str(v)


def data_meta(path: str | Path) -> dict:
    """The dataset's identity, stable across re-merges: ``/meta`` ``config_hash`` and the shard run IDs
    (``shard_run_ids`` of a merged file; an unmerged file is its own single shard, its ``run_id``)."""
    import h5py

    with h5py.File(path, "r") as f:
        a = dict(f["meta"].attrs) if "meta" in f else {}
    raw = _attr_str(a.get("shard_run_ids"))
    shards = [str(s) for s in json.loads(raw)] if raw else ([_attr_str(a["run_id"])] if a.get("run_id") is not None else [])
    return {"config_hash": _attr_str(a.get("config_hash")), "shards": shards}


class _EpochBatchSampler(BatchSampler):
    """``BatchSampler`` whose next epoch can start ``skip`` batches in (resume inside an epoch). The
    skipped index lists are drawn and dropped, so the permutation and the generator advance exactly
    as in an uninterrupted epoch, without loading the skipped windows."""

    skip = 0

    def __iter__(self):
        it = super().__iter__()
        k, self.skip = self.skip, 0
        for _ in range(k):
            if next(it, None) is None:
                return
        yield from it


class _Batches:
    """Re-iterable batch source for the fit_* loops; each ``iter`` is one shuffled epoch. It records
    the shuffle generator's state at the start of the current epoch and the batches handed out since,
    which is all a resumed run needs to continue the same sequence (``restore``)."""

    def __init__(self, loader: DataLoader, sampler: _EpochBatchSampler, gen: torch.Generator, dev):
        self.loader, self.sampler, self.gen, self.dev = loader, sampler, gen, dev
        self.epoch_gen_state, self.consumed, self._pending = None, 0, None

    def restore(self, st: dict) -> None:
        self._pending = st

    def state(self) -> dict:
        return {"epoch_gen_state": self.epoch_gen_state, "consumed": int(self.consumed)}

    def __iter__(self):
        if self._pending is not None:
            st, self._pending = self._pending, None
            self.gen.set_state(st["epoch_gen_state"])
            self.sampler.skip = self.consumed = int(st["consumed"])
        else:
            self.consumed = 0
        self.epoch_gen_state = self.gen.get_state()
        for b in self.loader:
            self.consumed += 1
            yield tuple(t.to(self.dev) for t in b)


def _deadline(t_start: float, time_budget_min: float | None, resume_dir) -> float:
    """Absolute stop time (epoch s): the budget from ``t_start`` and RUNNER_DEADLINE - 5 min, the earlier.
    RUNNER_DEADLINE is read only with a resume dir (without one a stop could not be saved)."""
    dl = math.inf
    if time_budget_min is not None:
        dl = t_start + 60.0 * float(time_budget_min)
    env = os.environ.get("RUNNER_DEADLINE", "").strip()
    if env and resume_dir is not None:
        try:
            dl = min(dl, float(env) - DEADLINE_MARGIN_S)
        except ValueError:
            raise ValueError(f"RUNNER_DEADLINE={env!r} is not an epoch second") from None
    return dl


def _load_resume(resume_dir) -> dict | None:
    if resume_dir is None:
        return None
    p = Path(resume_dir) / RESUME_FILE
    if not p.exists():
        return None
    st = torch.load(p, map_location="cpu", weights_only=False)
    if st.get("version") != RESUME_VERSION:
        raise ValueError(f"{p}: resume state version {st.get('version')!r}, expected {RESUME_VERSION}")
    return st


def _save_resume(resume_dir, st: dict) -> Path:
    d = Path(resume_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / RESUME_FILE
    tmp = d / (RESUME_FILE + ".tmp")
    torch.save(st, tmp)
    os.replace(tmp, p)              # atomic: a kill mid-write leaves the previous state
    return p


def train(cfg: TrainConfig, data: str | Path, *, manifest_path: str | Path = mf.DEFAULT_MANIFEST,
          out_dir: str | Path | None = None, ckpt_path: str | Path | None = None,
          force: bool = False, jepa_from: str | Path | None = None,
          resume_dir: str | Path | None = None, time_budget_min: float | None = None,
          stop_hook: Callable[[str, int], bool] | None = None) -> dict:
    """Train, save the checkpoint, append one ``train`` row. Returns a summary dict.
    ``jepa_from``: stage-2-only refit on that checkpoint's frozen JEPA (module docstring).

    L-20a: with ``resume_dir``, a stop at ``time_budget_min`` (minutes from this call), at
    RUNNER_DEADLINE - 5 min, or when ``stop_hook(stage, step)`` returns True (``stage`` is ``"stage1"``
    or ``"prober"``, ``step`` the steps done in it; for tests) saves the resume state and returns
    ``{"stopped": True, ...}`` without a checkpoint or manifest row. A state found in ``resume_dir`` is
    continued (module docstring, [assume] list)."""
    cfg.validate()
    t_start = time.time()
    if (time_budget_min is not None or stop_hook is not None) and resume_dir is None:
        raise ValueError("a time budget or stop hook needs a resume dir")
    deadline = _deadline(t_start, time_budget_min, resume_dir)
    rs = _load_resume(resume_dir)
    src = None
    if jepa_from is not None:
        if cfg.model != "jepa":
            raise ValueError("--jepa-from needs model 'jepa'")
        src = torch.load(jepa_from, map_location="cpu", weights_only=True)
        if src.get("model") != "jepa" or not src.get("run_id"):
            raise ValueError(f"{jepa_from}: not a JEPA checkpoint with a run id")
        cfg = dataclasses.replace(cfg, jepa_from=str(src["run_id"]))
        src_seed = (src.get("config") or {}).get("seed")
        if src_seed is not None and int(src_seed) != int(cfg.seed) and rs is None:
            warnings.warn(f"--jepa-from source seed {src_seed} differs from the config seed {cfg.seed}; the refit "
                          f"row is labelled seed {cfg.seed}, which pairs it with that seed in the open-loop report",
                          stacklevel=2)
    seed_all(cfg.seed)
    chash = config_hash(cfg)
    dmeta = data_meta(data)
    if rs is not None:                  # the state must belong to this exact run
        for key, want, got in (("config hash", rs["config_hash"], chash), ("model", rs["model"], cfg.model),
                               ("data /meta", rs["data_meta"], dmeta)):
            if want != got:
                raise ValueError(f"{resume_dir}: resume state has {key} {want!r}, this run has {got!r}")
    if ckpt_path is not None and Path(ckpt_path).exists() and not force:
        if rs is None or str(Path(ckpt_path)) != rs["ckpt"]:   # a resumed run may overwrite its own --ckpt
            raise FileExistsError(f"{ckpt_path} exists; pass --force to overwrite")
    t0 = time.perf_counter()
    git0 = tuple(rs["git_start"]) if rs is not None else mf.git_state()   # the commit the run starts on
    run_id = rs["run_id"] if rs is not None else mf.new_run_id()
    chunk_id = mf.new_run_id() if rs is not None else run_id
    chain = (list(rs["chain"]) if rs is not None else []) + [chunk_id]
    out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    if ckpt_path is not None:
        ckpt = Path(ckpt_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
    else:
        ckpt = out / f"{cfg.name}-{cfg.model}-{chash}-{run_id}.pt"
    if rs is not None and str(ckpt) != rs["ckpt"]:
        raise ValueError(f"{resume_dir}: resume state writes {rs['ckpt']}, this run {ckpt}")

    ds = windows(data, cfg.H, cfg.U, split="train")
    if len(ds) == 0:
        raise ValueError(f"{data}: no training windows for H={cfg.H}, U={cfg.U}")
    dev = torch.device(cfg.device)
    gen = torch.Generator().manual_seed(int(cfg.seed))
    # = DataLoader(ds, batch_size, shuffle=True, drop_last=True, generator=gen), with a skippable batch sampler
    sampler = _EpochBatchSampler(RandomSampler(ds, generator=gen), batch_size=min(cfg.batch, len(ds)),
                                 drop_last=True)
    loader = DataLoader(ds, batch_sampler=sampler, generator=gen)
    batches = _Batches(loader, sampler, gen, dev)

    sched = dict(peak_lr=cfg.peak_lr, final_lr=cfg.final_lr, warmup=cfg.warmup, total=cfg.total,
                 weight_decay=cfg.weight_decay, clip=cfg.clip)
    net, prober = build_model(cfg.model, cfg)
    summary: dict = {"run_id": run_id, "model": cfg.model, "config_hash": chash, "n_windows": len(ds)}

    def stopper(stage: str):
        if stop_hook is None and deadline == math.inf:
            return None
        return lambda step: bool((stop_hook is not None and stop_hook(stage, step)) or time.time() >= deadline)

    if rs is not None:                  # weights (incl. norm buffers), histories, batch position
        net.load_state_dict(rs["net"])
        if prober is not None:
            prober.load_state_dict(rs["prober"])
        stage, step0, fit_state = rs["stage"], int(rs["step"]), {"opt": rs["opt"], "gen": rs.get("gen")}
        hist, hist_p = list(rs["hist"]), list(rs["hist_p"])
        parts = {k: list(v) for k, v in rs["parts"].items()}
        batches.restore(rs["loader"])
    else:
        stage, step0, fit_state = ("prober" if src is not None else "stage1"), 0, {}
        hist, hist_p, parts = (list(src.get("loss_hist", [])) if src is not None else []), [], {}

    def suspend(st: dict) -> dict:
        """Save the resume state after an early stop; no checkpoint, no manifest row."""
        wall_c = time.perf_counter() - t0
        p = _save_resume(resume_dir, {
            "version": RESUME_VERSION, "config": to_dict(cfg), "config_hash": chash, "model": cfg.model,
            "run_id": run_id, "chain": chain, "chunk_wall_s": (list(rs["chunk_wall_s"]) if rs else []) + [wall_c],
            "git_start": list(git0), "ckpt": str(ckpt), "data_meta": dmeta, "stage": stage,
            "step": int(st["step"]), "opt": st["opt"], "gen": st.get("gen"), "loader": batches.state(),
            "net": net.state_dict(), "prober": None if prober is None else prober.state_dict(),
            "hist": hist, "hist_p": hist_p, "parts": parts})
        return {"stopped": True, "run_id": run_id, "chunk_id": chunk_id, "model": cfg.model,
                "config_hash": chash, "stage": stage, "step": int(st["step"]), "resume_state": str(p),
                "wall_s": wall_c}

    if cfg.model == "jepa":
        if rs is None:
            if src is not None:             # stage 2 only: frozen JEPA incl. norm buffers
                net.load_state_dict(src["state"]["jepa"])
            else:
                net.set_norm_from(torch.cat(ds.x, 0), torch.cat(ds.a, 0))
        net.to(dev)
        prober.to(dev)
        if stage == "stage1":
            new_parts: dict = {}
            hist += fit_jepa(net, batches, cfg.steps, seed=cfg.seed, parts=new_parts, start_step=step0,
                             state=fit_state, stop=stopper("stage1"), **sched)  # sigreg draws on the generator's device
            for k, v in new_parts.items():
                parts.setdefault(k, []).extend(v)
            if fit_state["stopped"]:
                return suspend(fit_state)
            stage, step0, fit_state = "prober", 0, {}
        if "pred" in parts:
            # the 2N-scaled SIGReg dominates the total loss, so its two terms are logged separately (PR #26 review)
            summary["pred_first"], summary["pred_final"] = _head_tail(parts["pred"])
            summary["sigreg_first"], summary["sigreg_final"] = _head_tail(parts["sigreg"])
        p_steps = cfg.prober_steps or cfg.steps
        hist_p += fit_prober(net, prober, batches, p_steps, lr=cfg.prober_lr, weight_decay=cfg.weight_decay,
                             clip=cfg.clip, start_step=step0, state=fit_state, stop=stopper("prober"))
        if fit_state["stopped"]:
            return suspend(fit_state)
        summary["prober_loss_first"], summary["prober_loss_final"] = _head_tail(hist_p)
        state = {"jepa": net.state_dict(), "prober": prober.state_dict()}
        params = JEPAModel(net, prober).cost_per_rollout_step()["params"]
    else:
        if rs is None:
            net.set_norm_from(ds.x, ds.a)
        net.to(dev)
        hist += fit_predictive(net, batches, cfg.steps, start_step=step0, state=fit_state,
                               stop=stopper("stage1"), **sched)
        if fit_state["stopped"]:
            return suspend(fit_state)
        state = {"pred": net.state_dict()}
        params = net.n_params()
    if src is not None:                     # a refit has no stage-1 loss of its own: report the prober's
        summary["loss_first"], summary["loss_final"] = summary["prober_loss_first"], summary["prober_loss_final"]
    else:
        summary["loss_first"], summary["loss_final"] = _head_tail(hist)
    opts = {k: True for k, v in check_prober_opts(cfg.prober_opts).items() if v}
    summary["name"] = variant_name(opts)
    summary["params"] = int(params)
    torch.save({"model": cfg.model, "config": to_dict(cfg), "config_hash": chash, "run_id": run_id,
                "state": state, "loss_hist": hist, "prober_loss_hist": hist_p, "data": str(data),
                "prober_opts": opts, "jepa_from": cfg.jepa_from, "data_meta": dmeta,
                "resume_chain": chain}, ckpt)
    wall_chunks = (list(rs["chunk_wall_s"]) if rs is not None else []) + [time.perf_counter() - t0]
    wall = sum(wall_chunks)
    notes = (f"loss_first={summary['loss_first']:.6g}; loss_final={summary['loss_final']:.6g}; "
             + (f"pred_first={summary['pred_first']:.6g}; pred_final={summary['pred_final']:.6g}; "
                f"sigreg_first={summary['sigreg_first']:.6g}; sigreg_final={summary['sigreg_final']:.6g}; "
                f"lam_sig={cfg.lam_sig:g}; " if "pred_final" in summary else "")
             + (f"prober_loss_first={summary['prober_loss_first']:.6g}; "
                f"prober_loss_final={summary['prober_loss_final']:.6g}; " if hist_p else "")
             + (f"jepa_from={cfg.jepa_from}; jepa_from_ckpt={jepa_from}; " if src is not None else "")
             + (f"prober_opts={','.join(opts)}; " if opts else "")
             + f"params={params}; windows={len(ds)}; ckpt={ckpt}; data={data}; "
             + f"data_config_hash={dmeta['config_hash'] or 'none'}; data_shards={','.join(dmeta['shards']) or 'none'}; "
             + f"chunks={len(chain)}; resume_chain={','.join(chain)}; "
             + f"chunk_wall_s={','.join(f'{w:.1f}' for w in wall_chunks)}")
    mf.append_row({"run_id": run_id, "kind": "train", "seed": cfg.seed, "device": cfg.device,
                   "model": summary["name"] if cfg.model == "jepa" else cfg.model, "U": cfg.U, "wall_s": round(wall, 3), "notes": notes},
                  manifest_path, cfg=cfg, git_start=git0)
    if rs is not None:                      # done: a stale state must not be resumed again
        (Path(resume_dir) / RESUME_FILE).unlink(missing_ok=True)
    summary.update(ckpt=str(ckpt), wall_s=wall, stopped=False, chain=chain)
    return summary


def load_model(ckpt: str | Path, device: str = "cpu"):
    """Checkpoint path -> DynamicsModel (``"nominal"`` -> NominalPhysics, ``"nominal_mhat"`` ->
    NominalMhatPhysics). A checkpoint's model carries its training ``run_id``."""
    if str(ckpt) == "nominal":
        from latmpc.models.baselines import NominalPhysics
        return NominalPhysics(device=device)
    if str(ckpt) == "nominal_mhat":
        from latmpc.models.baselines import NominalMhatPhysics
        return NominalMhatPhysics(device=device)
    blob = torch.load(ckpt, map_location=device, weights_only=True)  # tensors and plain data only: no code runs on load
    from latmpc.config import from_dict
    cfg = from_dict(TrainConfig, blob["config"])
    net, prober = build_model(blob["model"], cfg)      # the config's prober_opts are the checkpoint's
    if blob["model"] == "jepa":
        net.load_state_dict(blob["state"]["jepa"])
        prober.load_state_dict(blob["state"]["prober"])
        m = JEPAModel(net.to(device), prober.to(device))
    else:
        net.load_state_dict(blob["state"]["pred"])
        m = net.to(device).eval()
    m.run_id = blob.get("run_id", "")
    return m


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--seed", type=int, help="override the config seed (enters the config hash)")
    ap.add_argument("--jepa-from", help="stage-2-only refit: load this checkpoint's JEPA, skip stage 1")
    ap.add_argument("--ckpt", help="write the checkpoint to exactly this path")
    ap.add_argument("--force", action="store_true", help="allow --ckpt to overwrite an existing file")
    ap.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST))
    ap.add_argument("--out")
    ap.add_argument("--resume-dir", help="L-20a: save the resume state here on a stop; continue from it if present")
    ap.add_argument("--time-budget-min", type=float,
                    help=f"L-20a: stop after this many minutes, save to --resume-dir, exit {EXIT_RESUME}")
    a = ap.parse_args(argv)
    if a.time_budget_min is not None and not a.resume_dir:
        ap.error("--time-budget-min needs --resume-dir")
    seed = a.seed
    if a.jepa_from and seed is None:     # a refit inherits the source checkpoint's seed unless --seed says otherwise
        src_cfg = torch.load(a.jepa_from, map_location="cpu", weights_only=True).get("config") or {}
        seed = src_cfg.get("seed")
    cfg = apply_overrides(load_yaml(a.config, TrainConfig), a.model, a.steps, seed)
    s = train(cfg, a.data, manifest_path=a.manifest, out_dir=a.out, ckpt_path=a.ckpt, force=a.force,
              jepa_from=a.jepa_from, resume_dir=a.resume_dir, time_budget_min=a.time_budget_min)
    if s.get("stopped"):
        print(f"{s['run_id']} {s['model']} stopped in {s['stage']} after step {s['step']} "
              f"(chunk {s['chunk_id']}, {s['wall_s']:.1f}s); state {s['resume_state']}; exit {EXIT_RESUME}",
              file=sys.stderr)
        return EXIT_RESUME
    print(f"{s['run_id']} {s['model']} loss {s['loss_first']:.4g} -> {s['loss_final']:.4g} "
          f"params {s['params']} wall {s['wall_s']:.1f}s ckpt {s['ckpt']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
