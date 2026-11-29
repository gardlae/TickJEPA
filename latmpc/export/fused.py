"""Fused rollout + MPPI cost as one ONNX graph (L-08c, D-026 a option 3).

Fused cost graph (``<name>_cost_U<U>.onnx``)
    inputs  ``x_hist (1,10,18)``, ``a_hist (1,10,4)``, ``a_fut (S,U,4)``, ``x_ref (U,18)``, ``a_ref (U,4)``,
            ``q (4,)``, ``r (4,)``, ``MT (4,4)``; output ``cost (S,)``. float32; ``S`` is dynamic, H = 10
            and U fixed per file. The one history is broadcast to the S samples inside the graph.
    The rollout is :class:`~latmpc.export.onnx_export.ExportWrapper` (the model-only graph, unchanged and
    still exported on its own for the timing card) and the cost is :func:`latmpc.plan.mppi.trajectory_cost`,
    the reference planner's own function, so the two cannot drift apart.
    Constants are graph INPUTS, not baked: Q, R and the mixer can change without a re-export. ``MT`` is the
    transposed X mixer M^T in ``noise_space="wrench"``; in ``"motor"`` space pass the identity
    (``da @ I == da`` exactly for finite values), so one file serves both noise spaces.

Engine protocol used by :class:`latmpc.plan.mppi.MPPI` (opt-in): a model object with
``rollout_cost(x_hist, a_hist, a_fut, x_ref, a_ref, q, r, MT) -> (S,)`` (``MT`` None in motor space)
replaces ``model.rollout`` + the torch cost; :class:`OrtFusedCost` is one. Models without that method
take the unchanged reference path.

[assume] TensorRT: the graph uses only standard opset-17 ops (the SO(3) log adds ArgMax, Atan, If,
EyeLike, CumSum, GatherElements to the model graph's ops). UNTESTED with TensorRT (no TensorRT here,
2026-11-20); a fused TensorRT runner is L-10g's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from latmpc.export.onnx_export import (ACT_DIM, OPSET, STATE_DIM, ExportWrapper, OrtRollout,
                                       _np32, _OrtSession, make_session, sample_inputs)
from latmpc.plan.mppi import trajectory_cost

COST_INPUTS = ("x_hist", "a_hist", "a_fut", "x_ref", "a_ref", "q", "r", "MT")
COST_OUTPUTS = ("cost",)


class FusedCostWrapper(nn.Module):
    """float32 rollout (``ExportWrapper``) + :func:`trajectory_cost`, one history for all samples."""

    def __init__(self, model):
        super().__init__()
        self.roll = ExportWrapper(model)
        self.eval()

    def forward(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor, x_ref: Tensor, a_ref: Tensor,
                q: Tensor, r: Tensor, MT: Tensor) -> Tensor:
        n = a_fut.shape[0]
        X = self.roll(x_hist.expand(n, -1, -1), a_hist.expand(n, -1, -1), a_fut)
        return trajectory_cost(X, a_fut, x_ref, a_ref, q, r, MT)


def fused_path(out_dir: str | Path, name: str, U: int) -> Path:
    return Path(out_dir) / f"{name}_cost_U{int(U)}.onnx"


def mixer_T(noise_space: str = "wrench", dtype=torch.float32) -> Tensor:
    """The ``MT`` input: M^T (the planner's X mixer, ``MPPI._M``) for "wrench", the identity for "motor"."""
    if noise_space == "motor":
        return torch.eye(4, dtype=dtype)
    if noise_space != "wrench":
        raise ValueError("noise_space must be 'wrench' or 'motor'")
    from latmpc.plan.mppi import MPPI, MPPIConfig

    class _NoModel:                            # the planner builds M; only its constructor runs
        def rollout(self, *a):
            raise NotImplementedError

    return MPPI(_NoModel(), MPPIConfig())._M.to(dtype).T


def sample_cost_inputs(S: int, U: int, g: torch.Generator | None = None, noise_space: str = "wrench"):
    """Near-hover fused-cost inputs (as :func:`sample_inputs`), hover reference, Table II Q and R."""
    from latmpc.plan.mppi import MPPIConfig
    xh, ah, af = sample_inputs(S, U, g)
    x_ref = torch.zeros(U, STATE_DIM)
    x_ref[:, 6:15] = torch.eye(3).reshape(9)
    x_ref[:, 0:3] = 0.05 * torch.randn(U, 3, generator=g)
    a_ref = 6.4 + 0.1 * torch.randn(U, ACT_DIM, generator=g)
    cfg = MPPIConfig()
    q = torch.tensor(cfg.Q, dtype=torch.float32)
    r = torch.tensor(cfg.R, dtype=torch.float32)
    return xh[:1].contiguous(), ah[:1].contiguous(), af, x_ref, a_ref, q, r, mixer_T(noise_space)


def export_fused_cost(model, U: int, out_dir: str | Path, *, name: str | None = None,
                      opset: int = OPSET, example_batch: int = 4) -> Path:
    """Export rollout + cost for horizon ``U`` (``<name>_cost_U<U>.onnx``) and return the path."""
    wrap = FusedCostWrapper(model).float()
    name = name or getattr(model, "name", "model")
    path = fused_path(out_dir, name, U)
    path.parent.mkdir(parents=True, exist_ok=True)
    ex = sample_cost_inputs(example_batch, int(U), torch.Generator().manual_seed(0))
    with torch.no_grad():
        torch.onnx.export(
            wrap, ex, str(path), input_names=list(COST_INPUTS), output_names=list(COST_OUTPUTS),
            opset_version=opset, dynamo=False, dynamic_axes={"a_fut": {0: "S"}, "cost": {0: "S"}})
    return path


class OrtFusedCost:
    """onnxruntime runner of the fused cost graph with the MPPI engine protocol (``rollout_cost``).

    ``rollout``: the model-only graph (``rollout_path`` or an existing runner), so the object is also a
    DynamicsModel (the loop's metrics and the timing card's model-only cell); without one it raises.
    ``action_bounds``: give the source model's bounds to clamp samples exactly as with that model."""

    def __init__(self, path: str | Path, U: int | None = None, providers=("CPUExecutionProvider",),
                 name: str = "onnx-fused", rollout=None, action_bounds=None):
        self._s = _OrtSession(path, providers)
        self.name, self.U, self.path = name, U, str(path)
        self.providers, self.threads = self._s.providers, self._s.threads
        if isinstance(rollout, (str, Path)):
            rollout = OrtRollout(rollout, U, providers=providers)
        self._rollout = rollout
        if action_bounds is not None:
            self.action_bounds = (float(action_bounds[0]), float(action_bounds[1]))

    @property
    def rebuilds(self) -> int:
        return self._s.rebuilds

    def rollout_cost(self, x_hist, a_hist, a_fut, x_ref, a_ref, q, r, MT=None) -> Tensor:
        if MT is None:
            MT = np.eye(4, dtype=np.float32)
        xh, ah = x_hist, a_hist
        if xh.dim() == 2:
            xh, ah = xh[None], ah[None]
        if xh.shape[0] != 1:                   # the graph takes one history; every sample shares it
            if not (bool((xh == xh[:1]).all()) and bool((ah == ah[:1]).all())):
                raise ValueError("OrtFusedCost takes one shared history; got differing rows")
            xh, ah = xh[:1], ah[:1]
        feeds = dict(zip(COST_INPUTS, map(_np32, (xh, ah, a_fut, x_ref, a_ref, q, r, MT))))
        out = torch.from_numpy(self._s.run(feeds)[0])
        return out.to(a_fut.dtype) if isinstance(a_fut, Tensor) else out

    def rollout(self, x_hist, a_hist, a_fut):
        if self._rollout is None:
            raise NotImplementedError("OrtFusedCost has no model-only graph (pass rollout=...)")
        return self._rollout.rollout(x_hist, a_hist, a_fut)

    def cost_per_rollout_step(self) -> dict:
        return {}


def check_fused_parity(model, path: str | Path, S: int = 8, U: int | None = None, seed: int = 0,
                       tol: float = 1e-5, noise_space: str = "wrench") -> float:
    """Max relative error (|d| / max(1, |c|)) of the torch float32 fused cost vs onnxruntime CPU;
    raises if >= tol."""
    sess = make_session(path)
    if U is None:
        U = int(sess.get_inputs()[2].shape[1])
    ins = sample_cost_inputs(S, U, torch.Generator().manual_seed(seed), noise_space)
    with torch.no_grad():
        ref = FusedCostWrapper(model).float()(*ins).numpy()
    got = sess.run(None, dict(zip(COST_INPUTS, (t.numpy() for t in ins))))[0]
    err = float(np.max(np.abs(ref - got) / np.maximum(1.0, np.abs(ref))))
    if not err < tol:
        raise AssertionError(f"fused cost parity failed: max rel err {err:.3e} >= {tol:.1e}")
    return err
