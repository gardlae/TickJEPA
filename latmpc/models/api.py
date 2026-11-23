"""The DynamicsModel protocol, verbatim from DESIGN §3.3.

Alignment (DESIGN §3.2, same as ``latmpc.plan.mppi``): ``x_hist[:, -1]`` is the
current state; ``a_hist[:, j]`` produced ``x_hist[:, j]``; ``a_fut[:, j]`` is applied
during step ``j`` and produces output state ``j``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from torch import Tensor


@runtime_checkable
class DynamicsModel(Protocol):
    name: str

    def rollout(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        """(B,H,18),(B,H,4),(B,U,4) -> predicted metric states (B,U,18). Must be batched over B for MPPI."""
        ...

    def cost_per_rollout_step(self) -> dict:
        """FLOPs estimate and parameter count, for reporting."""
        ...
