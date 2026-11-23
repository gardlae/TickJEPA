"""Seeding, SO(3) helpers and a timer (DESIGN §1, §2).

SO(3) functions are torch, batched over any leading dims, and keep the input
dtype/device (use float64 where precision matters). Rotation matrices are
body->world; in the 18-number state they are stored row-major (DESIGN §1),
see :func:`mat_to_vec9` / :func:`vec9_to_mat`.
"""

from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
from torch import Tensor

# Below this angle the Taylor series replaces sin(t)/t-type ratios.
_SMALL_ANGLE = 1e-4
# Within this distance of pi, log() reads the axis from the symmetric part.
_NEAR_PI = 1e-2


# --------------------------------------------------------------------------- seeding


def seed_all(seed: int) -> None:
    """Seed Python ``random``, numpy's legacy global RNG and torch (CPU + CUDA).

    Code that needs independent streams should still derive its own
    generators from the seed; this only fixes the global state.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)  # also seeds all CUDA devices
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------- SO(3)


def hat(w: Tensor) -> Tensor:
    """(..., 3) -> (..., 3, 3) skew-symmetric matrix with hat(w) @ u = w x u."""
    if w.shape[-1] != 3:
        raise ValueError(f"hat expects (..., 3), got {tuple(w.shape)}")
    x, y, z = w.unbind(-1)
    o = torch.zeros_like(x)
    return torch.stack(
        (
            torch.stack((o, -z, y), -1),
            torch.stack((z, o, -x), -1),
            torch.stack((-y, x, o), -1),
        ),
        -2,
    )


def vee(W: Tensor) -> Tensor:
    """(..., 3, 3) -> (..., 3); inverse of :func:`hat` (uses the skew part)."""
    if W.shape[-2:] != (3, 3):
        raise ValueError(f"vee expects (..., 3, 3), got {tuple(W.shape)}")
    return 0.5 * torch.stack(
        (
            W[..., 2, 1] - W[..., 1, 2],
            W[..., 0, 2] - W[..., 2, 0],
            W[..., 1, 0] - W[..., 0, 1],
        ),
        -1,
    )


def _eye_like(R: Tensor) -> Tensor:
    return torch.eye(3, dtype=R.dtype, device=R.device).expand(R.shape)


def so3_exp(w: Tensor) -> Tensor:
    """Rodrigues: (..., 3) rotation vector -> (..., 3, 3) rotation matrix."""
    th2 = (w * w).sum(-1)
    # Test smallness on th2 and take the sqrt of a masked value, so the
    # gradient stays finite at w = 0 (sqrt'(0) = inf would leak NaN through where).
    small = th2 < _SMALL_ANGLE * _SMALL_ANGLE
    th_safe = torch.where(small, torch.ones_like(th2), th2).sqrt()
    th2_safe = th_safe * th_safe
    a = torch.where(small, 1.0 - th2 / 6.0 + th2 * th2 / 120.0, torch.sin(th_safe) / th_safe)
    b = torch.where(
        small, 0.5 - th2 / 24.0 + th2 * th2 / 720.0, (1.0 - torch.cos(th_safe)) / th2_safe
    )
    K = hat(w)
    return _eye_like(K) + a[..., None, None] * K + b[..., None, None] * (K @ K)


def so3_log(R: Tensor) -> Tensor:
    """(..., 3, 3) rotation matrix -> (..., 3) rotation vector, angle in [0, pi].

    Robust near 0 (series) and near pi (axis from the symmetric part, sign
    from the skew part). At exactly pi the sign is arbitrary; both are valid.
    """
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"so3_log expects (..., 3, 3), got {tuple(R.shape)}")
    s = vee(R)  # = sin(theta) * n
    sin_th = s.norm(dim=-1)
    cos_th = 0.5 * (R.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0)
    th = torch.atan2(sin_th, cos_th)  # better conditioned than acos near 0 and pi

    # Generic and small-angle branch: w = th / sin(th) * s.
    small = th < _SMALL_ANGLE
    th2 = th * th
    sin_safe = torch.where(small | (sin_th == 0), torch.ones_like(sin_th), sin_th)
    ratio = torch.where(small, 1.0 + th2 / 6.0 + 7.0 * th2 * th2 / 360.0, th / sin_safe)
    w_generic = ratio[..., None] * s

    # Near-pi branch: (R + R^T)/2 = cos I + (1 - cos) n n^T.
    near_pi = th > (math.pi - _NEAR_PI)
    one_m_cos = torch.where(near_pi, 1.0 - cos_th, torch.ones_like(cos_th))
    S = 0.5 * (R + R.transpose(-1, -2))
    M = (S - cos_th[..., None, None] * _eye_like(R)) / one_m_cos[..., None, None]  # ~ n n^T
    diag = M.diagonal(dim1=-2, dim2=-1)
    k = diag.argmax(-1)
    col = torch.gather(M, -1, k[..., None, None].expand(*M.shape[:-1], 1)).squeeze(-1)
    dk = torch.gather(diag, -1, k[..., None]).clamp_min(1e-300).sqrt()
    n = col / dk
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    sign = torch.where((n * s).sum(-1) < 0, -torch.ones_like(th), torch.ones_like(th))
    w_pi = (sign * th)[..., None] * n

    return torch.where(near_pi[..., None], w_pi, w_generic)


def orthonormalise(M: Tensor) -> Tensor:
    """Nearest rotation (Frobenius) to (..., 3, 3) M via SVD; det = +1."""
    U, _, Vh = torch.linalg.svd(M)
    d = torch.linalg.det(U @ Vh)
    D = torch.ones(M.shape[:-1], dtype=M.dtype, device=M.device)
    D = torch.cat((D[..., :2], d[..., None]), -1)
    return U @ (D[..., :, None] * Vh)


def mat_to_vec9(R: Tensor) -> Tensor:
    """(..., 3, 3) -> (..., 9), row-major (DESIGN §1 state layout)."""
    return R.reshape(*R.shape[:-2], 9)


def vec9_to_mat(r: Tensor) -> Tensor:
    """(..., 9) row-major -> (..., 3, 3)."""
    if r.shape[-1] != 9:
        raise ValueError(f"vec9_to_mat expects (..., 9), got {tuple(r.shape)}")
    return r.reshape(*r.shape[:-1], 3, 3)


def rotation_angle_deg(R_a: Tensor, R_b: Tensor) -> Tensor:
    """Geodesic angle between rotations, in degrees (attitude error, DESIGN §3.3)."""
    return torch.rad2deg(so3_log(R_a.transpose(-1, -2) @ R_b).norm(dim=-1))


# --------------------------------------------------------------------------- timing


class Timer:
    """Wall-clock context manager (``time.perf_counter``).

    With ``cuda_sync=True`` it calls ``torch.cuda.synchronize()`` on entry and
    exit, so GPU work is included. Warm-up exclusion is the caller's job.
    """

    def __init__(self, cuda_sync: bool = False):
        self.cuda_sync = cuda_sync and torch.cuda.is_available()
        self.elapsed_s: float | None = None
        self._t0 = 0.0

    def __enter__(self) -> "Timer":
        if self.cuda_sync:
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        if self.cuda_sync:
            torch.cuda.synchronize()
        self.elapsed_s = time.perf_counter() - self._t0
