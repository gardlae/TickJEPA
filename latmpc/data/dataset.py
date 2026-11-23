"""Training windows from a generated HDF5 file: ``windows(h5, H, U)`` (DESIGN §2, §3.2).

Each item is ``(x_hist (H,18), a_hist (H,4), a_fut (U,4), x_fut (U,18))``; a
``DataLoader`` batches them to ``(B,H,18), (B,H,4), (B,U,4), (B,U,18)``.

Time alignment (the same as ``latmpc.plan.mppi`` and ``latmpc.data.gen``): in an
episode, ``a[k]`` is applied over ``[t[k], t[k+1])``. A window anchored at the
current index ``i`` is::

    x_hist = x[i-H+1 : i+1]     a_hist = a[i-H : i]      (a_hist[j] produced x_hist[j])
    a_fut  = a[i : i+U]         x_fut  = x[i+1 : i+U+1]  (a_fut[j] produces x_fut[j])

so ``H <= i <= T-1-U`` and an episode of length ``T`` gives ``T - H - U`` windows
(none if ``T <= H + U``). Windows never cross episodes, and a split selects whole
episodes (``/splits``), so windows never cross splits either.

[assume] Extras beyond the DESIGN signature, all keyword-only with defaults:
``split`` (None = every episode), ``dtype`` (float32 for training; the file is
float64), ``include_diverged`` (True). The whole split is loaded into memory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import h5py
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

SPLITS = ("train", "val", "test")


class WindowDataset(Dataset):
    """In-memory windows over a set of episodes. ``index[n] = (episode position, i)``."""

    def __init__(self, episodes: Sequence[tuple[str, np.ndarray, np.ndarray]], H: int, U: int,
                 dtype: torch.dtype = torch.float32):
        if H < 1 or U < 1:
            raise ValueError("H and U must be >= 1")
        self.H, self.U = int(H), int(U)
        self.episode_keys: list[str] = []
        self.x: list[Tensor] = []
        self.a: list[Tensor] = []
        idx = []
        for key, x, a in episodes:
            if x.shape[0] != a.shape[0] or x.shape[1:] != (18,) or a.shape[1:] != (4,):
                raise ValueError(f"episode {key}: bad shapes x {x.shape}, a {a.shape}")
            e = len(self.episode_keys)
            self.episode_keys.append(key)
            self.x.append(torch.as_tensor(np.asarray(x), dtype=dtype))
            self.a.append(torch.as_tensor(np.asarray(a), dtype=dtype))
            T = x.shape[0]
            idx.extend((e, i) for i in range(self.H, T - self.U))
        self.index = np.asarray(idx, dtype=np.int64).reshape(-1, 2)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, n: int):
        e, i = (int(v) for v in self.index[n])
        x, a, H, U = self.x[e], self.a[e], self.H, self.U
        return x[i - H + 1:i + 1], a[i - H:i], a[i:i + U], x[i + 1:i + U + 1]


def read_splits(f: h5py.File) -> dict[str, np.ndarray]:
    return {s: np.asarray(f["splits"][s][()], dtype=np.int64) for s in SPLITS}


def windows(h5: str | Path | h5py.File, H: int = 10, U: int = 20, *, split: str | None = None,
            dtype: torch.dtype = torch.float32, include_diverged: bool = True) -> WindowDataset:
    """Dataset of ``(x_hist, a_hist, a_fut, x_fut)`` windows from one HDF5 file (DESIGN §3.2)."""
    own = not isinstance(h5, h5py.File)
    f = h5py.File(h5, "r") if own else h5
    try:
        keys = sorted(f["episodes"].keys())
        if split is not None:
            if split not in SPLITS:
                raise ValueError(f"split must be one of {SPLITS} or None, got {split!r}")
            wanted = set(int(k) for k in read_splits(f)[split])
            keys = [k for k in keys if int(k) in wanted]
        eps = []
        for k in keys:
            g = f["episodes"][k]
            if not include_diverged and bool(g.attrs.get("diverged", False)):
                continue
            eps.append((k, g["x"][()], g["a"][()]))
    finally:
        if own:
            f.close()
    return WindowDataset(eps, H, U, dtype)
