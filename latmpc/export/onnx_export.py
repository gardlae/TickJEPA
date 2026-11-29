"""ONNX export of a DynamicsModel's full ``rollout`` as one graph (L-10a).

Graph signature: inputs ``x_hist (S,10,18)``, ``a_hist (S,10,4)``, ``a_fut (S,U,4)``;
output ``x_pred (S,U,18)``. The batch axis ``S`` is dynamic; H = 10 and U are fixed
per file (U is part of the file name: ``<name>_U20.onnx``). :class:`JEPAModel` (any
object exposing ``.jepa`` and ``.prober``) and generic ``nn.Module`` rollouts are
wrapped; the model files are never modified.

Export-friendly rewrites live only in :class:`ExportWrapper`; the TCN (pad+conv1d), the GRUCell
unrolled in Python and the SO(3) exp trace as-is on CPU (torch/onnx at L-10a).

L-39: the wrapper passes ``a_hist`` to ``prober.integrate`` (as ``JEPAModel.rollout`` does), so the
L-23 probers P2 (``jepa_p2``: thrust_gain + drag + motor_lag) and P4 (``jepa_p4``: P2 +
zero_latent_residual) export too. Their extra ops trace as-is, with no rewrite: the motor-lag
loop over the fixed H = 10 history and the U steps unroll; clamps take Python-float bounds
(Clip); the gain is one MLP + exp per window. There is no data-dependent control flow (the
flag branches are Python booleans fixed at export). An unflagged prober ignores ``a_hist`` in
``integrate``, so its graph and file bytes are unchanged.
[assume] opset 17 and the TorchScript-based exporter (``dynamo=False``) are used as the
mature path for TensorRT 10 / JetPack 6; verify on the device.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

H_FIXED = 10
STATE_DIM, ACT_DIM = 18, 4
OPSET = 17  # [assume]
INPUT_NAMES = ("x_hist", "a_hist", "a_fut")
OUTPUT_NAMES = ("x_pred",)


class ExportWrapper(nn.Module):
    """float32 module around ``model.rollout`` with a fixed-U signature."""

    def __init__(self, model):
        super().__init__()
        if hasattr(model, "jepa") and hasattr(model, "prober"):
            self.jepa, self.prober = model.jepa, model.prober
            self._mod = None
        elif isinstance(model, nn.Module):
            self._mod, self.jepa, self.prober = model, None, None
        else:
            raise TypeError("model must be JEPAModel-like (.jepa/.prober) or an nn.Module "
                            "with rollout()")
        self.eval()

    def forward(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        if self._mod is not None:
            return self._mod.rollout(x_hist, a_hist, a_fut)
        s = self.jepa.latents(x_hist, a_hist, a_fut)[:, :-1]
        return self.prober.integrate(x_hist[:, -1], a_fut, s, a_hist=a_hist)


def onnx_path(out_dir: str | Path, name: str, U: int) -> Path:
    return Path(out_dir) / f"{name}_U{int(U)}.onnx"


def export_rollout(model, U: int, out_dir: str | Path, *, name: str | None = None,
                   opset: int = OPSET, example_batch: int = 4) -> Path:
    """Export ``model.rollout`` for horizon ``U`` and return the .onnx path."""
    wrap = ExportWrapper(model).float()
    name = name or getattr(model, "name", "model")
    path = onnx_path(out_dir, name, U)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(0)
    ex = sample_inputs(example_batch, int(U), g)
    with torch.no_grad():
        torch.onnx.export(
            wrap, ex, str(path), input_names=list(INPUT_NAMES),
            output_names=list(OUTPUT_NAMES), opset_version=opset, dynamo=False,
            dynamic_axes={n: {0: "S"} for n in INPUT_NAMES + OUTPUT_NAMES})
    return path


def ort_threads(threads: int | None = None) -> int:
    """Intra-op thread count for an onnxruntime session: ``threads`` if given, else ``OMP_NUM_THREADS``
    (the device scripts set it to the controller CPU count, PREREG section 5), else 0 = onnxruntime's
    default. Why (Orin CPU, 2026-11-19): with the default, onnxruntime starts one thread per physical
    core and pins them itself, ignoring the process's CPU mask; under ``taskset -c 0-3`` one worker
    landed on core 5 (a plant core) and S=64 took 26.9 ms against 6.8 ms with 4 threads."""
    if threads is None:
        env = os.environ.get("OMP_NUM_THREADS", "").strip()
        threads = int(env) if env.isdigit() else 0
    return max(int(threads), 0)


def make_session(path: str | Path, providers=("CPUExecutionProvider",), threads: int | None = None):
    """Raises if onnxruntime silently falls back from the first requested provider
    (it only warns), so a "GPU" timing cell can never be CPU timing (L-10a critic).
    ``threads``: see :func:`ort_threads`; the count used is ``sess.ort_threads``."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = ort_threads(threads)
    sess = ort.InferenceSession(str(path), so, providers=list(providers))
    sess.ort_threads = so.intra_op_num_threads
    got = sess.get_providers()
    if not got or got[0] != list(providers)[0]:
        raise RuntimeError(f"onnxruntime gave providers {got}, requested {list(providers)}")
    return sess


def _affinity():
    return frozenset(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None


def _np32(t) -> np.ndarray:
    return (t.detach().cpu().numpy() if isinstance(t, Tensor) else np.asarray(t)).astype(np.float32, copy=False)


class _OrtSession:
    """A make_session session rebuilt once when the calling thread's CPU mask changed (see OrtRollout)."""

    def __init__(self, path, providers):
        self._req, self.path = tuple(providers), str(path)
        self.sess = make_session(path, self._req)
        self.providers = list(self.sess.get_providers())
        self.threads = self.sess.ort_threads
        self._aff, self.rebuilds = _affinity(), 0

    def run(self, feeds: dict):
        aff = _affinity()
        if aff != self._aff:
            self.sess = make_session(self.path, self._req, self.threads)
            self._aff, self.rebuilds = aff, self.rebuilds + 1
        return self.sess.run(None, feeds)


class OrtRollout:
    """onnxruntime runner with the DynamicsModel ``rollout`` signature (torch in/out).

    The session's worker threads keep the CPU mask of the thread that created them. The LIVE loop
    builds the model first and pins the controller afterwards, so ``rollout`` rebuilds the session
    once when the calling thread's mask has changed since (in the loop's untimed warm-up plan);
    ``rebuilds`` counts it."""

    def __init__(self, path: str | Path, U: int | None = None,
                 providers=("CPUExecutionProvider",), name: str = "onnx"):
        self._s = _OrtSession(path, providers)
        self.name, self.U, self.path = name, U, str(path)
        self.providers = self._s.providers

    @property
    def sess(self):
        return self._s.sess

    @property
    def threads(self) -> int:
        return self._s.threads

    @property
    def rebuilds(self) -> int:
        return self._s.rebuilds

    def rollout(self, x_hist, a_hist, a_fut):
        out = self._s.run(dict(zip(INPUT_NAMES, map(_np32, (x_hist, a_hist, a_fut)))))[0]
        out = torch.from_numpy(out)
        return out.to(x_hist.dtype) if isinstance(x_hist, Tensor) else out

    def cost_per_rollout_step(self) -> dict:
        return {}


def sample_inputs(S: int, U: int, g: torch.Generator | None = None):
    """Near-hover inputs (identity attitude + noise, thrusts around 6.4 N) so the integrator
    stays in a sane range and the parity check is not dominated by blow-up."""
    xh = 0.1 * torch.randn(S, H_FIXED, STATE_DIM, generator=g)
    xh[..., 6:15] += torch.eye(3).reshape(9)
    ah = 6.4 + 0.5 * torch.randn(S, H_FIXED, ACT_DIM, generator=g)
    af = 6.4 + 0.5 * torch.randn(S, U, ACT_DIM, generator=g)
    return xh, ah, af


def check_parity(model, path: str | Path, S: int = 8, U: int | None = None, seed: int = 0,
                 tol: float = 1e-4) -> float:
    """Max abs error torch (float32) vs onnxruntime CPU; raises if >= tol."""
    sess = make_session(path)
    if U is None:
        U = int(sess.get_inputs()[2].shape[1])
    g = torch.Generator().manual_seed(seed)
    xh, ah, af = sample_inputs(S, U, g)
    wrap = ExportWrapper(model).float()
    with torch.no_grad():
        ref = wrap(xh, ah, af).numpy()
    got = sess.run(None, dict(zip(INPUT_NAMES, (xh.numpy(), ah.numpy(), af.numpy()))))[0]
    err = float(np.max(np.abs(ref - got)))
    if not err < tol:
        raise AssertionError(f"ONNX parity failed: max abs err {err:.3e} >= {tol:.1e}")
    return err


# --- L-20b: CLI entry point ------------------------------------------------------------------

MAX_FILE_MB = 5.0   # A-01 (7): each committed file <= 5 MB


def _sha16(path: str | Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def export_checkpoint(ckpt: str | Path, Us, out_dir: str | Path, *, name: str | None = None,
                      tol: float = 1e-4, S: int = 8, seed: int = 0,
                      max_mb: float = MAX_FILE_MB) -> list[dict]:
    """Load ``ckpt`` with ``latmpc.train.load_model``, export one file per U as
    ``<name or ckpt stem>_U<U>.onnx`` and check parity (raises ``AssertionError`` if any
    max abs error >= tol, ``ValueError`` if a file exceeds ``max_mb``). Each file is exported to a
    temp dir in ``out_dir`` and moved into place only if it passes, so a failure leaves any
    existing file untouched (earlier U values that passed are kept). Returns one dict per U."""
    from latmpc.train import load_model
    blob = torch.load(ckpt, map_location="cpu", weights_only=True)
    opts = blob.get("prober_opts") or {}
    model = load_model(ckpt)
    name = name or Path(ckpt).stem
    import os
    import shutil
    import tempfile
    rows = []
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    for U in Us:
        # export into a temp dir beside the target; move into place only after parity and
        # size pass, so a failure never overwrites or leaves a bad file in out_dir
        tmp = Path(tempfile.mkdtemp(prefix=".onnx_tmp_", dir=out_dir))
        try:
            tpath = export_rollout(model, int(U), tmp, name=name)
            err = check_parity(model, tpath, S=S, U=int(U), seed=seed, tol=tol)
            mb = tpath.stat().st_size / 1e6
            if mb > max_mb:
                raise ValueError(f"{onnx_path(out_dir, name, U)} would be {mb:.2f} MB > "
                                 f"{max_mb} MB limit")
            path = onnx_path(out_dir, name, U)
            os.replace(tpath, path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        rows.append({"U": int(U), "path": str(path), "max_abs_err": err, "mb": mb,
                     "sha256_16": _sha16(path), "prober_opts": sorted(opts)})
    return rows


def main(argv=None) -> int:
    """``python3 -m latmpc.export.onnx_export --ckpt weights/ckpt/<f>.pt --U 10 15 20
    --out-dir weights/onnx [--name N] [--tol 1e-4]``; exit 1 on a parity/size failure."""
    import argparse
    ap = argparse.ArgumentParser(description="Export a checkpoint's rollout to ONNX per U "
                                             "and check onnxruntime parity (L-20b).")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--U", type=int, nargs="+", default=[10, 15, 20])
    ap.add_argument("--out-dir", default="weights/onnx")
    ap.add_argument("--name", default=None, help="file stem (default: checkpoint stem)")
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--S", type=int, default=8, help="parity batch size")
    ap.add_argument("--seed", type=int, default=0, help="parity input seed")
    ap.add_argument("--max-mb", type=float, default=MAX_FILE_MB)
    a = ap.parse_args(argv)
    try:
        rows = export_checkpoint(a.ckpt, a.U, a.out_dir, name=a.name, tol=a.tol, S=a.S,
                                 seed=a.seed, max_mb=a.max_mb)
    except (AssertionError, ValueError, RuntimeError) as e:
        print(f"onnx_export: FAIL: {e}")
        return 1
    for r in rows:
        print(f"onnx_export: {r['path']} U={r['U']} max_abs_err={r['max_abs_err']:.3e} "
              f"(tol {a.tol:.0e}) size={r['mb']:.3f} MB sha256={r['sha256_16']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
