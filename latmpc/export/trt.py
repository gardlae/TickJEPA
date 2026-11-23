"""TensorRT engine build + runner (L-10a). UNTESTED: no TensorRT on the build machine.

Everything is import-guarded: importing this module never fails; :data:`HAVE_TRT` says
whether ``tensorrt`` (and pycuda-free torch CUDA buffers) are usable. Use on the Jetson
(TensorRT from JetPack, venv with ``--system-site-packages``).

[assume, verify on device] TensorRT 10.x Python API (``set_memory_pool_limit``,
``execute_async_v3``, ``set_tensor_address``, ``build_serialized_network``); the 8.6 API
differs (``max_workspace_size``, bindings). Device buffers are torch CUDA tensors, so
no pycuda is needed.

Precisions: ``fp32``, ``fp16``, ``int8`` (INT8 needs a calibration .npy of real windows,
see :class:`NpyEntropyCalibrator`; layers that cannot run in INT8 fall back to FP16
because both flags are set). Optimisation profile over S in [64, 1024] (opt = 512).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

try:  # pragma: no cover - not available off-device
    import tensorrt as trt
    HAVE_TRT = True
except Exception:  # noqa: BLE001
    trt = None
    HAVE_TRT = False

INPUT_NAMES = ("x_hist", "a_hist", "a_fut")
OUTPUT_NAME = "x_pred"
H_FIXED, STATE_DIM, ACT_DIM = 10, 18, 4
S_MIN, S_OPT, S_MAX = 64, 512, 1024
PRECISIONS = ("fp32", "fp16", "int8")


def engine_path(onnx_file: str | Path, precision: str, s_range=None, calib: str | Path | None = None) -> Path:
    """Engine file name carries precision, the S profile and (INT8) the calibration set, so a
    cached engine is never reused after either changes (L-10a critic)."""
    lo, opt, hi = s_range or (S_MIN, S_OPT, S_MAX)
    tag = f".{precision}.S{lo}-{opt}-{hi}"
    if precision == "int8" and calib is not None:
        tag += "." + Path(str(calib)).name
    return Path(onnx_file).with_suffix(tag + ".plan")


def _shapes(S: int, U: int):
    return {"x_hist": (S, H_FIXED, STATE_DIM), "a_hist": (S, H_FIXED, ACT_DIM),
            "a_fut": (S, U, ACT_DIM)}


def make_calibration_npy(path: str | Path, x_hist: np.ndarray, a_hist: np.ndarray,
                         a_fut: np.ndarray) -> Path:
    """Save real windows as one npz-like set of three .npy files: ``<path>.x_hist.npy`` etc."""
    path = Path(path)
    for n, a in zip(INPUT_NAMES, (x_hist, a_hist, a_fut)):
        np.save(f"{path}.{n}.npy", np.asarray(a, dtype=np.float32))
    return path


if HAVE_TRT:  # pragma: no cover
    class NpyEntropyCalibrator(trt.IInt8EntropyCalibrator2):
        """Feeds batches of real windows from ``<prefix>.{x_hist,a_hist,a_fut}.npy``.
        [assume] IInt8EntropyCalibrator2 is deprecated in TensorRT 10 (explicit quantization
        is preferred) but still supported; revisit on the device (L-10b)."""

        def __init__(self, prefix: str | Path, cache_file: str | Path, batch: int = 64):
            super().__init__()
            import torch
            self.arrs = [np.load(f"{prefix}.{n}.npy").astype(np.float32) for n in INPUT_NAMES]
            self.n, self.batch, self.i = len(self.arrs[0]), batch, 0
            self.cache_file = Path(cache_file)
            self.bufs = None
            self.torch = torch

        def get_batch_size(self):
            return self.batch

        def get_batch(self, names):
            if self.i + self.batch > self.n:
                return None
            sl = slice(self.i, self.i + self.batch)
            self.bufs = [self.torch.from_numpy(a[sl]).cuda().contiguous() for a in self.arrs]
            self.i += self.batch
            by_name = dict(zip(INPUT_NAMES, self.bufs))      # TRT asks in its own order
            return [int(by_name[n].data_ptr()) for n in names]

        def read_calibration_cache(self):
            return self.cache_file.read_bytes() if self.cache_file.exists() else None

        def write_calibration_cache(self, cache):
            self.cache_file.write_bytes(cache)


def build_engine(onnx_file: str | Path, precision: str = "fp16", out: str | Path | None = None,
                 *, U: int, calib_prefix: str | Path | None = None, workspace_gb: float = 1.0,
                 s_range: tuple[int, int, int] = (S_MIN, S_OPT, S_MAX)) -> Path:
    """Build a serialized engine with the Python API; falls back to ``trtexec``."""
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}")
    if precision == "int8" and calib_prefix is None:
        raise ValueError("int8 needs calib_prefix (real windows, see make_calibration_npy)")
    out = Path(out) if out else engine_path(onnx_file, precision)
    if not HAVE_TRT:
        calib_cache = Path(out).with_suffix(".calib")
        if precision == "int8" and not calib_cache.exists():
            # trtexec --int8 without --calib silently uses dummy scales (L-10a critic)
            raise RuntimeError("INT8 via trtexec needs a calibration cache "
                               f"({calib_cache}); build it once with the tensorrt Python API")
        return build_with_trtexec(onnx_file, precision, out, U=U, s_range=s_range,
                                  calib_cache=str(calib_cache) if precision == "int8" else None)
    logger = trt.Logger(trt.Logger.WARNING)  # pragma: no cover
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # explicit batch is the default in TRT 10
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(Path(onnx_file).read_bytes()):
        raise RuntimeError("ONNX parse failed: " + "; ".join(
            str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))
    if precision in ("fp16", "int8"):
        cfg.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        cfg.set_flag(trt.BuilderFlag.INT8)
        calib = NpyEntropyCalibrator(calib_prefix, Path(out).with_suffix(".calib"))
        cfg.int8_calibrator = calib
        cprof = builder.create_optimization_profile()   # calibrate at the calibrator's batch
        for n in INPUT_NAMES:
            sh = _shapes(calib.batch, U)[n]
            cprof.set_shape(n, sh, sh, sh)
        cfg.set_calibration_profile(cprof)
    prof = builder.create_optimization_profile()
    lo, opt, hi = s_range
    for n in INPUT_NAMES:
        prof.set_shape(n, _shapes(lo, U)[n], _shapes(opt, U)[n], _shapes(hi, U)[n])
    cfg.add_optimization_profile(prof)
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError("TensorRT build failed")
    Path(out).write_bytes(bytes(blob))
    return Path(out)


def trtexec_command(onnx_file, precision, out, *, U, s_range=(S_MIN, S_OPT, S_MAX),
                    exe="trtexec", calib_cache: str | None = None) -> list[str]:
    lo, opt, hi = s_range
    fmt = lambda S: ",".join(f"{n}:{'x'.join(map(str, sh))}" for n, sh in _shapes(S, U).items())
    cmd = [exe, f"--onnx={onnx_file}", f"--saveEngine={out}", f"--minShapes={fmt(lo)}",
           f"--optShapes={fmt(opt)}", f"--maxShapes={fmt(hi)}"]
    if precision in ("fp16", "int8"):
        cmd.append("--fp16")
    if precision == "int8":
        cmd.append("--int8")
        if calib_cache:
            cmd.append(f"--calib={calib_cache}")
    return cmd


def build_with_trtexec(onnx_file, precision, out, *, U, s_range=(S_MIN, S_OPT, S_MAX),
                       calib_cache: str | None = None) -> Path:
    if precision == "int8" and not calib_cache:
        raise RuntimeError("INT8 via trtexec needs calib_cache; refusing an uncalibrated engine")
    exe = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"  # [assume] JetPack path
    if not (shutil.which("trtexec") or Path(exe).exists()):
        raise RuntimeError("neither the tensorrt Python module nor trtexec is available")
    subprocess.run(trtexec_command(onnx_file, precision, out, U=U, s_range=s_range, exe=exe,
                                   calib_cache=calib_cache),
                   check=True)
    return Path(out)


class TRTRollout:
    """Engine runner with the DynamicsModel ``rollout`` signature (CUDA torch tensors).

    ``trt_sync`` (default True) is the reference behaviour, unchanged: shapes set on every call, a fresh
    output tensor, and a stream synchronisation after the enqueue (so a CUDA graph capture around it fails and
    MPPI stays eager). The MPPI fast step (L-53) sets ``trt_sync = False`` on its runner (rows note
    ``trt_sync=0``): no host synchronisation (the enqueue is ordered on the caller's torch stream, so later
    torch ops on that stream see the output), a persistent output buffer per S (TensorRT binds fixed
    addresses), and capturable: the first call at a new shape must be eager (it sets the input shapes and
    enqueues once, as TensorRT asks before a capture); a capture at a shape not enqueued eagerly just before
    raises, so the planner's capture falls back to eager. The returned tensor is a fresh copy either way.
    UNTESTED: no TensorRT on the build machine.
    TODO(L-53, Orin): confirm a captured graph around ``execute_async_v3`` replays correctly; until then the
    planner's replay checks (``MPPI._fs_verify``) are the guard: a graph that disagrees with eager is
    dropped and the plan runs eagerly (``graphs_used=0`` in the notes)."""

    def __init__(self, engine_file: str | Path, U: int, name: str = "trt"):
        if not HAVE_TRT:
            raise RuntimeError("tensorrt is not importable")
        import torch  # pragma: no cover
        self.torch, self.name, self.U = torch, name, int(U)  # pragma: no cover
        rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))  # pragma: no cover
        self.engine = rt.deserialize_cuda_engine(Path(engine_file).read_bytes())  # pragma: no cover
        self.ctx = self.engine.create_execution_context()  # pragma: no cover
        self.trt_sync = True          # reference behaviour; the fast step turns it off (L-53)
        self._out: dict = {}          # L-53 (trt_sync off): persistent output buffer per S
        self._shape = None            # L-53 (trt_sync off): input shapes last set (and enqueued eagerly)

    def rollout(self, x_hist, a_hist, a_fut):  # pragma: no cover
        if not self.trt_sync:
            return self._rollout_nosync(x_hist, a_hist, a_fut)
        torch = self.torch
        ins = [t.to("cuda", torch.float32).contiguous() for t in (x_hist, a_hist, a_fut)]
        S = ins[0].shape[0]
        out = torch.empty(S, self.U, STATE_DIM, device="cuda", dtype=torch.float32)
        for n, t in zip(INPUT_NAMES, ins):
            self.ctx.set_input_shape(n, tuple(t.shape))
            self.ctx.set_tensor_address(n, int(t.data_ptr()))
        self.ctx.set_tensor_address(OUTPUT_NAME, int(out.data_ptr()))
        self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.current_stream().synchronize()
        self._shape = None            # shapes were set here: the no-sync path re-sets them
        return out.to(x_hist.dtype)

    def _rollout_nosync(self, x_hist, a_hist, a_fut):  # pragma: no cover
        """L-53 fast step (``trt_sync = False``): see the class docstring."""
        torch = self.torch
        ins = [t.to("cuda", torch.float32).contiguous() for t in (x_hist, a_hist, a_fut)]
        S = ins[0].shape[0]
        shape = tuple(tuple(t.shape) for t in ins)
        if torch.cuda.is_current_stream_capturing() and (shape != self._shape or S not in self._out):
            raise RuntimeError(f"TRTRollout: capture at shapes {shape} without an eager enqueue at them first")
        out = self._out.get(S)
        if out is None:
            out = self._out[S] = torch.empty(S, self.U, STATE_DIM, device="cuda", dtype=torch.float32)
        if shape != self._shape:
            for n, t in zip(INPUT_NAMES, ins):
                self.ctx.set_input_shape(n, tuple(t.shape))
            self._shape = shape
        for n, t in zip(INPUT_NAMES, ins):
            self.ctx.set_tensor_address(n, int(t.data_ptr()))
        self.ctx.set_tensor_address(OUTPUT_NAME, int(out.data_ptr()))
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("TensorRT execute_async_v3 failed")
        return out.to(x_hist.dtype, copy=True)

    def cost_per_rollout_step(self) -> dict:
        return {}
