"""Build a DynamicsModel from a config block.

    build({"kind": "jepa", "ckpt": "runs/train/x.pt", "backend": "tensorrt", "precision": "fp16",
           "U": 20}, device="cuda")

Keys: ``kind`` exact | nominal | jepa | pred_gru; ``ckpt`` (jepa / pred_gru; ``exact`` and ``nominal``
need none); ``backend`` torch (default) | onnxruntime | tensorrt; ``precision`` fp32 | fp16 | int8
(tensorrt only; torch is fp32); ``U`` (required for onnxruntime / tensorrt: one file per horizon);
optional ``dt_sim`` (exact / nominal substep), ``work_dir`` (default ``runs/export``), ``calib``
(INT8 calibration prefix, see ``latmpc.export.calib``), ``providers`` (onnxruntime).

``build(..., plant_params=P)`` (the randomised-plant key of ``run_from_config``): ``exact`` is built
with ``P`` (the flown plant's QuadParams: the oracle) instead of the nominal platform. Every other kind
ignores it (``nominal`` keeps the nominal parameters by definition). Default None: unchanged.

* ``jepa`` / ``pred_gru`` WITHOUT ``ckpt`` give UNTRAINED weights and warn loudly: good for timing
  (latency does not depend on weight values), meaningless for tracking error.
* onnxruntime / tensorrt export the ONNX file and build the engine through :mod:`latmpc.export`
  (``export_rollout``, ``build_engine``) when missing. File names carry the checkpoint's content
  hash, so a new checkpoint never reuses a stale export. The engine's S profile is 64..1024.
* The returned runner moves its output to the input's device, so it plugs into ``MPPI`` on any device.
[assume] the tensorrt path is untested off-device (VERIFY on the Orin).
"""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

KINDS = ("exact", "nominal", "jepa", "pred_gru")
BACKENDS = ("torch", "onnxruntime", "tensorrt")


class _OnDevice:
    """Wrap an ORT/TRT runner so ``rollout`` returns on the device of ``x_hist``."""

    def __init__(self, inner, name: str, action_bounds=None):
        self.inner, self.name = inner, name
        self.providers = list(getattr(inner, "providers", []) or [])
        # the exported model's thrust bounds, so MPPI clamps samples as it does for the torch model (review finding:
        # the wrapper used to drop them, and ORT/TRT planning ran unclamped)
        self.action_bounds = action_bounds

    def rollout(self, x_hist, a_hist, a_fut):
        return self.inner.rollout(x_hist, a_hist, a_fut).to(x_hist.device)

    def cost_per_rollout_step(self) -> dict:
        return self.inner.cost_per_rollout_step()


def _torch_model(kind: str, ckpt, device, dt_sim, plant_params=None):
    import torch
    if kind in ("exact", "nominal"):
        kw = {} if dt_sim is None else {"dt_sim": float(dt_sim)}
        if kind == "exact":
            from latmpc.plan.mppi import ExactQuadModel
            from latmpc.sim import load_nominal
            params = load_nominal() if plant_params is None else plant_params
            return ExactQuadModel(params, device=device, **kw)
        from latmpc.models.baselines import NominalPhysics
        return NominalPhysics(device=device, **kw)
    if ckpt:
        from latmpc.train import load_model
        m = load_model(ckpt, device)
        want = "jepa" if kind == "jepa" else "pred"
        got = getattr(m, "name", "")
        if not str(got).startswith(want):
            raise ValueError(f"checkpoint {ckpt} holds model {got!r}, config asks for {kind!r}")
        return m
    msg = (f"model.kind={kind} without ckpt: UNTRAINED random weights. Fine for timing; results "
           "about tracking or accuracy are meaningless.")
    warnings.warn(msg, stacklevel=3)
    print("*** WARNING: " + msg)
    if kind == "jepa":
        from latmpc.models import JEPAModel
        m = JEPAModel()
        m.jepa.to(device)
        m.prober.to(device)
        return m
    from latmpc.models.baselines import PredictiveGRU
    return PredictiveGRU().to(device).eval()


def _file_tag(ckpt) -> str:
    if not ckpt:
        return ""
    h = hashlib.sha256(Path(ckpt).read_bytes()).hexdigest()[:8]
    return f"-{Path(ckpt).stem}-{h}"


def build(cfg_model: dict | None, device="cpu", *, plant_params=None):
    """Config block -> DynamicsModel (see the module docstring; ``plant_params``: randomised plant, ``exact`` only)."""
    c = dict(cfg_model or {"kind": "exact"})
    kind = c.get("kind", "exact")
    backend = c.get("backend", "torch")
    precision = c.get("precision", "fp32")
    if kind not in KINDS:
        raise ValueError(f"model.kind must be one of {KINDS}, got {kind!r}")
    if backend not in BACKENDS:
        raise ValueError(f"model.backend must be one of {BACKENDS}, got {backend!r}")
    if precision not in ("fp32", "fp16", "int8"):
        raise ValueError(f"bad precision {precision!r}")
    ckpt = c.get("ckpt")
    if ckpt and not Path(ckpt).exists() and str(ckpt) != "nominal":
        raise FileNotFoundError(f"model.ckpt {ckpt} not found")
    on_cpu_dev = "cpu" if backend != "torch" else device    # export on CPU, run elsewhere
    model = _torch_model(kind, ckpt, on_cpu_dev, c.get("dt_sim"), plant_params)
    if backend == "torch":
        if precision != "fp32":
            raise ValueError("torch backend is fp32 here; use tensorrt for fp16/int8")
        return model
    if kind in ("exact", "nominal"):
        raise ValueError("onnxruntime/tensorrt export the learned models (jepa, pred_gru) only")
    if "U" not in c:
        raise ValueError(f"model.U is required for backend {backend} (one export per horizon)")
    U = int(c["U"])
    from latmpc.export.onnx_export import export_rollout, onnx_path
    work = Path(c.get("work_dir", "runs/export"))
    name = f"{model.name}{_file_tag(ckpt)}"
    onnx = onnx_path(work, name, U)
    if not onnx.exists():
        onnx = export_rollout(model, U, work, name=name)
    if backend == "onnxruntime":
        from latmpc.export.onnx_export import OrtRollout
        prov = c.get("providers") or ["CPUExecutionProvider"]
        return _OnDevice(OrtRollout(onnx, U, providers=prov, name=f"{name}-ort"), f"{name}-ort",
                         getattr(model, "action_bounds", None))
    from latmpc.export.trt import TRTRollout, build_engine, engine_path
    calib = c.get("calib")
    if precision == "int8" and not calib:
        raise ValueError("int8 needs model.calib (prefix from `python3 -m latmpc.export.calib`)")
    eng = engine_path(onnx, precision, calib=calib)
    if not eng.exists():
        eng = build_engine(onnx, precision, eng, U=U, calib_prefix=calib)
    return _OnDevice(TRTRollout(eng, U, name=f"{name}-trt-{precision}"), f"{name}-trt-{precision}",
                     getattr(model, "action_bounds", None))
