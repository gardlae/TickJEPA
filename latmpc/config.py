"""Dataclass configs, YAML load/save and a stable config hash (DESIGN §2).

Work packages subclass :class:`BaseConfig` with their own fields. Nested
dataclass fields and tuple fields are restored from YAML using the field type
hints, so ``load_yaml(save_yaml(cfg))`` equals ``cfg`` and has the same hash.

The hash is sha256 over canonical JSON (sorted keys, compact separators,
tuples as lists, NaN/inf rejected), truncated to 12 hex characters. This is
the same canonicalisation as experiments/factory/manifest.py ``config_hash``,
so a plain dict hashes identically in both.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
import typing
from pathlib import Path
from typing import Any, Mapping, Type, TypeVar

import yaml

HASH_LEN = 12

T = TypeVar("T", bound="BaseConfig")


@dataclasses.dataclass
class BaseConfig:
    """Fields every entry point shares. Subclasses add their own."""

    name: str = "unnamed"
    seed: int = 0


def to_dict(cfg: Any) -> Any:
    """Plain, JSON/YAML-safe structure: dataclasses -> dicts, tuples -> lists.

    A config class may list field names in ``SERIALISE_OMIT_IF_FALSE`` (L-53): those keys are left out
    while their value is falsy, at any nesting depth (so in every hash and YAML that contains the class),
    and ``from_dict`` restores the default. Adding such a field keeps existing hashes and files unchanged."""
    if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
        omit = getattr(cfg, "SERIALISE_OMIT_IF_FALSE", ())
        return {f.name: to_dict(getattr(cfg, f.name)) for f in dataclasses.fields(cfg)
                if not (f.name in omit and not getattr(cfg, f.name))}
    if isinstance(cfg, Mapping):
        return {str(k): to_dict(v) for k, v in cfg.items()}
    if isinstance(cfg, (list, tuple)):
        return [to_dict(v) for v in cfg]
    if isinstance(cfg, Path):
        return str(cfg)
    if cfg is None or isinstance(cfg, (bool, int, float, str)):
        return cfg
    raise TypeError(f"Config value of type {type(cfg).__name__} is not serialisable: {cfg!r}")


def canonical_json(cfg: Any) -> str:
    """Canonical serialisation used for hashing (key order ignored). A config class may list
    field names in ``HASH_OMIT_IF_EMPTY``: those keys enter the hash only when non-empty, so adding
    an optional field later leaves the hashes of existing configs unchanged."""
    d = to_dict(cfg)
    omit = getattr(cfg, "HASH_OMIT_IF_EMPTY", ())
    if omit and isinstance(d, dict):
        d = {k: v for k, v in d.items() if k not in omit or v}
    return json.dumps(d, sort_keys=True, separators=(",", ":"), allow_nan=False)


def config_hash(cfg: Any) -> str:
    """Stable short hash of a dataclass config or plain mapping."""
    return hashlib.sha256(canonical_json(cfg).encode("utf-8")).hexdigest()[:HASH_LEN]


def _coerce(tp: Any, value: Any) -> Any:
    """Convert a YAML-loaded value back to the annotated field type."""
    if value is None:
        return None
    origin = typing.get_origin(tp)
    if origin in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return _coerce(args[0], value)
        return value
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return from_dict(tp, value)
    if tp is tuple or origin is tuple:
        args = typing.get_args(tp)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(args[0], v) for v in value)
        if args and len(args) == len(value):
            return tuple(_coerce(a, v) for a, v in zip(args, value))
        return tuple(value)
    if tp is list or origin is list:
        args = typing.get_args(tp)
        return [_coerce(args[0], v) for v in value] if args else list(value)
    if tp is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)
    return value


def from_dict(cls: Type[T], data: Mapping[str, Any]) -> T:
    """Build ``cls`` from a mapping; unknown keys raise (typos must not pass)."""
    if not isinstance(data, Mapping):
        raise TypeError(f"Expected a mapping for {cls.__name__}, got {type(data).__name__}")
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {unknown}")
    hints = typing.get_type_hints(cls)
    kwargs = {k: _coerce(hints.get(k, Any), v) for k, v in data.items()}
    return cls(**kwargs)


def save_yaml(cfg: Any, path: str | Path) -> Path:
    """Write the config as YAML (sorted keys). Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(to_dict(cfg), fh, sort_keys=True, default_flow_style=False)
    return path


def load_yaml(path: str | Path, cls: Type[T] = BaseConfig) -> T:  # type: ignore[assignment]
    """Read a YAML file into the dataclass ``cls``."""
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return from_dict(cls, data)
