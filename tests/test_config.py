"""L-01: config dataclasses, YAML round-trip and config hash."""

import dataclasses
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from latmpc.config import (BaseConfig, canonical_json, config_hash, from_dict, load_yaml,
                           save_yaml, to_dict)

ROOT = Path(__file__).resolve().parents[1]


@dataclasses.dataclass
class _Inner:
    sigma: tuple[float, ...] = (0.6, 0.15, 0.15, 0.05)
    chunk: int = 64


@dataclasses.dataclass
class _Cfg(BaseConfig):
    lr: float = 5e-3
    inner: _Inner = dataclasses.field(default_factory=_Inner)
    tags: list[str] = dataclasses.field(default_factory=lambda: ["a", "b"])
    note: str | None = None


class TestConfigHash(unittest.TestCase):
    def test_key_order_insensitive(self):
        a = {"seed": 1, "name": "x", "nested": {"b": 2, "a": [1, 2.5]}}
        b = {"nested": {"a": [1, 2.5], "b": 2}, "name": "x", "seed": 1}
        self.assertEqual(config_hash(a), config_hash(b))
        self.assertEqual(len(config_hash(a)), 12)

    def test_sensitive_to_values(self):
        base = _Cfg()
        self.assertNotEqual(config_hash(base), config_hash(dataclasses.replace(base, seed=1)))
        self.assertNotEqual(config_hash(base), config_hash(dataclasses.replace(base, lr=5e-3 + 1e-12)))

    def test_dataclass_equals_dict(self):
        cfg = _Cfg(name="t", seed=3)
        self.assertEqual(config_hash(cfg), config_hash(to_dict(cfg)))

    def test_known_value_and_factory_compat(self):
        # Pinned so an accidental change of canonicalisation is caught.
        cfg = {"name": "unnamed", "seed": 0}
        self.assertEqual(canonical_json(cfg), '{"name":"unnamed","seed":0}')
        self.assertEqual(config_hash(BaseConfig()), config_hash(cfg))
        import hashlib, json
        expected = hashlib.sha256(
            json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]
        self.assertEqual(config_hash(cfg), expected)  # same scheme as experiments/factory

    def test_stable_across_processes(self):
        cfg = _Cfg(name="proc", seed=7)
        code = (
            "import sys; sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2]);"
            "from test_config import _Cfg; from latmpc.config import config_hash;"
            "print(config_hash(_Cfg(name='proc', seed=7)))"
        )
        hashes = set()
        for hashseed in ("0", "12345"):
            env = dict(os.environ, PYTHONHASHSEED=hashseed)
            out = subprocess.run(
                [sys.executable, "-c", code, str(ROOT), str(ROOT / "tests")],
                capture_output=True, text=True, check=True, env=env, cwd=ROOT,
            ).stdout.strip()
            hashes.add(out)
        self.assertEqual(hashes, {config_hash(cfg)})

    def test_rejects_nan_and_objects(self):
        with self.assertRaises(ValueError):
            config_hash({"x": math.nan})
        with self.assertRaises(TypeError):
            config_hash({"x": object()})


class TestYaml(unittest.TestCase):
    def test_round_trip_preserves_types_and_hash(self):
        cfg = _Cfg(name="rt", seed=11, lr=1e-4, inner=_Inner(sigma=(1.0, 2.0), chunk=8),
                   tags=["z"], note="hello")
        with tempfile.TemporaryDirectory() as d:
            p = save_yaml(cfg, Path(d) / "sub" / "cfg.yaml")
            back = load_yaml(p, _Cfg)
        self.assertEqual(back, cfg)
        self.assertIsInstance(back.inner, _Inner)
        self.assertIsInstance(back.inner.sigma, tuple)
        self.assertEqual(config_hash(back), config_hash(cfg))

    def test_partial_yaml_uses_defaults_and_int_to_float(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text("seed: 5\nlr: 1\n")
            cfg = load_yaml(p, _Cfg)
        self.assertEqual(cfg.seed, 5)
        self.assertIsInstance(cfg.lr, float)
        self.assertEqual(cfg.inner, _Inner())

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            from_dict(_Cfg, {"seed": 1, "sedd": 2})
        with self.assertRaises(ValueError):
            from_dict(_Cfg, {"inner": {"chunk": 1, "chunck": 2}})


if __name__ == "__main__":
    unittest.main()
