"""L-13: the frozen PREREG configs (configs/prereg/*.yaml) against configs/PREREG.md.

* every frozen YAML is listed in PREREG.md's hash table and every listed file exists;
* each file's config hash (``latmpc.config.config_hash`` of the parsed YAML, the value a sweep row
  carries as ``sweep_grid=``) and its file sha256 match the table;
* every grid loads (``latmpc.sweep.load_grid``: all trace files exist), has the job count of the
  table, uses the frozen base, and every pilot grid's keys are a subset of its sweep grid's keys;
* a 1-episode smoke per grid runs on this host's CPU (``LATMPC_SLOW=1`` only; about 1-2 min).
* amendment A1 (L-13b): the L3 randomised-plant grids set ``plant: {randomise: table1}``, cross
  {jepa_p2, nominal, exact} with GP refs only (the delay guard), and copy the device axis of the frozen
  pilot of the same unit; their smoke rows carry the plant notes.
* amendment A4 (L-27): the ``esc_*`` grids are listed in PREREG.md section 10 (A4)'s hash table
  (read beside PREREG.md's, same row format, never twice); ``tests/test_escalation.py`` checks their content.

The smoke overrides only what a CPU-only host cannot run: ``device=cpu``, no CPU pinning, no CUDA
graphs, a TensorRT model replaced by the same checkpoint on torch, ``T_s = 0.2`` s. The episode row
goes to a temporary manifest, never to manifest.csv.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import tempfile
import unittest
from pathlib import Path

import yaml
from tests._release import needs, needs_run_log  # noqa: E402

LM = Path(__file__).resolve().parents[1]
PREREG = LM / "configs" / "PREREG.md"
DRAFTS = sorted((LM / "configs").glob("PREREG-A*-draft.md"))   # L-27: an amendment draft carries its own hash table until it
                                                               # moves into PREREG.md section 10 (A4, A6, A7 did; none open)
FROZEN = LM / "configs" / "prereg"
BASE = FROZEN / "base_episode.yaml"
ROW_RE = re.compile(r"^\| `configs/prereg/([A-Za-z0-9_.-]+\.yaml)` \| `([0-9a-f]{12})` \| `([0-9a-f]{64})` \| (\d+|—) \|")
SLOW = os.environ.get("LATMPC_SLOW") == "1"
SMOKE_T_S = 0.2


def hash_table() -> dict:
    out = {}
    lines = [ln for doc in (PREREG, *DRAFTS) for ln in doc.read_text(encoding="utf-8").splitlines()]
    for line in lines:
        m = ROW_RE.match(line)
        if m:
            name, ch, sha, n = m.groups()
            if name in out:
                raise AssertionError(f"{name} listed twice in PREREG.md")
            out[name] = (ch, sha, None if n == "—" else int(n))
    return out


def grid_files() -> list[Path]:
    return sorted(p for p in FROZEN.glob("*.yaml") if "axes" in (yaml.safe_load(p.read_text()) or {}))


def smoke_job(grid):
    """First job (key order) whose model is a JEPA, else the first job; never a ``vit30`` cell (A4: a LIVE vit30
    cell needs its neighbour, which only ``latmpc.sweep.run_job`` starts; v1 grids have none)."""
    jobs = [j for j in grid.jobs if 'contention="vit30"' not in j.overrides]
    for j in jobs:
        if any(o.startswith("model=") and '"jepa"' in o for o in j.overrides):
            return j
    return jobs[0]


def smoke_overrides(job) -> list[str]:
    ov = ["device=\"cpu\"", "sim_cpus=null", "ctrl_cpus=null", "mppi.use_cuda_graphs=false", f"T_s={SMOKE_T_S}"]
    model = None
    for o in job.overrides:
        if o.startswith("model="):
            model = json.loads(o[len("model="):])
    if model and model.get("backend") == "tensorrt":
        ov.append("model=" + json.dumps({"kind": model["kind"], "ckpt": model["ckpt"]}))
    return ov


class TestPreregTable(unittest.TestCase):
    def test_every_frozen_file_is_listed(self):
        on_disk = {p.name for p in FROZEN.glob("*.yaml")}
        self.assertTrue(on_disk, "no frozen configs")
        self.assertEqual(set(hash_table()), on_disk)

    def test_hashes_match(self):
        from latmpc.config import config_hash
        for name, (ch, sha, _) in hash_table().items():
            p = FROZEN / name
            with self.subTest(file=name):
                self.assertEqual(config_hash(yaml.safe_load(p.read_text())), ch)
                self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), sha)

    def test_base_rules(self):
        b = yaml.safe_load(BASE.read_text())
        self.assertEqual(b["warm_start"], "hover")
        self.assertEqual(b["deadline_s"], 0.01)
        self.assertEqual(b["replan_ticks"], 5)
        self.assertNotIn("kernels", b)             # calibrated references (L-47)
        self.assertIn("prereg=v1", b["notes"])


@needs("traces", "results/devpoint")
class TestPreregGrids(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from latmpc.sweep import load_grid
        cls.table = hash_table()
        cls.grids = {p.name: load_grid(p) for p in grid_files()}

    def test_grids_load_with_listed_counts(self):
        self.assertGreaterEqual(len(self.grids), 10)
        for name, g in self.grids.items():
            with self.subTest(grid=name):
                ch, _, n = self.table[name]
                self.assertEqual(g.hash, ch)
                self.assertEqual(len(g.jobs), n)
                self.assertEqual(g.base.resolve(), BASE.resolve())
                self.assertEqual(g.name, Path(name).stem)

    def test_pilot_keys_are_sweep_keys(self):
        from latmpc.analysis.sealed_any import A6_GRID_JOBS     # A6: the laptop pilots have no sweep grid
        pairs = [(n, n.replace("pilot_", "sweep_")) for n in self.grids
                 if n.startswith("pilot_") and Path(n).stem not in A6_GRID_JOBS]
        self.assertEqual(len(pairs), 6)            # 4 v1 pilots + 2 A1 (L3) pilots
        for pilot, sweep in pairs:
            with self.subTest(pilot=pilot):
                pk = {j.key for j in self.grids[pilot].jobs}
                sk = {j.key for j in self.grids[sweep].jobs}
                self.assertTrue(pk < sk, f"{pilot} keys not a strict subset of {sweep}")

    def test_cpu_units_pin_controller(self):
        """Note (c): every LIVE unit pins its controller; OMP_NUM_THREADS = len(ctrl_cpus) is set by the runner."""
        for name, g in self.grids.items():
            for j in g.jobs:
                if not j.live:
                    continue
                ctrl = [o for o in j.overrides if o.startswith("ctrl_cpus=")]
                self.assertTrue(ctrl and json.loads(ctrl[-1].split("=", 1)[1]), f"{name}: LIVE job without ctrl_cpus")

    def test_l3_grids(self):
        """A1 (L-13b): plant key, models, GP refs only (delay guard), device axis as the v1 pilot of the unit."""
        l3 = {n: g for n, g in self.grids.items()
              if "_l3_" in n and not n.startswith(("esc_", "esc2_"))}   # A4, A5: own tests (test_escalation.py)
        self.assertEqual(set(l3), {"pilot_l3_cloud_live.yaml", "sweep_l3_cloud_live.yaml",
                                   "pilot_l3_orin_gpu.yaml", "sweep_l3_orin_gpu.yaml"})
        for name in l3:
            raw = yaml.safe_load((FROZEN / name).read_text())
            v1 = yaml.safe_load((FROZEN / ("pilot_" + name.split("_l3_")[1])).read_text())
            with self.subTest(grid=name):
                self.assertEqual(raw["set"], {"plant": {"randomise": "table1"}})
                self.assertEqual([e["id"] for e in raw["axes"]["model"]], ["jepa_p2", "nominal", "exact"])
                self.assertEqual(raw["axes"]["model"][0]["set"]["model"]["ckpt"], "weights/ckpt/g1long-jepa_p2-s0.pt")
                self.assertEqual(raw["axes"]["device"], v1["axes"]["device"])
                self.assertEqual(raw["axes"]["policy"], v1["axes"]["policy"])
                self.assertTrue(all(re.fullmatch(r"gp\d", e["id"]) for e in raw["axes"]["ref"]))
                self.assertEqual(raw["axes"]["seed"], [0, 1, 2])
        for name, g in self.grids.items():
            if "_l3_" not in name:
                self.assertNotIn("plant", yaml.safe_load((FROZEN / name).read_text()).get("set") or {})

    @unittest.skipUnless(SLOW, "1-episode smoke per grid (about 1-2 min); set LATMPC_SLOW=1")
    def test_one_episode_smoke_per_grid(self):
        from latmpc.runtime.loop import run_from_config
        from latmpc.sweep import episode_overrides
        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "manifest.csv"
            for name, g in sorted(self.grids.items()):
                with self.subTest(grid=name):
                    j = smoke_job(g)
                    ov = episode_overrides(g, j) + smoke_overrides(j)
                    res = run_from_config(g.base, man, Path(td) / "logs", overrides=ov)
                    self.assertIsNotNone(res.manifest_row)
                    notes = res.manifest_row["notes"]
                    self.assertIn(f"sweep_key={j.key}", notes)
                    self.assertIn(f"sweep_grid={g.hash}", notes)
                    self.assertIn("prereg=v1", notes)
                    if "_l3_" in name:
                        self.assertIn("; plant=table1; plant_draw=", notes)
                        self.assertIn("a_ref_belief=mhat", notes)      # the smoke job is the JEPA one
                    else:
                        self.assertNotIn("plant=", notes)
            with open(man, newline="") as fh:
                self.assertEqual(len(list(csv.DictReader(fh))), len(self.grids))


if __name__ == "__main__":
    unittest.main()
