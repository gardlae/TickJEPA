"""latmpc.clocks: the host's clock state from a fake sysfs (D-053). Values as read on the Orin Nano, 2026-11-15."""

import tempfile
import unittest
from pathlib import Path

from latmpc.clocks import format_state, main, read_state


def _fake(root: Path, cpus: dict, gpu: dict | None = None) -> Path:
    for name, (gov, lo, hi) in cpus.items():
        d = root / "sys/devices/system/cpu/cpufreq" / name
        d.mkdir(parents=True)
        (d / "scaling_governor").write_text(gov + "\n")
        (d / "scaling_min_freq").write_text(f"{lo}\n")
        (d / "scaling_max_freq").write_text(f"{hi}\n")
    if gpu is not None:
        d = root / "sys/class/devfreq/17000000.gpu"
        d.mkdir(parents=True)
        (d / "governor").write_text(gpu["governor"] + "\n")
        (d / "min_freq").write_text(f"{gpu['min']}\n")
        (d / "max_freq").write_text(f"{gpu['max']}\n")
    return root


ORIN_CPU_DEFAULT = {"policy0": ("schedutil", 729600, 1728000), "policy4": ("schedutil", 729600, 1728000)}
ORIN_CPU_JC = {"policy0": ("schedutil", 1728000, 1728000), "policy4": ("schedutil", 1728000, 1728000)}
GPU_DEFAULT = {"governor": "nvhost_podgov", "min": 306000000, "max": 1020000000}
GPU_JC = {"governor": "nvhost_podgov", "min": 1020000000, "max": 1020000000}


class TestClocks(unittest.TestCase):
    def state(self, cpus, gpu=None):
        with tempfile.TemporaryDirectory() as d:
            return read_state(_fake(Path(d), cpus, gpu))

    def test_orin_default_clocks_scale(self):
        s = self.state(ORIN_CPU_DEFAULT, GPU_DEFAULT)
        self.assertEqual((s["clocks"], s["clock_tag"]), ("scaling", ""))
        self.assertEqual(s["cpu_governors"], "schedutil")
        self.assertEqual(s["gpu_hz"], "17000000.gpu:306000000-1020000000")

    def test_orin_after_jetson_clocks_is_fixed(self):
        s = self.state(ORIN_CPU_JC, GPU_JC)
        self.assertEqual((s["clocks"], s["clock_tag"]), ("fixed", "jc"))

    def test_a_scaling_gpu_is_not_fixed(self):
        self.assertEqual(self.state(ORIN_CPU_JC, GPU_DEFAULT)["clocks"], "scaling")

    def test_one_scaling_cpu_policy_is_not_fixed(self):
        cpus = dict(ORIN_CPU_JC, policy4=("schedutil", 729600, 1728000))
        self.assertEqual(self.state(cpus, GPU_JC)["clocks"], "scaling")

    def test_a_policy_without_online_cpus_is_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            root = _fake(Path(d), {"policy0": ("schedutil", 1728000, 1728000)}, GPU_JC)
            (root / "sys/devices/system/cpu/cpufreq/policy4").mkdir()          # offline cluster: nothing readable
            empty = root / "sys/devices/system/cpu/cpufreq/policy6"
            empty.mkdir()
            (empty / "affected_cpus").write_text("\n")                          # no online CPU
            (empty / "scaling_governor").write_text("schedutil\n")
            s = read_state(root)
        self.assertEqual((s["clocks"], s["cpu_khz"]), ("fixed", "policy0:1728000-1728000"))

    def test_pi_performance_governor_is_fixed(self):
        s = self.state({"policy0": ("performance", 1500000, 2400000)})
        self.assertEqual((s["clocks"], s["clock_tag"], s["gpu"]), ("fixed", "perf", "not-read"))

    def test_pi_ondemand_scales(self):
        self.assertEqual(self.state({"policy0": ("ondemand", 1500000, 2400000)})["clocks"], "scaling")

    def test_no_cpufreq_is_unknown(self):
        with tempfile.TemporaryDirectory() as d:
            s = read_state(d)
        self.assertEqual((s["clocks"], s["clock_tag"]), ("unknown", ""))

    def test_cli_prints_key_value_lines(self):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            _fake(Path(d), ORIN_CPU_JC, GPU_JC)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(main(["--root", d]), 0)
        lines = dict(line.split("=", 1) for line in buf.getvalue().splitlines())
        self.assertEqual(lines["clocks"], "fixed")
        self.assertEqual(lines["clock_tag"], "jc")
        self.assertEqual(format_state({"a": 1}), "a=1")


if __name__ == "__main__":
    unittest.main()
