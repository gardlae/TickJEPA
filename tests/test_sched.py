"""L-12: Table and Feedback budget policies (CPU, no model needed)."""

import random
import types
import unittest

from latmpc.plan import MPPIConfig, Feedback, Fixed, Table

CFG = MPPIConfig()


def info(lat):
    return types.SimpleNamespace(t_start=1.0, t_end=1.0 + lat, deadline_met=True)


class TestTable(unittest.TestCase):
    TAB = {"maxn": (1024, 20), "15w": (256, 12), "10w": (64, 8)}

    def test_picks_by_mode_string(self):
        for mode, (S, U) in self.TAB.items():
            b = Table(self.TAB, mode).budget(CFG)
            self.assertEqual((b.S, b.U, b.anytime), (S, U, False))

    def test_callable_mode_is_read_each_call(self):
        cur = ["maxn"]
        t = Table(self.TAB, lambda: cur[0])
        self.assertEqual(t.budget(CFG).S, 1024)
        cur[0] = "10w"
        self.assertEqual((t.budget(CFG).S, t.budget(CFG).U), (64, 8))
        t.set_mode("15w")
        self.assertEqual(t.budget(CFG).S, 256)

    def test_unknown_or_missing_mode_raises(self):
        with self.assertRaises(KeyError):
            Table(self.TAB, "5w").budget(CFG)
        with self.assertRaises(KeyError):
            Table(self.TAB).budget(CFG)
        with self.assertRaises(ValueError):
            Table({})
        with self.assertRaises(ValueError):
            Table({"a": (0, 5)}, "a")

    def test_observe_is_noop(self):
        t = Table(self.TAB, "maxn")
        t.observe(info(0.5))
        self.assertEqual(t.budget(CFG).S, 1024)


class TestFeedback(unittest.TestCase):
    def _run(self, fb, per_sample_s, n, jitter=0.0, seed=0):
        rng = random.Random(seed)
        Ss = []
        for _ in range(n):
            S = fb.budget(CFG).S
            Ss.append(S)
            fb.observe(info(S * per_sample_s * (1.0 + jitter * rng.random())))
        return Ss

    def test_converges_to_target_p95(self):
        target = 0.020
        fb = Feedback(target, window=20, S_min=8, S_max=4096, U=10, S0=4096)
        Ss = self._run(fb, 2e-5, 200)           # latency = 2e-5 * S; ideal S = 1000
        self.assertEqual(fb.budget(CFG).U, 10)
        tail = Ss[-20:]
        self.assertTrue(all(800 <= s <= 1250 for s in tail), tail)

    def test_converges_with_jitter_and_p95_lands_near_target(self):
        target = 0.020
        fb = Feedback(target, window=40, S_min=8, S_max=4096, U=10, S0=64)
        Ss = self._run(fb, 2e-5, 600, jitter=0.5, seed=3)
        # latency = 2e-5 * S * (1 + 0.5 u): p95 of the factor ~ 1.475 -> S ~ 1/1.475 of 1000
        tail = Ss[-100:]
        mean_S = sum(tail) / len(tail)
        self.assertTrue(500 <= mean_S <= 850, mean_S)

    def test_tracks_a_change_of_load(self):
        target = 0.010
        fb = Feedback(target, window=20, S_min=8, S_max=4096, U=10, S0=500)
        self._run(fb, 1e-5, 150)
        s_fast = fb.budget(CFG).S
        self._run(fb, 4e-5, 150)                # contention: 4x slower per sample
        s_slow = fb.budget(CFG).S
        self.assertGreater(s_fast, 3 * s_slow * 0.6)
        self.assertTrue(180 <= s_slow <= 320, s_slow)

    def test_clamps(self):
        hi = Feedback(0.020, window=10, S_min=32, S_max=200, U=5, S0=100)
        self._run(hi, 1e-9, 100)                # always far under the target -> grows to S_max
        self.assertEqual(hi.budget(CFG).S, 200)
        lo = Feedback(0.001, window=10, S_min=32, S_max=200, U=5, S0=100)
        self._run(lo, 1e-3, 100)                # hopeless -> stays at S_min
        self.assertEqual(lo.budget(CFG).S, 32)

    def test_step_is_bounded_and_waits_for_data(self):
        fb = Feedback(0.001, window=50, S_min=1, S_max=1000, U=5, S0=1000)
        for _ in range(4):
            fb.observe(info(10.0))
        self.assertEqual(fb.budget(CFG).S, 1000)   # fewer than 5 samples: no update yet
        fb.observe(info(10.0))
        self.assertEqual(fb.budget(CFG).S, 500)    # at most a factor 2 per update

    def test_uses_latency_s_attribute_when_present(self):
        fb = Feedback(0.010, window=10, S_min=1, S_max=1000, U=5, S0=1000)
        i = types.SimpleNamespace(t_start=0.0, t_end=0.0, latency_s=0.04)
        for _ in range(5):
            fb.observe(i)
        self.assertLess(fb.budget(CFG).S, 1000)

    def test_not_anytime_and_validation(self):
        self.assertFalse(Feedback(0.01).budget(CFG).anytime)
        with self.assertRaises(ValueError):
            Feedback(0.0)
        with self.assertRaises(ValueError):
            Feedback(0.01, S_min=10, S_max=5)

    def test_fixed_still_noop_observe(self):
        f = Fixed(10, 5)
        f.observe(info(1.0))
        self.assertEqual(f.budget(CFG).S, 10)


if __name__ == "__main__":
    unittest.main()
