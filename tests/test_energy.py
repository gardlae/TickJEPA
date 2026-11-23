"""L-16b: energy Pareto fronts on synthetic rows with a known front."""

import sys
import unittest
from pathlib import Path

from latmpc.analysis import energy as en
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling test helpers
from test_ranking import row


class TestPareto(unittest.TestCase):
    def test_known_front(self):
        x = [1.0, 2.0, 3.0, 2.5, 4.0, 1.0]
        y = [5.0, 3.0, 1.0, 3.5, 1.0, 6.0]
        # (2.5, 3.5) dominated by (2, 3); (4, 1) by (3, 1); (1, 6) by (1, 5)
        self.assertEqual(en.pareto_front(x, y), [0, 1, 2])

    def test_duplicates_and_empty(self):
        self.assertEqual(en.pareto_front([1, 1], [2, 2]), [0, 1])
        self.assertEqual(en.pareto_front([], []), [])


class TestAnalyse(unittest.TestCase):
    def test_front_per_device_and_normalised(self):
        pts = {"orin": [(100, 2.0, 1.0), (200, 4.0, 0.6), (400, 8.0, 0.5), (300, 9.0, 0.7)],
               "gpu": [(100, 20.0, 0.9), (800, 160.0, 0.3)]}
        rows = []
        for dev, P in pts.items():
            for i, (B, J, y) in enumerate(P):
                for s in range(2):
                    rows.append(row(f"{dev}-{i}-{s}", clock="LIVE", S=B // 10, seed=s, rmse=y,
                                    device=dev, B=B, j_per_s=repr(J)))
        rows.append(row("nojps", clock="LIVE", S=1, seed=0, rmse=0.1, device="orin", B=10))
        rep = en.analyse(rows)
        self.assertEqual(rep["n_points"], 6)
        self.assertEqual([s["reason"] for s in rep["skipped_rows"]], ["missing j_per_s"])
        o = rep["devices"]["orin"]
        front = [(o["points"][i]["B"], o["points"][i]["j_per_s"]) for i in o["front"]]
        self.assertEqual(front, [(100, 2.0), (200, 4.0), (400, 8.0)])   # (300, 9, 0.7) dominated
        self.assertAlmostEqual(o["j_per_B_median"], 0.02)
        self.assertAlmostEqual(rep["devices"]["gpu"]["j_per_B_median"], 0.2)
        self.assertEqual(o["points"][o["front"][0]]["n_seeds"], 2)
        # B-normalised: orin's first three all at 0.02 J/s/B -> only the best rmse survives
        nf = [o["points"][i]["B"] for i in o["front_B_normalised"]]
        self.assertEqual(nf, [400])

    def test_no_energy_rows(self):
        rep = en.analyse([row("a", clock="LIVE", S=1, seed=0, rmse=1.0)])
        self.assertEqual(rep["n_points"], 0)
        self.assertIn("no episode rows with j_per_s", rep["notes"][0])
        self.assertIn("nothing to plot", en.to_markdown(rep))


if __name__ == "__main__":
    unittest.main()
