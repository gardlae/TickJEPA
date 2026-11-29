"""Analysis figures regenerate byte-identically from a synthetic manifest."""

import csv
import json
import tempfile
import sys
import unittest
from pathlib import Path
from unittest import mock

import matplotlib

from latmpc.analysis import figures as fg
from latmpc.manifest import COLUMNS
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling test helpers
from test_crossover import sweep
from test_ranking import clock_rows, row


def synthetic_manifest(path: Path):
    rows = clock_rows([0.5, 0.8, 1.1, 1.6], {"CONSTANT": [0.5, 1.1, 0.8, 1.6],
                                             "REPLAY": [0.6, 0.9, 1.2, 1.7]})
    rows += sweep(n_seeds=3, device="sweep-dev")   # own cells, not the clock rows
    rows += [row(f"en-{d}-{B}", clock="LIVE", S=B // 10, seed=0, rmse=1.0 / B ** 0.3,
                 device=d, B=B, j_per_s=repr(k * B)) for d, k in (("orin", 0.02), ("gpu", 0.2))
             for B in (100, 200, 400)]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


class TestFigures(unittest.TestCase):
    def test_byte_identical_regeneration(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            man = td / "manifest.csv"
            synthetic_manifest(man)
            before = man.read_bytes()
            a = fg.all_figures(man, td / "a")
            b = fg.all_figures(man, td / "b")
            names = sorted(p.name for p in a)
            self.assertEqual(names, sorted(f"{n}.{x}" for n in ("fig_clock_rank", "fig_crossover",
                                                                "fig_energy") for x in fg.FORMATS))
            for pa, pb in zip(a, b):
                self.assertGreater(pa.stat().st_size, 1000)
                self.assertEqual(pa.read_bytes(), pb.read_bytes(), pa.name)
            self.assertNotIn(b"CreationDate", (td / "a" / "fig_energy.pdf").read_bytes())
            self.assertEqual(man.read_bytes(), before)

    def test_cli_and_empty_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            man = td / "manifest.csv"
            with open(man, "w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n").writeheader()
            self.assertEqual(fg.main(["--manifest", str(man), "--out", str(td / "o"),
                                      "--formats", "png"]), 0)
            rep = json.loads((td / "o" / "figures.json").read_text())
            self.assertEqual(len(rep["files"]), 3)

    def _legend_below(self, outside: bool):
        """legend_below with OUTSIDE_LEGEND = outside: the entries fig.legend collects, inside the figure, over
        no axes, tick labels or axis labels."""
        with mock.patch.object(fg, "OUTSIDE_LEGEND", outside), matplotlib.rc_context(fg.RC):
            fig, axes = fg._new(2)
            for i, ax in enumerate(axes):
                ax.plot([1, 2, 3], [3, 1, 2], label=f"a long series label {i}")
                ax.set_xlabel("x")
            leg = fg.legend_below(fig, axes[-1], ncol=2, frameon=False)
            fig.canvas.draw()
        r = fig.canvas.get_renderer()
        box = leg.get_window_extent(r)
        self.assertEqual(leg in fig.legends, outside)
        self.assertEqual([t.get_text() for t in leg.get_texts()], ["a long series label 0", "a long series label 1"])
        self.assertTrue(0 <= box.x0 and 0 <= box.y0 and box.x1 <= fig.bbox.x1 and box.y1 <= fig.bbox.y1)
        for ax in axes:
            self.assertFalse(box.overlaps(ax.get_tightbbox(r, bbox_extra_artists=[])))

    def test_legend_below_before_matplotlib_3_7(self):
        """The fallback, an Axes legend right of ``ax`` (Ubuntu 22.04 on the Orin has matplotlib 3.5.1)."""
        self._legend_below(False)

    @unittest.skipUnless(fg.OUTSIDE_LEGEND, f"matplotlib {matplotlib.__version__}: loc='outside ...' is new in 3.7")
    def test_legend_below_outside(self):
        """matplotlib >= 3.7: the figure legend under the axes, loc="outside lower center"."""
        self._legend_below(True)


if __name__ == "__main__":
    unittest.main()
