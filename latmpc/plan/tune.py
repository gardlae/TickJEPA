"""The Table I plant draw of the L-08d robust re-tune; ``configs/PREREG.md`` names ``tune.draw_plant``.

The tuning sweeps are :mod:`latmpc.plan.tune_sweep`; ``python3 -m latmpc.plan.tune`` still runs them.
"""

from __future__ import annotations

from latmpc.sim.quad import QuadSim, load_nominal
from latmpc.utils import derive_seed

STREAM_PLANT = 1


def draw_plant(seed: int, nom=None):
    """The Table I plant of mismatch seed ``seed`` (own RNG stream)."""
    nom = load_nominal() if nom is None else nom
    return QuadSim.randomize(nom, {}, 1, derive_seed(int(seed), STREAM_PLANT), inertia_triangle=True)[0]


if __name__ == "__main__":
    from latmpc.plan.tune_sweep import main
    raise SystemExit(main())
