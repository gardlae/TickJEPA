"""Batched quadrotor simulator (DESIGN §3.1). See :mod:`latmpc.sim.quad`."""

from latmpc.sim.quad import (DEFAULT_RANGES, NOMINAL_YAML, QuadParams, QuadSim, load_nominal)

__all__ = ["QuadParams", "QuadSim", "DEFAULT_RANGES", "NOMINAL_YAML", "load_nominal"]
