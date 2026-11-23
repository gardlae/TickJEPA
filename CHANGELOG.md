# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0.dev0] - 2026-11-23 (draft 2, review copy)

### Added

- The pre-registration (`configs/PREREG.md`) with amendments A1 to A4 and A6, and the frozen pilot,
  sweep and escalation grids under `configs/prereg/`.
- Scoring code for the pre-registered bets (`latmpc/analysis/prereg.py`) and sealed predictions of
  a held-out device (`latmpc/analysis/sealed.py`, `sealed_any.py`, with the cap-aware hurdle variant).
- A numpy single-vehicle plant (`latmpc/sim/quad_np.py`) so that the LIVE plant keeps real time on
  slow CPUs; every LIVE row records its wall-to-simulated time ratio.
- The optional C++ MPPI core (`cpp/`) with fixed and anytime budgets for the nominal model.
- A Gerono figure-eight reference, a 30 Hz ViT-S perception neighbour for the Orin's GPU, the
  failure-aware crash rule (5 m, 60 degrees) and clock-state logging (`python3 -m latmpc.clocks`).

### Changed

- README: the study's findings (draft 2) and how to use the harness on your own device.
- Tests that need the project's run data (run log, traces, device runner, session scripts) skip outside the
  research repository, so `make test` passes in a fresh clone.
- CI: the mypy ratchet baseline is reset to the measured count (312 errors on `latmpc/`).

## [0.1.0.dev0] - 2026-11-14

### Added

- First snapshot of the harness (version 0.1.0.dev0): the quadrotor simulator, the
  reference generator and geometric controller, data generation, the JEPA model with its prober
  and the baselines, MPPI with fixed and anytime budgets, the LIVE / REPLAY / CONSTANT / QUANTILE
  clocks and the latency injector, ONNX and TensorRT export, timing and power tools, and the
  append-only run log.
- Packaging: `pyproject.toml`, a pinned CPU lock (`requirements-lock.txt`) and a `Makefile` with
  `make venv`, `make test` and `make smoke` (`tools/smoke.py`, an end-to-end CPU smoke test).
- Setup scripts for the Jetson Orin Nano and the Raspberry Pi 5, and the Orin timing-card and
  LIVE-check scripts.
- `README.md`, `CITATION.cff`, `CONTRIBUTING.md`, `THIRD_PARTY.md` and `docs/PROVENANCE.md`.
