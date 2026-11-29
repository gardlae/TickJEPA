# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- README cut to a landing page (what it is, when to use it, the plan-age rule, quickstart, the four
  steps, results) that points to the project page; the details moved to `docs/GUIDE.md`. CHANGELOG
  and CONTRIBUTING moved to `docs/`, and `manifest.csv` is created on the first run.
- Simplified after a whole-repository review: the private research analysis (the paper's number
  and figure generators, device-session reports and gates, the MPPI tuning sweeps) and its tests
  no longer ship, with five configs nothing read (about 13k lines); duplicated crash, notes, seed,
  training-loop and ONNX-session code merged; dead planner policies, latency generators and the
  ONNX weighting graph removed. Numeric outputs, config hashes and the run log format are unchanged.

### Fixed

- `make cliff` fails when a sweep worker fails; `make test` also runs the `examples/` tests.
- The C++ core's build instructions use paths that exist in a clone.
- `examples/validate_timing_card.py` accepts the C++ and fused-engine file names and a leading
  `# cadence_s:` line.
- `python -m latmpc.timing.doctor` and `from_live` import without torch.
- The device scripts find the venvs `scripts/setup_orin.sh` and `scripts/setup_pi5.sh` make, and
  the setup scripts point at `scripts/run_device_point.sh`.
- `latmpc.data.gen` refuses an empty shard before writing a file.
- The config-hash pins and the ONNX export tests run in public CI.

## [0.5.0.dev0] - 2026-11-28 (draft 4, release candidate)

### Added

- The checkpoint every computer flies in the paper, `weights/ckpt/g1long-jepa_p2-s0.pt` (219 KB),
  so the learned-model cliff grids run without retraining. The README gives its training run and
  sha256.

### Changed

- Every checkpoint loader (`load_model`, `latmpc.eval`, the ONNX export, `--jepa-from`, the latent
  diagnostics) opens checkpoints with `torch.load(..., weights_only=True)`: tensors and plain data
  only, no code runs on load.
- README rewritten for developers using the harness as a tool: when to use it, the two cliffs and
  the plan-age rule, a four-step procedure for testing a computer, the paper's model, and how to
  reproduce the paper. Results and citation follow paper draft 4 (*TickJEPA: Two Cliffs Decide How
  a Computer Flies a Learned-Model Controller*).

- Licence: MIT instead of Apache-2.0, so the code is as easy to reuse as possible.
- Layout: the device scripts, the smoke test and the plan-age analysis are in `scripts/`; the
  sample timing card is in `examples/timing-card/`; the licences of the dependencies are in
  `docs/THIRD_PARTY.md`.
- README: shorter, problem first, with an animation of the plan-age crash and the cliff figure
  (`scripts/make_media.py`); the full findings moved to `docs/RESULTS.md` and the device setup to
  `docs/HARDWARE.md`.
- `make venv` finds `python3.13` or `python3.12` on its own; the device scripts use `.venv` when
  it exists.

### Removed

- Configs nothing in the release reads (unused training and device variants).

## [0.4.0.dev0] - 2026-11-25 (draft 3, review copy)

### Added

- In-loop trace capture: `python -m latmpc.timing.from_live` builds a REPLAY trace from the planner
  calls that flown LIVE episodes log, so a computer's latency is measured as the loop sees it.
- Amendment A7 (`configs/PREREG.md` section 10; a draft, `configs/PREREG-A7-draft.md`, until every
  flight was scored on 2026-11-27): replay predictions committed before the
  flights they predict, with their frozen grids, the per-cell and Brier scoring rule, and the
  robustness runs R1 to R5.
- Exploratory simulation grids for the two thresholds (`configs/exploratory/cliff_*.yaml`): the
  planner's sample threshold at zero latency, the lateness threshold under a constant latency, and
  the replan-period check at 100 and 150 ms replanning, the `hold` miss policy and the other two tracks,
  with the analysis scripts (`results/exploratory/sim-cliff/*.py` in the research repository).
- The replay-against-live scorer used by the paper (Fisher per cell, Brier skill, paired survivors).

### Changed

- README: the refined thesis (two thresholds; the trace from the loop; the three-number envelope
  as the pre-registered alternative that failed) and the four-step procedure for a new device.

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
- CI: the mypy ratchet baseline is reset to the measured count (317 errors on `latmpc/`).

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
