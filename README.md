# TickJEPA

[![CI](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml/badge.svg)](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml)

**Will your computer fly a learned-model controller, or crash it? Find out before you fly.**

A drone controller that plans with a learned model has to finish a new plan many times a second. On
a small onboard computer the plans come back late, so the drone keeps flying a plan made for where
it was a moment ago. TickJEPA measures how late the plans are on your computer, inside the running
control loop, and replays exactly that timing in a simulator to tell you whether the controller
will hold the track.

![The same planner flying a 3 m/s figure-eight twice. With plans that take 10 ms the drone follows the track. With plans that take 60 ms the plan being flown gets up to 160 ms old and the drone crashes after 4.4 seconds.](docs/media/plan-age.gif)

*Simulation, produced by [`scripts/make_media.py`](scripts/make_media.py): same planner, same track,
only the planning time differs.*

## Main results

**1. Old plans crash the drone.** What matters is the age of the plan the drone is executing: the
time between replans plus the time a plan takes to arrive. With enough samples per plan (S ≥ 128),
no run on the 3 m/s or 2 m/s track crashed while the oldest plan stayed under 100 ms; at
150–160 ms most did, and from 180 ms all but one. This held with the learned model and with the
exact model, and with a different miss policy. Age orders the runs only approximately: replanning
every 100 ms with every plan on time already crashed 6 of 18 runs, so replanning less often does not
buy time. On a 7 m/s track the controller fails some runs even at zero latency, and latency adds
failures gradually.

![Share of runs that crashed against the age of the oldest plan the drone executed, exact model on the 3 m/s track. Replanning every 50 ms: none up to 80 ms, 6 percent at 100 ms, 89 percent at 160 ms and all at 180 ms. Replanning every 100 ms: 33 percent at 100 ms and 83 percent at 150 ms. Replanning every 150 ms: 61 percent at 150 ms.](docs/media/cliff.png)

**2. Replaying the latency recorded in the loop predicts crashes on a computer that has not flown.**
On a Jetson Orin Nano, a configuration with plans about seven deadlines late was predicted to crash
every run, and 30 of 30 did (a zero-latency simulation predicted 2 of 12). On the threshold, the
replay predicted 1 of 6 and 3 of 6 crashes where the flights gave 2 of 6 and 4 of 6; the trace's
average predicted 5 of 6 and 6 of 6.

**3. The trace has to come from the running loop.** A trace recorded on the bench, beside the same
vision network, ran about a fifth faster than the loop, put the board under the limit, and the
replay missed (6 of 6 crashed, 0 of 6 predicted).

What this does not claim: anything flew (the plant is simulated; the computers and their latency
are real), that the learned model beats a physics model (here it ties), or that 100 ms holds for
every controller. The full summary, including the pre-registered tests that failed, is in
[docs/RESULTS.md](docs/RESULTS.md).

## Test your own computer

Run these on the computer that will fly, under the clocks and other software it will fly with
(fix the clocks first: `sudo jetson_clocks` on a Jetson, the `performance` governor elsewhere).

```bash
make venv
scripts/run_device_point.sh --device-label mybox --models exact --skip-timing   # 12 short closed-loop episodes, timed for real
.venv/bin/python -m latmpc.timing.from_live --device mybox --model exact --S 256  # the latency the loop saw, as a trace CSV
```

Then replay that trace on any machine, here over six references and seeds:

```bash
for s in 0 1 2 3 4 5; do
  .venv/bin/python -m latmpc.runtime.loop --config configs/orin/live_exact.yaml --set clock.mode=REPLAY \
    --set clock.trace=<the trace CSV> --set device=cpu --set sim_cpus=null --set ctrl_cpus=null \
    --set policy.S=256 --set mppi.S=256 --set model_dt_sim=0.025 --set seed=$s --set ref_seed=$s
done | grep -o '"crashed": [a-z]*'
```

The share of replayed runs that crash is the prediction for your computer at that sample count;
repeat with other `--S` values to find the largest one that stays safe. Work in a git clone (not a
zip download): every run records its commit, and only runs from an unmodified checkout are used.
`make cliff` measures, in simulation, the plan age where crashes start for this controller (180
short episodes, about 10 minutes). Setting up a Jetson Orin Nano or a Raspberry Pi 5: [docs/HARDWARE.md](docs/HARDWARE.md).

**Bring your own model.** Any object with `name`, `rollout(x_hist, a_hist, a_fut)` and
`cost_per_rollout_step()` satisfies `latmpc.models.api.DynamicsModel` and plans inside the MPPI
planner under every clock; [examples/](examples/README.md) has a from-scratch one.

## Quickstart

Needs Python 3.12 or 3.13 and `make`; `make venv` finds `python3.13` or `python3.12` by itself.
The CPU install takes about 1.2 GB. From the repository root:

```bash
make venv
make test
make smoke
.venv/bin/python -m latmpc.runtime.loop --config configs/episode_smoke.yaml --log-dir runs/quickstart
```

- `make venv` creates `.venv/` with the pinned lock (`requirements-lock.txt`), CPU torch from the
  PyTorch CPU index, and the package in editable mode. If that index cannot be reached it falls back
  to PyPI, whose Linux torch also downloads the CUDA libraries (about 2.4 GB more).
- `make test` runs the unit tests in a few minutes. Tests that need a GPU, a Jetson or the trained
  weights (not shipped yet) skip themselves.
- `make smoke` runs the whole pipeline once on a tiny problem in a temporary folder: data, training,
  evaluation, three closed-loop episodes and one timing cell, in under 10 minutes on 2 CPUs.
- The last command flies one 2-second episode under a bursty synthetic latency trace and prints its
  metrics as JSON. Change it with `--set`, for example `--set clock.mode=CONSTANT` or
  `--set policy.S=128`.

<details>
<summary>Other commands</summary>

| Command | What it does |
|---|---|
| `python -m latmpc.data.gen --config configs/data_smoke.yaml --manifest <csv>` | generate a training set (HDF5) |
| `python -m latmpc.train --config configs/train_smoke.yaml --data <h5> --manifest <csv>` | train a model |
| `python -m latmpc.eval --ckpt <pt> --data <h5> --manifest <csv>` | open-loop multi-step error |
| `python -m latmpc.runtime.loop --config <yaml>` | one closed-loop episode |
| `python -m latmpc.timing.cli --backend torch-cpu --manifest <csv>` | a timing grid over samples and horizon, on the bench |
| `python -m latmpc.timing.from_live --help` | an in-loop trace from flown episodes |
| `python -m latmpc.timing.doctor --inventory` | a read-only report of the machine's hardware and software |

Runs append to `manifest.csv` at the repository root (header only in a fresh clone) unless you
pass `--manifest`.

</details>

<details>
<summary>What is in the harness</summary>

- a batched quadrotor simulator with parameter randomisation and smooth random and figure-eight
  references;
- the learned model (a JEPA encoder and GRU predictor with a physics-inspired prober) and
  baselines (a predictive GRU, nominal rigid-body physics, the exact simulator model);
- an MPPI planner with fixed and anytime compute budgets, in Python (torch) and as an optional C++
  core (`cpp/`);
- four planner clocks: **LIVE** (real latency, the plant in its own process), **REPLAY** (latencies
  replayed call for call from a trace), **CONSTANT** and **QUANTILE**, plus synthetic traces;
- timing tools for PyTorch, ONNX Runtime and TensorRT, with board power on a Jetson and on NVIDIA
  desktop GPUs;
- the analysis behind the paper, and a run log (`manifest.csv`) that ties every run to its config
  hash, seed and git commit.

</details>

## Repository layout

| Path | Contents |
|---|---|
| `latmpc/` | the package: simulator, models, planner, runtime loop and clocks, timing, analysis |
| `configs/` | YAML configs; `configs/PREREG.md` and `configs/prereg/` are the paper's pre-registration and frozen grids |
| `scripts/` | device setup and measurement scripts, the smoke test, the plan-age analysis, the figures |
| `examples/` | the harness without our model, and a sample Jetson Orin Nano timing card |
| `docs/` | full results, hardware notes, provenance, third-party licences |
| `traces/synthetic/` | constant latency traces for the plan-age grids |
| `cpp/` | the optional C++ MPPI core |
| `tests/` | unit tests (`make test`) |

**Status:** research code, pre-release 0.4.0.dev0 (paper draft 3, 25 November 2026). The run log,
latency traces and trained weights behind the paper ship with the final version. Comments in the
code still cite internal work-package and decision labels (L-xx, D-0xx).

## Citation

```bibtex
@software{laeskogen2026tickjepa,
  author  = {Laeskogen, Gard},
  title   = {TickJEPA: a deadline harness for learned-model MPC on edge devices},
  year    = {2026},
  version = {0.4.0.dev0},
  note    = {Accompanying paper in preparation: TickJEPA: Does Deadline Behaviour
             Predict Learned-Model Control Accuracy Across Compute Devices?}
}
```

Gard Laeskogen, NTNU; work done while a visiting student at UC Berkeley. `CITATION.cff` has the
same entry.

## Licence

MIT (`LICENSE`): use it, change it, ship it. Dependencies keep their own licences
([docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)). Contributions: `CONTRIBUTING.md`. Changes: `CHANGELOG.md`.
