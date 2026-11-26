# TickJEPA

[![CI](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml/badge.svg)](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml)

TickJEPA is a deadline harness for learned-model MPC. Run the planner on your computer, record the
latency of every plan inside the running loop, and replay that trace through the simulator with any
dynamics model behind one interface. It tells you which side of two thresholds your computer is on,
enough samples per plan and plans that are still young enough when the drone executes them, before
you fly. The plant is a simulated quadrotor; the planner is timed for real, against a 10 ms control
deadline, on a desktop CPU or GPU, an NVIDIA Jetson Orin Nano or a Raspberry Pi 5.

> **Status: research code, pre-release 0.4.0.dev0 (draft 3, 25 November 2026).** This is the code
> that flew the paper's pre-registered runs and the replay predictions. The run log, latency traces
> and scores behind the paper are not in this tree yet; they ship with the final version, together
> with the paper. Comments and docstrings still cite the project's internal work-package (`L-xx`),
> decision (`D-0xx`) and design-section labels; they will be rewritten in a later release and do not
> affect the code.

## The question

A controller that plans with a learned model has to finish each plan before the next control
deadline. On an edge device it often does not. How does the computer enter the closed-loop flight,
and what measurement on a new computer predicts its flights without flying it there?

## What the study found

The accompanying paper, *TickJEPA: Does Deadline Behaviour Predict Learned-Model Control Accuracy
Across Compute Devices?* (draft 3), pre-registered its tests in [`configs/PREREG.md`](configs/PREREG.md)
and ran them software-in-the-loop on real computers: the GPU and CPU of a Jetson Orin Nano, a
Raspberry Pi 5, one thread of a shared cloud x86 server, a laptop's GPU and CPU and a desktop GPU.

- **Compute enters through two thresholds, not a smooth trade-off.** With every plan on time, the
  planner crashes below a sample count of its own (jepa_p2 at S = 64 crashes about one run in six
  on the in-between track, none at S ≥ 128): that threshold is the planner's, and a computer reaches
  it only through an anytime budget. The other threshold is a **plan age**: the replan interval plus
  the planning latency the loop actually sees must stay under a limit the controller sets, about 100 ms
  here (no crash at any S ≥ 128 up to 90 ms, nearly every run from 150 ms), the same under the `hold`
  miss policy and on the slower 2 m/s track; on the 7 m/s track, at the edge of the controller's
  ability, the loss is graded rather than a step. At the default 20 Hz
  replanning a computer crosses it when a plan arrives later than one replan period, because the next
  plan then waits for the following boundary; replanning half as often does not move the limit out
  (crashes start at zero latency). Between the thresholds, surviving flights differ little.
- **A surface in three summary timing numbers does not transfer across computers.** The
  pre-registered envelope in (B, Λ, m), rollouts per deadline, tail latency over the control period
  and miss rate, failed every pre-registered test: in the pilot device identity explained a partial
  R² of 0.11 beyond the three numbers (kill line 0.10); a prediction sealed before the Raspberry Pi
  flew was too pessimistic (the Pi tracked about 25 % better); two sealed predictions of a laptop were
  too optimistic. The reason is the thresholds: a smooth surface through two steps tilts towards
  whichever board supplies the crashes and puts its knee at the deadline, where nothing happens.
- **Replaying the trace recorded inside the loop predicts the flights.** The simulator fed a
  computer's own latency trace through the REPLAY clock, with nothing fitted, predicted the crash
  fraction of never-flown configurations on the Orin Nano before they flew: past the threshold
  (eager torch at full power, plans about seven deadlines late) every run was predicted to crash and
  30 of 30 did, where a zero-latency simulation predicts 2 of 12, and the same on 30 new runs the same
  night with a below-threshold control (0 of 12); on the threshold (15 W beside a
  30 Hz vision network) the in-loop replay predicted 1 of 6 and 3 of 6 crashes at two budgets and the
  flights gave 2 of 6 and 4 of 6, where the trace's mean predicted 5 of 6 and 6 of 6. With six runs
  per cell the per-cell test does not reject the mean either; the replay fits better on the Brier
  score (skill 0.33 against −0.07). Below the threshold the replay also holds (a desktop GPU, 5 of 12
  crashes flown against 6 of 12 predicted at S = 64, none above), but so does zero latency.
- **The trace must come from the loop.** A trace recorded on the bench beside the same vision
  network ran about a fifth faster than the loop, placed the board under the limit, and the replay
  missed (6 of 6 crashed against 0 of 6 predicted). `python -m latmpc.timing.from_live` builds the
  trace from the planner calls that flown episodes log; that is the procedure.

What this does not claim: that the JEPA beats a physics model (here it ties physics with a mass
estimate and is the workload); that anything flew (the plant is simulated, the computers and their
latency are real); that timing predicts graded tracking error; or that the age limit is a constant
(one controller, horizon and model step; a planner that is not pipelined; one board on the threshold,
a Raspberry Pi 5 registered as the second).

- **What sets the crash cliff (exploratory, simulation only):** how old the plan the drone is
  executing gets, that is, the replan interval plus the planning latency. On the 3 m/s figure-eight
  no run crashed while the oldest plan stayed under 100 ms, most crashed at 150–160 ms and every run
  did from 180 ms. The same held with the learned model or the exact model, on a slower 2 m/s
  track, and with a miss policy that holds the last action. Replanning less often does not buy time:
  replanning every 100 ms with every plan on time already crashed some runs. At the default 20 Hz a
  computer crosses the limit when a plan arrives later than one replan period, because the next plan
  then waits for the following boundary. On a 7 m/s track the controller fails some runs even with
  zero latency, and latency adds failures gradually instead of at a threshold. `make cliff`
  reproduces the exact-model part without any learned weights.

Two findings concern the measurement itself. On the Jetson, the clock governors, not the network,
set the planner's closed-loop latency (`python3 -m latmpc.clocks` reads the clock state, and every
live run logs it). And the simulated plant can fall behind real time on a slow CPU: the live plant
steps in numpy (`latmpc/sim/quad_np.py`), and every live run logs its wall-to-simulated time ratio.

## What is in the harness

- a batched quadrotor simulator with parameter randomisation, smooth random references and a
  figure-eight reference;
- the learned model (JEPA encoder and GRU predictor with a physics-inspired prober that estimates
  the mass from recent thrust) and baselines (a predictive GRU, nominal rigid-body physics, the exact
  simulator model);
- an MPPI planner with fixed and anytime compute budgets, in Python (torch) and as a C++ core for
  the nominal model (`cpp/`, optional);
- four planner clocks: **LIVE** (real wall-clock latency, the plant in its own process),
  **REPLAY** (latencies replayed call for call from a recorded trace), **CONSTANT** (the trace
  mean) and **QUANTILE** (a trace quantile), plus a latency injector for synthetic traces;
- in-loop trace capture (`latmpc.timing.from_live`: the planner-call latencies of flown episodes as
  a trace the REPLAY clock reads), and timing tools for PyTorch, ONNX Runtime and TensorRT, with
  board power from `tegrastats` on a Jetson and NVML on desktop NVIDIA GPUs;
- the analysis used by the paper: the envelope fit and leave-one-device-out test
  (`latmpc/analysis/envelope.py`, `prereg.py`), sealed predictions of a held-out device
  (`sealed.py`, `sealed_any.py`), and the replay-against-live scorer;
- an append-only run log (`manifest.csv`) that ties every run to its config hash, seed and git commit.

## Use it on your own device

1. **Fly a short warm-up.** `./run_device_point.sh --device-label <name> --dry-run` prints the
   plan; without `--dry-run` it records plan-latency traces over S and U and 24 short LIVE episodes,
   into `traces/<name>/` and `manifest.csv`. Run it under the clocks and the other software your
   drone will fly with. Fix the clocks first (`sudo jetson_clocks` on a Jetson, the `performance`
   governor elsewhere); the script never calls `sudo` itself.
2. **Take the trace from the loop.** `python3 -m latmpc.timing.from_live --help` turns the planner
   calls your LIVE episodes logged into a trace CSV. A bench trace from `latmpc.timing.cli` works
   too, but it understates the latency the loop sees when the host idles between calls or shares the
   chip with other software.
3. **Replay it anywhere.** `python3 examples/harness_without_our_model.py --clock REPLAY --trace <csv>`
   flies the loop on a desktop under the recorded latencies of any device (see
   [`examples/README.md`](examples/README.md)); the crash fraction and survivor error per setting are
   the prediction.
4. **Bring your own model.** Any object with `name`, `rollout(x_hist, a_hist, a_fut)` and
   `cost_per_rollout_step()` satisfies `latmpc.models.api.DynamicsModel` and plans inside MPPI under
   every clock.
4. **Check the plan-age limit.** `make cliff` flies 180 short simulated episodes with the exact model
   under constant latencies and three replan periods, and prints the crash fraction by the age of the
   oldest plan executed (`results/exploratory/sim-cliff/plan_age.py`). Your computer is safe for this
   controller while its replan interval plus its 95th-percentile planning latency, measured in the
   running loop (step 1), stays below the age where crashes start.

## Quickstart (CPU)

Needs Python 3.12 or 3.13 and `make` (tested on 3.13 only). Disk: an estimated 2 GB with the CPU
build of torch (untested), and 5.5 GB measured when pip falls back to PyPI's CUDA build (see below). Run these from the repository root:

```bash
make venv
make test
make smoke
.venv/bin/python -m latmpc.runtime.loop --config configs/episode_smoke.yaml --log-dir runs/quickstart
```

- `make venv` creates `.venv/` and installs the pinned lock, `requirements-lock.txt`, and then the
  package itself in editable mode. It prefers the PyTorch CPU wheel index
  (`https://download.pytorch.org/whl/cpu`). If that index cannot be reached it falls back to PyPI,
  whose Linux x86_64 torch wheel also downloads the NVIDIA CUDA libraries (about 2.4 GB more). Both
  builds run the code on the CPU. Set `PYTHON=python3.12` to choose the interpreter, or
  `TORCH_INDEX=` to skip the CPU index.
- `make test` runs the unit tests (`python -m unittest discover -s tests`, a few minutes on CPU).
  Tests that need a GPU, TensorRT or a Jetson skip themselves. Tests that need the trained
  weights (not shipped in this tree) skip with the missing path.
- `make smoke` runs the whole pipeline once on a tiny problem in a temporary directory: data
  generation, JEPA training, open-loop evaluation, three closed-loop episodes (exact, nominal and
  the trained JEPA model) and one timing cell. It should take well under 10 minutes on 2 CPUs.
  It never writes to the tracked `manifest.csv`.
- The last command runs one 2-second closed-loop episode with the exact model under a replayed,
  bursty synthetic latency trace. It prints the episode's metrics as JSON and writes the per-tick
  log to `runs/quickstart/`. Change the config with `--set`, for example
  `--set clock.mode=CONSTANT` or `--set policy.S=128`; add `--manifest <csv>` to log the run.

Other entry points, all with `--help`:

| Command | What it does |
|---|---|
| `python -m latmpc.data.gen --config configs/data_smoke.yaml --manifest <csv>` | generate a training set (HDF5) |
| `python -m latmpc.train --config configs/train_smoke.yaml --data <h5> --manifest <csv>` | train a model |
| `python -m latmpc.eval --ckpt <pt> --data <h5> --manifest <csv>` | open-loop multi-step error |
| `python -m latmpc.runtime.loop --config <yaml>` | one closed-loop episode |
| `python -m latmpc.timing.cli --backend torch-cpu --manifest <csv>` | a timing grid over (S, U) on the bench |
| `python -m latmpc.timing.from_live --help` | an in-loop trace from flown episodes' planner calls |
| `python -m latmpc.timing.doctor --inventory` | a read-only report of the machine's hardware and software |

The data, train, eval and timing commands append to `manifest.csv` at the repository root unless
you pass `--manifest`; use a scratch file for trials.

## Hardware notes

The CPU path above needs no special hardware. For the edge devices, use the setup scripts
instead of the lock; each one accepts `--dry-run` (print the plan, change nothing), `--check`
(report versions only) and `--no-tests`. Neither script changes the power mode or the fan.

**NVIDIA Jetson Orin Nano (`setup_orin.sh`).**
- Target: JetPack 6.2.x (L4T 36.4.3 or later, CUDA 12.6, TensorRT 10.3, cuDNN 9.3). The script
  checks `/etc/nv_tegra_release` and warns on anything else.
- torch 2.8.0 from the Jetson AI Lab index for JetPack 6 / CUDA 12.6, not from PyPI; numpy is
  kept below 2 for the Jetson wheels and the system TensorRT bindings. Override with
  `TORCH_WHEEL_URL`, `TORCH_INDEX_URL` or `TORCH_SPEC`.
- The venv uses `--system-site-packages`, because TensorRT's Python bindings come with JetPack.
  TensorRT is never redistributed here.
- It installs cuSPARSELt into `/usr/local/cuda` if missing (this step uses `sudo`), and
  onnxruntime-gpu where a Jetson wheel is available, else the CPU onnxruntime.
- The torch wheel's CUDA linear algebra needs cuSOLVER 11.7, and JetPack 6.2.3 ships 11.6. When the
  board's own cuSOLVER is too old, the script downloads NVIDIA's cuSOLVER 11.7.1.2 (CUDA 12.6.3
  redistributable, checksum-checked) into the venv only, and loads it before torch. It is not
  redistributed here.
- Power modes: on the Orin Nano, `nvpmodel` mode 2 is MAXN SUPER (needs the Super flash
  configuration). The script only lists the modes; `run_timing_card.sh` and `run_live_check.sh`
  switch them, and restore the original mode on exit. The clock governors, not the power mode
  alone, set the planner's latency: lock them with `jetson_clocks` and log the state.
- `run_timing_card.sh` records the timing card (per power mode: idle baseline, PyTorch CUDA and
  TensorRT timing, board power from `tegrastats`); `run_live_check.sh` runs the 100 Hz closed loop
  LIVE with the exact model. Both are resumable and take `--dry-run`.

**Raspberry Pi 5 (`setup_pi5.sh`).**
- 64-bit Raspberry Pi OS, CPU only. torch (CPU) and onnxruntime come from PyPI as aarch64 wheels;
  if `import torch` fails the script retries with the PyTorch CPU index. As on the Orin
  (`setup_orin.sh` notes it), h5py needs `libhdf5-dev` if pip has to build it from source.

Both scripts were written and reviewed off-device; items marked `VERIFY on the device` or
`[unverified]` in their headers are not yet confirmed on hardware.

## Repository layout

| Path | Contents |
|---|---|
| `latmpc/` | the package: `sim/`, `ctrl/`, `data/`, `models/`, `plan/`, `runtime/`, `export/`, `timing/`, `analysis/` |
| `configs/` | YAML configs (platform parameters, data, training, episodes, device settings) |
| `configs/PREREG.md`, `configs/prereg/` | the pre-registration with its amendments, and the frozen grids it hashes |
| `cpp/` | the optional C++ MPPI core and its Python binding (`latmpc/plan/cpp.py`) |
| `data/timing-card/` | the Orin Nano timing card (MAXN SUPER) as sample data, with a schema in `examples/` |
| `traces/synthetic/` | constant synthetic latency traces (Λ × 10 ms) for the cliff grids |
| `results/exploratory/sim-cliff/` | the plan-age analysis (`make cliff`; stdlib only) |
| `tests/` | unit tests (`make test`) |
| `tools/smoke.py` | the end-to-end smoke test (`make smoke`) |
| `manifest.csv` | the append-only run log (header only in a fresh checkout) |
| `docs/PROVENANCE.md` | where each module's method comes from |
| `THIRD_PARTY.md` | dependencies and their licences |

## Citation

If you use this code, please cite it; `CITATION.cff` holds the same information in machine-readable
form. The paper is in preparation; this entry will gain its preprint identifier once there is one.

```bibtex
@software{laeskogen2026tickjepa,
  author  = {Laeskogen, Gard},
  title   = {TickJEPA: a deadline harness for learned-model MPC on edge devices},
  year    = {2026},
  version = {0.4.0.dev0},
  note    = {Software. Accompanying paper in preparation: TickJEPA: Does Deadline Behaviour
             Predict Learned-Model Control Accuracy Across Compute Devices?}
}
```

Gard Laeskogen, NTNU; work done while a visiting student at UC Berkeley.

## Licence

Apache License 2.0 (`LICENSE`). Third-party dependencies keep their own licences
(`THIRD_PARTY.md`). Contributions: `CONTRIBUTING.md`. Changes: `CHANGELOG.md`.
