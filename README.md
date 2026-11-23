# TickJEPA

[![CI](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml/badge.svg)](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml)

A deadline harness for learned-model control. It tests how a sampling-based model-predictive
controller (MPPI) with a learned dynamics model flies when its planner runs late, on the computer
you actually have. The plant is a simulated quadrotor; the planner is timed for real, against a
10 ms control deadline, on a desktop CPU or GPU, an NVIDIA Jetson Orin Nano or a Raspberry Pi 5.

> **Status: research code, pre-release 0.3.0.dev0 (draft 2, 23 November 2026).** This is the code
> that flew the paper's pre-registered runs. The run log, latency traces and scores behind the paper
> are not in this tree yet; they ship with the final version, together with the paper. Comments and
> docstrings still cite the project's internal work-package (`L-xx`), decision (`D-0xx`) and design-section
> labels; they will be rewritten in a later release and do not affect the code.

## The question

A controller that plans with a learned model has to finish each plan before the next control
deadline. On an edge device it often does not, and the cost depends on more than the average
inference time. This repository measures the closed loop directly. Every episode is placed in three
**envelope coordinates**:

- **B**, the compute per plan: the model rollouts completed before the deadline (samples S times
  horizon U);
- **Λ**, the latency ratio: the 95th-percentile planning latency divided by the control period;
- **m**, the miss rate: the fraction of planning calls that finish after their deadline.

The hope was that tracking error depends on (B, Λ, m) alone, so that a device that never flew in
closed loop could be judged from a timing trace: record the planner's latency on the device, place
it on a surface fitted to the other devices' flights (the *envelope*), and read off the expected
tracking error.

## What the study found

The accompanying paper, *TickJEPA: Does Deadline Behaviour Predict Learned-Model Control Accuracy
Across Compute Devices?* (draft 2), pre-registered the test in [`configs/PREREG.md`](configs/PREREG.md)
and ran it software-in-the-loop on four compute units on three boards: the GPU and CPU of a Jetson
Orin Nano, a Raspberry Pi 5 and one thread of a shared cloud x86 server.

- **The envelope did not transfer across devices.** In the pilot, device identity explained a
  partial R² of 0.11 beyond (B, Λ, m), over the pre-registered kill line of 0.10, and held-out boards
  missed the pre-registered band. An escalation (a 7 m/s figure-eight, the Orin in its 15 W mode, a
  30 Hz vision network on its GPU) changed no verdict.
- **A prediction sealed before the Raspberry Pi flew was too pessimistic:** the Pi tracked about
  25 % better than predicted (paired log bias −0.29, against a band of ±0.22).
- **The mean latency was enough** to rank configurations on one device (Spearman 0.99 against live
  runs for the constant-latency clock), and anytime planning did no better than the untuned fixed
  default.
- **Why (exploratory, after the data):** almost all of what the three numbers explain is whether a
  flight crashes. Among flights that did not crash they explain an R² of 0.075 (pilot) and 0.050
  (escalation), and a log-linear surface through an error capped at the 5 m crash threshold leans
  on the devices that crash most.
- **Registered next:** a sealed, cap-aware prediction of a laptop that has never flown (amendment A6
  in `configs/PREREG.md`, with a crash-probability score) and an in-between track that puts flights
  on the crash cliff. The final version reports both, whichever way they fall.

Two findings concern the measurement itself. On the Jetson, the clock governors, not the network,
set the planner's closed-loop latency (`python3 -m latmpc.clocks` reads the clock state, and every
live run logs it). And the simulated plant can fall behind real time on a slow CPU: the live plant
now steps in numpy (`latmpc/sim/quad_np.py`), and every live run logs its wall-to-simulated time
ratio.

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
- timing tools for PyTorch, ONNX Runtime and TensorRT, with board power from `tegrastats` on a
  Jetson and NVML on desktop NVIDIA GPUs;
- the analysis used by the paper: the envelope fit and leave-one-device-out test
  (`latmpc/analysis/envelope.py`, `prereg.py`), and sealed predictions of a held-out device
  (`sealed.py`, `sealed_any.py`);
- an append-only run log (`manifest.csv`) that ties every run to its config hash, seed and git commit.

## Use it on your own device

1. **Record a device point.** `./run_device_point.sh --device-label <name> --dry-run` prints the
   plan; without `--dry-run` it records plan-latency traces over S and U and 24 short LIVE episodes,
   into `traces/<name>/` and `manifest.csv`. Fix the clocks first (`sudo jetson_clocks` on a Jetson,
   the `performance` governor elsewhere); the script never calls `sudo` itself.
2. **Replay a trace anywhere.** `python3 examples/harness_without_our_model.py --clock REPLAY --trace <csv>`
   flies the loop on a desktop under the recorded latencies of any device (see
   [`examples/README.md`](examples/README.md)).
3. **Bring your own model.** Any object with `name`, `rollout(x_hist, a_hist, a_fut)` and
   `cost_per_rollout_step()` satisfies `latmpc.models.api.DynamicsModel` and plans inside MPPI under
   every clock.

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
| `python -m latmpc.timing.cli --backend torch-cpu --manifest <csv>` | a timing grid over (S, U) |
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
  switch them, and restore the original mode on exit.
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
  version = {0.3.0.dev0},
  note    = {Software. Accompanying paper in preparation: TickJEPA: Does Deadline Behaviour
             Predict Learned-Model Control Accuracy Across Compute Devices?}
}
```

Gard Laeskogen, NTNU; work done while a visiting student at UC Berkeley.

## Licence

Apache License 2.0 (`LICENSE`). Third-party dependencies keep their own licences
(`THIRD_PARTY.md`). Contributions: `CONTRIBUTING.md`. Changes: `CHANGELOG.md`.
