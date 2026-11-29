# TickJEPA

[![CI](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml/badge.svg)](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml)
![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)

**Will your computer fly a learned-model controller, or crash it? Find out before you fly.**

TickJEPA is a deadline harness for sampling-based MPC (MPPI) with a learned dynamics model. It
times the planner inside the running control loop on the computer you plan to fly, then replays
exactly that timing through a quadrotor simulator on any machine and tells you what fraction of
flights will crash, for each planning budget.

It accompanies the paper *TickJEPA: Two Cliffs Decide How a Computer Flies a Learned-Model
Controller* (Laeskogen, 2026; preprint link to come) · [project page](https://www.gardlaeskogen.com/research)

![The same planner flying a 3 m/s figure-eight twice. With plans that take 10 ms the drone follows the track. With plans that take 60 ms the plan being flown gets up to 160 ms old and the drone crashes after 4.4 seconds.](docs/media/plan-age.gif)

*Simulation ([`scripts/make_media.py`](scripts/make_media.py)): same planner, same track, only the
planning time differs.*

> **AI disclosure.** This project was created in collaboration between the author and an AI
> assistant (Claude, Anthropic). The AI took part in the planning, the code, the analysis of the
> experiments and the writing, under the author's direction. The author reviewed the work and is
> responsible for its content and claims.

## Contents

[When to use it](#when-to-use-it) ·
[The two cliffs](#the-two-cliffs-what-you-are-checking-for) ·
[Quickstart](#quickstart) ·
[Test your own computer](#test-your-own-computer-in-four-steps) ·
[Bring your own model](#bring-your-own-model) ·
[The paper's model](#the-papers-model) ·
[Reproduce the paper](#reproduce-the-paper) ·
[Main results](#main-results) ·
[Reference](#reference) ·
[Citation](#citation)

## When to use it

Use TickJEPA when a controller that plans with a learned model works on one computer and you want
to know whether it still works somewhere else:

- **a cheaper or smaller board** (a Jetson instead of a desktop GPU, a Raspberry Pi instead of a Jetson);
- **a lower power mode**, or default clocks instead of locked ones;
- **a neighbour on the same chip**, such as a perception network sharing the GPU;
- **a different planning budget**: more or fewer samples per plan, an anytime budget;
- **a different model**: yours, behind one small interface.

In each case the same controller finishes fewer rollouts in time and delivers some plans late.
TickJEPA answers *how many flights crash?* without a flight campaign, and tells you which timing
number is the one to watch.

**What it is not.** It is not a flight stack, and nothing here has flown a vehicle: the quadrotor
is simulated, deterministic and sees its true state. The computers and their latency are real. It
predicts crashes (a position error above 5 m or a tilt above 60°), not fine-grained tracking error.

## The two cliffs: what you are checking for

A computer does not degrade a learned-model controller smoothly. It acts through two cliffs, and
between them flights differ little.

| | **Sample cliff** | **Lateness cliff** |
|---|---|---|
| What fails | too few sampled futures per plan | the plan being executed is too old |
| Whose limit | the planner's, the same on every computer | the controller's, reached through latency |
| In the paper | with every plan on time, the JEPA crashes 2 of 12 runs at 64 samples and none at 128 or more | no crash while the oldest plan stays under about 100 ms; nearly every run crashes from 160–180 ms |
| How a computer hits it | only when an anytime budget, or you, lower the sample count to meet a deadline | when a plan lands later than one replan period |
| What to do | keep the budget above it, also under an anytime policy | measure the in-loop latency and replay it (below) |

**Plan age.** Between replans the drone keeps executing its last plan. The plan age is the time
from the state a plan was computed from to the last tick that executes it: the replan interval
plus the time the plan took to land. The loop ticks at 100 Hz and replans every 5 ticks (50 ms).
A plan that lands after the next replan boundary is not replaced until the boundary after that, so
a single late plan adds a whole period:

| Planning latency | 10 ms | 30 ms | 50 ms | **60 ms** | 100 ms |
|---|---|---|---|---|---|
| Age of the executed plan | 60 ms | 80 ms | 100 ms | **160 ms** | 200 ms |
| This controller | flies | flies | at the edge | **crashes** | crashes |

So the number to watch is neither the 10 ms control deadline nor a tail latency against it, but
whether plans land within one replan period. Between the cliffs a mean latency predicts as well as
anything; on the lateness cliff only the trace recorded inside the loop does. The 100 ms band holds
for this controller and these tracks; `make cliff` measures it for yours.

## Quickstart

Needs Linux, Python 3.12 or 3.13, `make` and about 1.2 GB of disk for the CPU install. No GPU is
needed.

```bash
make venv
make test
make smoke
.venv/bin/python -m latmpc.runtime.loop --config configs/episode_smoke.yaml --log-dir runs/quickstart
```

Run them from the root of a clone (`git clone https://github.com/gardlae/TickJEPA.git`).

| Command | What it does | Time |
|---|---|---|
| `make venv` | creates `.venv/` from the pinned lock with CPU torch; falls back to PyPI (about 2.4 GB more) if the PyTorch CPU index is unreachable | a few minutes |
| `make test` | the unit tests; tests that need a GPU or a Jetson skip themselves | a few minutes |
| `make smoke` | the whole pipeline on a tiny problem: data, training, evaluation, three closed-loop episodes, one timing cell | under 10 minutes on 2 CPUs |
| last line | flies one 2 s episode under a bursty synthetic latency trace and prints its metrics as JSON | seconds |

Change any setting with `--set`, for example `--set clock.mode=CONSTANT` or `--set policy.S=128`.
To fly the paper's learned model in place of the exact one, add
`--set model.kind=jepa --set model.ckpt=weights/ckpt/g1long-jepa_p2-s0.pt`.

## Test your own computer in four steps

```mermaid
flowchart LR
    A["1. Warm-up flight<br/>LIVE, on the target computer"] --> B["2. In-loop trace<br/>latency of every planning call"]
    B --> C["3. Replay<br/>REPLAY clock, on any machine"]
    C --> D["4. Read off<br/>crash fraction per budget"]
```

Steps 1 and 2 run on the computer that will fly; steps 3 and 4 run anywhere. Work in a git clone,
not a zip download: every run records its commit, and only runs from an unmodified checkout are
used.

**1. Fly a warm-up on the target, as it will fly.** Same clocks, same power mode, same neighbours.
Fix the clocks first (`sudo jetson_clocks` on a Jetson, the `performance` governor elsewhere): on a
Jetson Orin Nano at default clocks the planner took 15–25 ms per call and missed every deadline,
and with the clocks locked it took 6.2–9.2 ms. Take the trace on the boot that flies; after a
reboot the same configuration planned up to 12 % slower.

On a Jetson Orin Nano or a Raspberry Pi 5, run `scripts/setup_orin.sh` or `scripts/setup_pi5.sh`
instead of `make venv` ([docs/HARDWARE.md](docs/HARDWARE.md)). They make `.venv-orin` and
`~/.venv-youonai`, which `scripts/run_device_point.sh` finds by itself; use that venv's python where
the commands below say `.venv/bin/python`.

```bash
make venv
scripts/run_device_point.sh --device-label mybox --models exact --skip-timing   # 12 short closed-loop episodes, timed for real
```

**2. Turn the flown episodes into a trace:** the latency the loop actually saw, one row per
planning call.

```bash
.venv/bin/python -m latmpc.timing.from_live --device mybox --model exact --S 256
```

Do not substitute a bench measurement. On the Orin, planner calls issued back to back ran about a
fifth faster than in the loop, which put the board under the cliff, and the replay predicted no
crash where every flight crashed.

**3. Replay the trace on any machine,** here over six references and seeds:

```bash
for s in 0 1 2 3 4 5; do
  .venv/bin/python -m latmpc.runtime.loop --config configs/orin/live_exact.yaml --set clock.mode=REPLAY \
    --set clock.trace=<the trace CSV> --set device=cpu --set sim_cpus=null --set ctrl_cpus=null \
    --set policy.S=256 --set mppi.S=256 --set model_dt_sim=0.025 --set seed=$s --set ref_seed=$s
done | grep -o '"crashed": [a-z]*'
```

**4. Read off the prediction.** The share of replayed runs that crash is the predicted crash
fraction for your computer at that sample count. Repeat steps 2 and 3 with other `--S` values to
find the largest budget that stays safe, and keep it above the sample cliff.

**Which clock to trust.** If every plan lands well inside one replan period, you are between the
cliffs and the trace's mean (`clock.mode=CONSTANT`) predicts as well as the replay. If plans land
near the replan period, use REPLAY of the in-loop trace: the order and tail of the latencies decide
which runs crash. Far past it, every clock agrees that the controller crashes.

Setting up a Jetson Orin Nano or a Raspberry Pi 5: [docs/HARDWARE.md](docs/HARDWARE.md).

## Bring your own model

Any object with `name`, `rollout(x_hist, a_hist, a_fut)` and `cost_per_rollout_step()` satisfies
`latmpc.models.api.DynamicsModel` and plans inside the MPPI planner under every clock:

```python
class MyModel:
    name = "my_model"

    def rollout(self, x_hist, a_hist, a_fut):
        # x_hist (B, H, 18) past states, a_hist (B, H, 4) past actions, a_fut (B, U, 4) candidate actions
        # -> (B, U, 18) predicted states, batched over the B sampled futures
        ...

    def cost_per_rollout_step(self):
        return {"flops": 0, "params": 0}  # an estimate, for reporting
```

[`examples/harness_without_our_model.py`](examples/harness_without_our_model.py) has a complete one
written from scratch, with the state layout and step alignment in its docstring, and flies it with
no training or checkpoint:

```bash
.venv/bin/python examples/harness_without_our_model.py --model user
```

More options are in [examples/](examples/README.md).

## The paper's model

The repository ships the one checkpoint that every computer flies in the paper:

| | |
|---|---|
| File | `weights/ckpt/g1long-jepa_p2-s0.pt` (219 KB) |
| Model | JEPA encoder and GRU predictor with the history-informed physics prober (`jepa_p2`), seed 0 |
| Training | `configs/train_g1_cpu_long_p2.yaml` on CPU, train run `20261111-012410-e62d8dfa`, config hash `a4859394f4e3` |
| sha256 | `0257e6f14b0584d702a97587fd75525824205e8ee8de81bbf6b1832eb148b8cb` |

```python
from latmpc.train import load_model
model = load_model("weights/ckpt/g1long-jepa_p2-s0.pt")  # a DynamicsModel; device="cuda" for a GPU
```

A `.pt` file is a Python pickle. `load_model` opens it with `torch.load(..., weights_only=True)`,
which loads tensors and plain data and refuses anything that would run code. Open it the same way
if you load it yourself, and check the hash first (`sha256sum weights/ckpt/g1long-jepa_p2-s0.pt`).

The training data are not shipped. `python -m latmpc.data.gen --config configs/data_5k.yaml`
regenerates them (5,000 episodes of 10 s), and the training config's header has the command that
retrains the model.

## Reproduce the paper

| What | Command | Needs |
|---|---|---|
| The lateness cliff by plan age, exact model | `make cliff` (180 episodes, about 10 minutes with `WORKERS=4`) | nothing |
| The two cliffs with the learned model (Fig. 4) | `python -m latmpc.sweep --grid configs/exploratory/<grid>.yaml --manifest manifest.csv --log-dir runs/<name>` for each grid below, then `scripts/cliff/sim_cliff.py` and `scripts/cliff/plan_age.py` | the shipped checkpoint |
| Replay predictions (Fig. 5) | the `configs/exploratory/esc2_replay_*.yaml` grids | the in-loop device traces, not in this release yet |

The Fig. 4 grids are `cliff_samples_const0_esc2` and `cliff_samples_const0_esc2_exact_bigS` (the
sample cliff), `cliff_lambda_const_esc2`, `cliff_replan_rt10_esc2` and `cliff_replan_rt15_esc2`
(the lateness cliff at three replan rates), `cliff_hold_esc2` (the hold miss policy) and
`cliff_plan_age_exact_esc2` (the exact model). Split a grid over workers with `--worker i/N`, as
the `cliff` target in the [Makefile](Makefile) does. The paper's pre-registration and frozen grids are
[`configs/PREREG.md`](configs/PREREG.md) and `configs/prereg/`.

## Main results

All in software-in-the-loop simulation, with the planner running and timed on real computers from
a Raspberry Pi 5 to a Jetson Orin Nano and a desktop GPU.

1. **Two cliffs, not a smooth trade-off.** Below a sample count the planner fails whatever the
   computer. Once the executed plan is older than about a tenth of a second, flights fail on both
   tracks the controller flies reliably, under both miss policies and with the exact model as well
   as the learned one. Between the cliffs, surviving flights differ little.
2. **Replaying the in-loop trace places a new computer.** Committed before the flights, replays of
   in-loop traces predicted the crash fraction of new flights on a Jetson Orin Nano and a Raspberry
   Pi 5. On the cliff their Brier score was 0.20, against 0.28 for the trace's mean latency; on a
   fresh boot with twice the runs, the per-budget test rejected the mean in 2 of 4 budgets and the
   replay in none. On the Pi, whose trace has little jitter, the two predicted alike.
3. **The trace has to come from the loop.** The one clear miss was a trace recorded on the bench.
4. **Summary timing numbers do not transfer.** A pre-registered surface fitted across computers on
   rollouts per deadline, tail latency and miss rate failed nearly every test: a smooth surface
   through two steps tilts towards whichever board supplies the crashes.

We do not claim that the JEPA beats a physics model (here it ties physics with a mass estimate),
that the lateness cliff is a constant (one controller, one horizon, a planner that is not
pipelined), or that anything flew. The full summary, including the pre-registered tests that
failed, is in [docs/RESULTS.md](docs/RESULTS.md).

## Reference

<details>
<summary>The four clocks</summary>

The harness runs one controller code path under four clocks, which charge each planning call a
latency. The computer enters the flight only through that latency.

| `clock.mode` | A planning call costs | Use it for |
|---|---|---|
| `LIVE` | the wall-clock time the device took (the plant runs in its own process) | ground truth on one device |
| `REPLAY` | the recorded latency of the same call in a trace, in order | the prediction: one board's trace replayed on any host |
| `CONSTANT` | the trace's mean, every call | a single number, or zero for every plan on time |
| `QUANTILE` | one quantile of the trace, every call | a tail number in place of the trace |

A late plan is covered by executing the previous plan's next action (`miss_policy: shift`, the
default) or by repeating the last action (`hold`).

</details>

<details>
<summary>All commands</summary>

| Command | What it does |
|---|---|
| `python -m latmpc.runtime.loop --config <yaml>` | one closed-loop episode |
| `python -m latmpc.sweep --grid <yaml> --manifest <csv>` | a grid of episodes, split over workers with `--worker i/N` |
| `python -m latmpc.timing.from_live --help` | an in-loop trace from flown episodes |
| `python -m latmpc.timing.cli --backend torch-cpu --manifest <csv>` | a timing grid over samples and horizon, on the bench |
| `python -m latmpc.timing.doctor --inventory` | a read-only report of the machine's hardware and software |
| `python -m latmpc.data.gen --config configs/data_smoke.yaml --manifest <csv>` | generate a training set (HDF5) |
| `python -m latmpc.train --config configs/train_smoke.yaml --data <h5> --manifest <csv>` | train a model |
| `python -m latmpc.eval --ckpt <pt> --data <h5> --manifest <csv>` | open-loop multi-step error |
| `python3 examples/validate_timing_card.py <dir>` | check timing-card CSVs against the schema (standard library only) |

Runs append to `manifest.csv` at the repository root (created on the first run) unless you
pass `--manifest`. Each row ties a run to its config hash, seed and git commit.

</details>

<details>
<summary>What is in the harness</summary>

- a batched quadrotor simulator with parameter randomisation and smooth random and figure-eight
  references, and a numpy twin of the plant step for live runs on slow CPUs;
- the learned model (a JEPA encoder and GRU predictor with a physics-inspired prober) and
  baselines (a predictive GRU, nominal rigid-body physics, the exact simulator model);
- an MPPI planner with fixed and anytime compute budgets, in Python (torch) and as an optional C++
  core (`cpp/`);
- the four clocks above, plus synthetic and constant latency traces;
- timing tools for PyTorch, ONNX Runtime and TensorRT, with board power on a Jetson and on NVIDIA
  desktop GPUs;
- the analysis behind the paper.

</details>

<details>
<summary>Repository layout</summary>

| Path | Contents |
|---|---|
| `latmpc/` | the package: simulator, models, planner, runtime loop and clocks, timing, analysis |
| `configs/` | YAML configs; `configs/PREREG.md` and `configs/prereg/` are the paper's pre-registration and frozen grids |
| `weights/ckpt/` | the paper's flown checkpoint |
| `scripts/` | device setup and measurement scripts, the smoke test, the plan-age analysis, the figures |
| `examples/` | the harness without our model, and a sample Jetson Orin Nano timing card (measured on the bench, so it understates the latency inside a running loop) |
| `docs/` | full results, hardware notes, provenance, third-party licences, changelog, how to contribute |
| `traces/synthetic/` | constant latency traces for the plan-age grids |
| `cpp/` | the optional C++ MPPI core |
| `tests/` | unit tests (`make test`) |

</details>

**Status:** research code, pre-release 0.5.0.dev0 (paper draft 4, 28 November 2026). The run log
and the device latency traces behind the paper ship with the final version. Comments in the code
still cite internal work-package and decision labels.

## Citation

```bibtex
@software{laeskogen2026tickjepa,
  author  = {Laeskogen, Gard},
  title   = {TickJEPA: a deadline harness for learned-model MPC on edge devices},
  year    = {2026},
  version = {0.5.0.dev0},
  url     = {https://github.com/gardlae/TickJEPA},
  note    = {Accompanying paper: TickJEPA: Two Cliffs Decide How a Computer Flies
             a Learned-Model Controller}
}
```

Gard Laeskogen, NTNU; work done while a visiting student at UC Berkeley. `CITATION.cff` has the
same entry.

## Licence

MIT ([LICENSE](LICENSE)): use it, change it, ship it. Dependencies keep their own licences
([docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)). Contributions: [docs/CONTRIBUTING.md](docs/CONTRIBUTING.md).
Changes: [docs/CHANGELOG.md](docs/CHANGELOG.md).
