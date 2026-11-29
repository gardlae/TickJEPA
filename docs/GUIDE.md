# TickJEPA guide

The [README](../README.md) is the short version. This guide has the details: the two cliffs, each
step of testing a computer, the paper's model, reproducing the paper, and a reference of clocks,
commands and layout. The background and figures are on the
[project page](https://www.gardlaeskogen.com/research).

## The two cliffs

A computer does not degrade a learned-model controller smoothly. It acts through two cliffs, and
between them flights differ little.

| | **Sample cliff** | **Lateness cliff** |
|---|---|---|
| What fails | too few sampled futures per plan | the plan being executed is too old |
| Whose limit | the planner's, the same on every computer | the controller's, reached through latency |
| In the paper | with every plan on time, the JEPA crashes 2 of 12 runs at 64 samples and none at 128 or more | no crash while the oldest plan stays under about 100 ms; nearly every run crashes from 160–180 ms |
| How a computer hits it | only when an anytime budget, or you, lower the sample count to meet a deadline | when a plan lands later than one replan period |
| What to do | keep the budget above it, also under an anytime policy | measure the in-loop latency and replay it |

**Plan age.** Between replans the drone keeps executing its last plan. The plan age is the time
from the state a plan was computed from to the last tick that executes it: the replan interval
plus the time the plan took to land. The loop ticks at 100 Hz and replans every 5 ticks (50 ms).
A plan that lands after the next replan boundary is not replaced until the boundary after that, so
a single late plan adds a whole period. Between the cliffs a mean latency predicts as well as
anything; on the lateness cliff only the trace recorded inside the loop does. The 100 ms band holds
for this controller and these tracks; `make cliff` measures it for yours.

## Testing a computer, step by step

Steps 1 and 2 run on the computer that will fly; steps 3 and 4 run anywhere. Work in a git clone,
not a zip download: every run records its commit, and only runs from an unmodified checkout are
used.

**1. Fly a warm-up on the target, as it will fly.** Same clocks, same power mode, same neighbours.
Fix the clocks first (`sudo jetson_clocks` on a Jetson, the `performance` governor elsewhere): on a
Jetson Orin Nano at default clocks the planner took 15–25 ms per call and missed every deadline,
and with the clocks locked it took 6.2–9.2 ms. Take the trace on the boot that flies; after a
reboot the same configuration planned up to 12 % slower.

On a Jetson Orin Nano or a Raspberry Pi 5, run `scripts/setup_orin.sh` or `scripts/setup_pi5.sh`
instead of `make venv` ([HARDWARE.md](HARDWARE.md)). They make `.venv-orin` and
`~/.venv-youonai`, which `scripts/run_device_point.sh` finds by itself; use that venv's python where
the commands say `.venv/bin/python`.

```bash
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

[`examples/harness_without_our_model.py`](../examples/harness_without_our_model.py) has a complete
one written from scratch, with the state layout and step alignment in its docstring, and flies it
with no training or checkpoint (`--model user`). More options are in [examples/](../examples/README.md).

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

A `.pt` file is a Python pickle. Every loader in the package opens it with
`torch.load(..., weights_only=True)`, which loads tensors and plain data and refuses anything that
would run code. Open it the same way if you load it yourself, and check the hash first
(`sha256sum weights/ckpt/g1long-jepa_p2-s0.pt`).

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
the `cliff` target in the [Makefile](../Makefile) does. The paper's pre-registration and frozen
grids are [`configs/PREREG.md`](../configs/PREREG.md) and `configs/prereg/`. The full results,
including the pre-registered tests that failed, are in [RESULTS.md](RESULTS.md).

## Reference

### The four clocks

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

### Commands

| Command | What it does |
|---|---|
| `python -m latmpc.runtime.loop --config <yaml>` | one closed-loop episode; change settings with `--set key=value` |
| `python -m latmpc.sweep --grid <yaml> --manifest <csv>` | a grid of episodes, split over workers with `--worker i/N` |
| `python -m latmpc.timing.from_live --help` | an in-loop trace from flown episodes |
| `python -m latmpc.timing.cli --backend torch-cpu --manifest <csv>` | a timing grid over samples and horizon, on the bench |
| `python -m latmpc.timing.doctor --inventory` | a read-only report of the machine's hardware and software |
| `python -m latmpc.data.gen --config configs/data_smoke.yaml --manifest <csv>` | generate a training set (HDF5) |
| `python -m latmpc.train --config configs/train_smoke.yaml --data <h5> --manifest <csv>` | train a model |
| `python -m latmpc.eval --ckpt <pt> --data <h5> --manifest <csv>` | open-loop multi-step error |
| `python3 examples/validate_timing_card.py <dir>` | check timing-card CSVs against the schema (standard library only) |

Runs append to `manifest.csv` at the repository root (created on the first run) unless you pass
`--manifest`. Each row ties a run to its config hash, seed and git commit.

### What is in the harness

- a batched quadrotor simulator with parameter randomisation and smooth random and figure-eight
  references, and a numpy twin of the plant step for live runs on slow CPUs;
- the learned model (a JEPA encoder and GRU predictor with a physics-inspired prober) and
  baselines (a predictive GRU, nominal rigid-body physics, the exact simulator model);
- an MPPI planner with fixed and anytime compute budgets, in Python (torch) and as an optional C++
  core (`cpp/`);
- the four clocks above, plus synthetic and constant latency traces;
- timing tools for PyTorch, ONNX Runtime and TensorRT, with board power on a Jetson and on NVIDIA
  desktop GPUs;
- the pre-registered scoring behind the paper.

### Repository layout

| Path | Contents |
|---|---|
| `latmpc/` | the package: simulator, models, planner, runtime loop and clocks, timing, analysis |
| `configs/` | YAML configs; `configs/PREREG.md` and `configs/prereg/` are the paper's pre-registration and frozen grids |
| `weights/ckpt/` | the paper's flown checkpoint |
| `scripts/` | device setup and measurement scripts, the smoke test, the plan-age analysis, the figures |
| `examples/` | the harness without our model, and a sample Jetson Orin Nano timing card (measured on the bench, so it understates the latency inside a running loop) |
| `docs/` | this guide, full results, hardware notes, provenance, third-party licences, changelog, how to contribute |
| `traces/synthetic/` | constant latency traces for the plan-age grids |
| `cpp/` | the optional C++ MPPI core |
| `tests/` | unit tests (`make test`) |
