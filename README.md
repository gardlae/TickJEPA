# TickJEPA

[![CI](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml/badge.svg)](https://github.com/gardlae/TickJEPA/actions/workflows/ci.yml)
![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![Licence: MIT](https://img.shields.io/badge/licence-MIT-green)

**Will your computer fly a learned-model controller, or crash it? Find out before you fly.**

TickJEPA times an MPPI planner with a learned dynamics model inside the running control loop on
your computer, then replays exactly that timing through a quadrotor simulator and tells you what
fraction of flights will crash, for each planning budget.

**[Project page](https://www.gardlaeskogen.com/research)** · **[Guide](docs/GUIDE.md)** ·
[Results](docs/RESULTS.md) · Paper: *TickJEPA: Two Cliffs Decide How a Computer Flies a
Learned-Model Controller* (Laeskogen, 2026; preprint link to come)

![The same planner flying a 3 m/s figure-eight twice. With plans that take 10 ms the drone follows the track. With plans that take 60 ms the plan being flown gets up to 160 ms old and the drone crashes after 4.4 seconds.](docs/media/plan-age.gif)

*Same planner, same track, only the planning time differs (simulation).*

> **AI disclosure.** This project was created in collaboration between the author and an AI
> assistant (Claude, Anthropic). The AI took part in the planning, the code, the analysis of the
> experiments and the writing, under the author's direction. The author reviewed the work and is
> responsible for its content and claims.

## When to use it

Your learned-model controller works on one computer, and you want to know if it still works on
a **smaller board**, in a **lower power mode**, **beside a perception network** on the same GPU,
with a **different sample budget**, or with **your own model**. TickJEPA answers how many flights
crash without a flight campaign. It is a test harness, not a flight stack: the quadrotor is
simulated, while the computers and their latency are real.

**The rule it found:** what crashes the drone is the age of the plan it executes, and a computer
pushes that age past the limit when a plan lands later than one replan period (50 ms here):

| Planning latency | 10 ms | 30 ms | 50 ms | **60 ms** |
|---|---|---|---|---|
| Age of the executed plan | 60 ms | 80 ms | 100 ms | **160 ms** |
| This controller | flies | flies | at the edge | **crashes** |

## Quickstart

Linux, Python 3.12 or 3.13, `make`, about 1.2 GB of disk. No GPU needed.

```bash
make venv
make test
make smoke
.venv/bin/python -m latmpc.runtime.loop --config configs/episode_smoke.yaml --log-dir runs/quickstart
```

The last line flies one 2 s episode and prints its metrics as JSON. Change any setting with `--set`,
for example `--set clock.mode=CONSTANT`, or fly the paper's learned model with
`--set model.kind=jepa --set model.ckpt=weights/ckpt/g1long-jepa_p2-s0.pt`.

## Test your own computer

```mermaid
flowchart LR
    A["1. Warm-up flight<br/>on the target computer"] --> B["2. In-loop trace<br/>latency of every planning call"]
    B --> C["3. Replay<br/>on any machine"]
    C --> D["4. Read off<br/>crash fraction per budget"]
```

```bash
scripts/run_device_point.sh --device-label mybox --models exact --skip-timing    # 1. on the target, clocks fixed
.venv/bin/python -m latmpc.timing.from_live --device mybox --model exact --S 256  # 2. the trace the loop saw
```

Then replay that trace through the REPLAY clock over a few seeds (3) and count the crashes (4).
The [guide](docs/GUIDE.md#testing-a-computer-step-by-step) has the replay command, Jetson and
Raspberry Pi setup, and which clock to trust. Record the trace inside the loop: a bench
measurement ran a fifth fast and missed every crash.

**Bring your own model:** any object with `name`, `rollout(x_hist, a_hist, a_fut)` and
`cost_per_rollout_step()` plans inside the harness under every clock. See
[examples/](examples/README.md).

## Main results

In software-in-the-loop simulation on computers from a Raspberry Pi 5 to a Jetson Orin Nano and a
desktop GPU:

1. **Two cliffs, not a smooth trade-off:** too few samples per plan, or an executed plan older
   than about 100 ms, and flights fail. Between the cliffs they differ little.
2. **Replaying the in-loop trace predicts new flights:** committed before the flights, replays
   placed a Jetson Orin Nano and a Raspberry Pi 5 better than, or as well as, the mean latency.
3. **Summary timing numbers do not transfer** across computers.

Details, figures and limits: the [project page](https://www.gardlaeskogen.com/research) and
[docs/RESULTS.md](docs/RESULTS.md). To reproduce the paper, with the shipped checkpoint, see the
[guide](docs/GUIDE.md#reproduce-the-paper).

## Citation

```bibtex
@software{laeskogen2026tickjepa,
  author  = {Laeskogen, Gard},
  title   = {TickJEPA: a deadline harness for learned-model MPC on edge devices},
  year    = {2026},
  version = {0.5.0.dev0},
  url     = {https://github.com/gardlae/TickJEPA}
}
```

Gard Laeskogen, NTNU; work done while a visiting student at UC Berkeley. MIT licence
([LICENSE](LICENSE)); dependencies keep theirs ([docs/THIRD_PARTY.md](docs/THIRD_PARTY.md)).
[Contributing](docs/CONTRIBUTING.md) · [Changelog](docs/CHANGELOG.md)

Pre-release 0.5.0.dev0 (paper draft 4). The device latency traces and the run log behind the paper
ship with the final version.
