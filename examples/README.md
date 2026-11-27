# Examples

Run these from the repository root (after `make venv`, or with `latmpc` importable).

## The harness without our model

```bash
python3 examples/harness_without_our_model.py                  # NominalPhysics, QUANTILE (p95) clock
python3 examples/harness_without_our_model.py --model user     # a model you write yourself
python3 examples/harness_without_our_model.py --clock CONSTANT --trace examples/timing-card/orin-nano/MAXN_SUPER/exact/timing_plan_torch-cuda_fp32_S64_U10_20261114-105749.csv
```

The script flies three 2 s closed-loop episodes on the CPU, in about 5 to 10 s on a laptop. Each
one is flown twice from the same reference and seed: once with zero planning latency and once
under the chosen clock. It needs no training, checkpoint or network. Per episode it prints the
RMS position error, the miss rate (the fraction of planner calls whose charged latency is over
the 10 ms deadline) and the stale fraction. These numbers show the harness working. They are
not results.

- **Plugging in your own model.** Any object with `name`, `rollout(x_hist, a_hist, a_fut)` and
  `cost_per_rollout_step()` satisfies `latmpc.models.api.DynamicsModel`. The shapes are
  `(B,H,18), (B,H,4), (B,U,4) -> (B,U,18)`, and the call must be batched over `B`. The state
  layout and step alignment are in the docstring of `UserRigidBody`, the from-scratch example
  in the script. An optional `action_bounds = (a_min, a_max)` makes MPPI clamp its samples.
- **Latency.** `--trace` takes any trace or timing-card CSV. Without it, the injector
  (`latmpc.runtime.inject.from_envelope`) makes a synthetic bursty trace with the targets
  `--lam` (p95 over the deadline), `--miss` and `--mean-run`. With `--clock`, CONSTANT charges
  the trace mean, QUANTILE charges a quantile (`--q`) and REPLAY charges the trace row by row.
  Use a card cell whose S and U match the planner's `--S` and `--U` (64 and 10 by default):
  a single-cell trace is charged as recorded, without rescaling to another budget.
  Under CONSTANT and QUANTILE every call has the same latency, so the miss rate is either 0 or 1.

## Timing cards as data

A timing card holds one CSV per (S, U) cell, written by `latmpc.timing.recorder` (driven by
`scripts/run_timing_card.sh` on a Jetson, by `scripts/run_device_point.sh` elsewhere, or by
`python -m latmpc.timing.cli`). `timing_card.schema.json` describes the columns: their order,
types, ranges and allowed values, plus the file-level rules. The validator needs only the
standard library:

```bash
python3 examples/validate_timing_card.py examples/timing-card/        # exit 0 = every CSV valid
```

`examples/timing-card/orin-nano/MAXN_SUPER/` holds a sample card: a Jetson Orin Nano in the
MAXN_SUPER power mode, recorded on 2026-11-14. It has 75 cells of 500 calls each, all through
torch-cuda: `exact/` holds the exact model's whole plan calls in fp32 (15 cells), and `jepa_p2/`
holds the JEPA model with the P2 prober, both `rollout` and `plan`, in fp32 and fp16 (60 cells).
Each cell has the measured calls only, with warm-up excluded. The card measures latency only;
accuracy is not part of it.

## Tests

```bash
python3 -m unittest discover -s examples
```

The tests run the example with a 120 s wall-time limit, validate the Orin card (set
`TIMING_CARD_DIR` to check another one) and check that malformed CSVs are rejected.
