# Results in detail

The [README](../README.md) gives the short version. This is the full summary of the accompanying paper
(draft 4, 28 November 2026) and of the exploratory simulations behind it. Everything below is
simulation-in-the-loop: the plant is simulated, the computers and their latency are real.

## The question

A controller that plans with a learned model has to finish each plan before the next control
deadline. On an edge device it often does not. How does the computer enter the closed-loop flight,
and what measurement on a new computer predicts its flights without flying it there?

## What the study found

The accompanying paper, *TickJEPA: Two Cliffs Decide How a Computer Flies a Learned-Model
Controller* (draft 4), pre-registered its tests in [`configs/PREREG.md`](../configs/PREREG.md)
and ran them software-in-the-loop on real computers: the GPU and CPU of a Jetson Orin Nano, a
Raspberry Pi 5, one thread of a shared cloud x86 server, a laptop's GPU and CPU and a desktop GPU.

- **Compute enters through two thresholds, not a smooth trade-off.** With every plan on time, the
  planner crashes below a sample count of its own (jepa_p2 at S = 64 crashes about one run in six
  on the in-between track, none at S ≥ 128): that threshold is the planner's, and a computer reaches
  it only through an anytime budget. The other threshold is a **plan age**: the replan interval plus
  the planning latency the loop actually sees must stay under a limit, about 100 ms for this controller
  (in simulation under constant latency: no crash at any S ≥ 128 up to 90 ms, most runs at 150–160 ms,
  all but one from 180 ms), in the same place under the `hold` miss policy, on the slower 2 m/s track
  and with the exact model at the ages tested; what sets it (model step, horizon, warm start) was not
  varied, and plan age orders the runs only approximately; on the 7 m/s track, at the edge of the controller's
  ability, the loss is graded rather than a step. At the default 20 Hz
  replanning a computer crosses it when a plan arrives later than one replan period, because the next
  plan then waits for the following boundary; replanning half as often does not move the limit out
  (crashes start at zero latency). Between the thresholds, surviving flights differ little.
  `make cliff` reproduces the plan-age step with the exact model, no learned weights needed.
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
  per cell the per-cell test does not reject the mean either. Over every in-loop flight on the cliff,
  the Raspberry Pi 5's included, the replay's Brier score is 0.20 against the mean's 0.28, and on a
  fresh boot with twice the runs per budget the per-cell test rejects the mean in 2 of 4 budgets and
  the replay in none. On the Pi, whose trace has little jitter, the two clocks predicted alike and
  missed only the budget whose plans straddle the replan period. The in-loop traces came from earlier
  flights of the same configuration, so these are predictions of new reference-seed pairs after a
  warm-up, not of a board never seen. Below the threshold the replay also holds (a desktop GPU, 5 of 12
  crashes flown against 6 of 12 predicted at S = 64, none above), but so does zero latency.
- **The trace must come from the loop.** A trace recorded on the bench beside the same vision
  network ran about a fifth faster than the loop, placed the board under the limit, and the replay
  missed (6 of 6 crashed against 0 of 6 predicted). `python -m latmpc.timing.from_live` builds the
  trace from the planner calls that flown episodes log; that is the procedure.

What this does not claim: that the JEPA beats a physics model (here it ties physics with a mass
estimate and is the workload); that anything flew (the plant is simulated, the computers and their
latency are real); that timing predicts graded tracking error; or that the age limit is a constant
(one controller, horizon and model step; a planner that is not pipelined; two boards on the threshold,
six runs per cell).

Two findings concern the measurement itself. On the Jetson, the clock governors, not the network,
set the planner's closed-loop latency (`python3 -m latmpc.clocks` reads the clock state, and every
live run logs it). And the simulated plant can fall behind real time on a slow CPU: the live plant
steps in numpy (`latmpc/sim/quad_np.py`), and every live run logs its wall-to-simulated time ratio.
