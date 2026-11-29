# Reproducing the paper's numbers, tables and figures

Every number, table and results figure in the paper is computed by a function in `latmpc/analysis/` from the experiment manifest, a CSV with one row per run (training, evaluation, timing cell or closed-loop episode). This repository ships the rows those functions read, so the paper's results can be regenerated without the weights, the training data or any simulation.

```bash
make venv        # once; or use an environment of your own with this package's dependencies
make figures     # about 10 seconds on a laptop CPU
```

`make figures` runs `tools/make_figures.py`, which reads `data/manifest.csv` and writes to `runs/figures/`:

- `results.tex`: one line `\defresult{id}{value}{run ids}` per result, in the macro format the paper's LaTeX source reads. The value is what the paper prints; the run IDs are the manifest rows it was computed from.
- the figures `fig_two_cliffs.pdf`, `fig_replay_cells.pdf`, `fig_tracks.pdf` and `fig_plan_age.pdf`;
- the tables `tab_plan_age.tex`, `tab_replay_predictions.tex`, `tab_esc2_scorecard.tex` and `tab_openloop.tex`, as LaTeX tabulars.

`tools/make_figures.py` lists all 118 results (id, kind, manifest query and generator function). The paper's text cites a subset of them; the others are intermediate or supporting values that the paper's build also computes. The script prints one line per result and exits with status 1 if any result could not be computed (it is then written as `\tbd{id}`, never guessed).

The paper's other figures (the harness diagram and the deadline sketch in the introduction and method sections) are drawings, not data, and are not generated here.

## What the released data holds

`data/manifest.csv` has the manifest's columns. It holds only the rows that the results' manifest queries select (the episode and timing rows, the open-loop evaluation rows and the constant-latency sweep); the data-generation and training rows are left out. Two columns are reduced:

- `trace_path` is blank. It named per-call latency trace files that are not shipped here (the Orin timing card in `examples/timing-card/` is a sample of them).
- `notes` keeps only these `key=value` pairs, in their original order: `cause`, `crashed`, `exploratory`, `fail_reason`, `loop_unix0`, `loop_unix1`, `planner_nonfinite_tick`, `plant`, `plant_impl`, `prereg`, `results`, `sweep_T_s`, `sweep_grid`, `track`. These are the keys the generators read. The other keys (per-stage timing breakdowns, checkpoint and config paths, run histories) and the free-text remarks are dropped. With this reduction, every value, run ID list, table and figure is identical to the one computed from the full manifest; the only difference in `results.tex` is its first comment line.

`git_commit` is the commit of the private research repository the run was made from. It is kept because it is part of each run's provenance (with `config_hash` and `seed`), but that commit is not in this repository's history and cannot be checked out here. `dirty` says whether that working tree had uncommitted changes.

Some results combine manifest rows with analysis files that were computed once from the same runs and committed beside them. These are shipped under `results/`, at the paths the generators read:

- `results/eval/*.json`: the open-loop evaluations that the open-loop table and numbers read (an evaluation row's `results=` note names its file);
- `results/exploratory/sim-cliff/{sim_cliff,plan_age,replan_period}.json`: the cliff tabulations (`scripts/cliff/` recomputes them from a manifest, see `make cliff`);
- `results/exploratory/tracks/tracks.json`: the reference tracks in plan view;
- `results/exploratory/replay_vs_live*/replay_vs_live.json` and `results/exploratory/replay_vs_live_r3/drift.json`: each flight's crash counts beside its committed replay prediction.

Each generator that reads one of these files first checks that every run ID the file cites is a row of the manifest it was given, and fails otherwise.

## What is not reproduced here, and why

- **The runs themselves.** `make figures` recomputes the analysis, not the experiments. Re-running the closed-loop episodes needs the simulator (`make cliff` re-runs the exact-model cliff grid; the README lists the other grids) and, for the flights, the devices. The flights' latencies are hardware measurements and differ between boards and boots.
- **The scripts that wrote the replay and track files.** The `replay_vs_live*` and `tracks` JSON files are shipped as data; the scripts that produced them read per-call traces and flight logs that are not released.
- **Training and data generation.** Their manifest rows are not shipped and no result reads them; `make smoke` exercises that path at small scale.

## Checking a regenerated result against the paper

Each line of `runs/figures/results.tex` can be compared with the number printed in the paper. A figure or table can be compared visually, or, given the paper's LaTeX source, by placing `runs/figures/` where the source expects its generated files and building it.
