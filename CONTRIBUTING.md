# Contributing

Thank you for your interest. This is research code maintained by one person, so responses may be slow.

## How this repository is made

This repository is exported, file by file, from a private research repository by an export
script. Changes are made in the source and the tree is exported again, so a pull request here is
applied by hand in the source rather than merged directly. Its history is therefore a series of
release snapshots.

## Reporting problems

Open an issue with:

- what you ran (the exact command and config file, with any `--set` overrides);
- what you expected and what happened (the full traceback or the printed metrics);
- your platform: `python -m latmpc.timing.doctor --inventory` prints a report of the hardware and
  software that you can paste.

For a numerical result, also give the run's `manifest.csv` row (run ID, config hash, seed, git commit).

## Changing code

1. Set up with `make venv` (see the README).
2. Keep `make test` and `make smoke` passing on CPU. New behaviour needs a test in `tests/`; the
   whole suite should stay CPU-only and quick.
3. Keep runs traceable. Experiment code appends rows to `manifest.csv` through `latmpc/manifest.py`;
   never edit that file by hand, and pass `--manifest <scratch.csv>` for trials.
4. Keep the evaluation definitions as they are (the simulator, the success and tracking metrics,
   the clock semantics). A change to one of them is a separate, clearly described change, not part
   of a refactor.
5. Mark choices that are not taken from a cited source with `[assume]` in the docstring, as the
   existing modules do, and add the source of any method to `docs/PROVENANCE.md`.
6. Do not add code copied from other projects without checking that its licence is compatible
   with Apache-2.0 and recording it in `THIRD_PARTY.md`.

## Checks

Continuous integration (`.github/workflows/ci.yml`) runs four jobs on Python 3.12 on every push
and pull request. To run the same checks locally from the repository root:

```bash
pip install ruff==0.16.9 mypy==2.3.1      # into .venv, after make venv
ruff check --isolated --select E9,F63,F7,F82 .
mypy latmpc/ --ignore-missing-imports      # must not report more errors than MYPY_BASELINE in ci.yml
make test
make smoke
```

The ruff selection blocks only syntax errors and undefined names; a wider report
(`--select E4,E7,E9,F`) is printed but does not fail. mypy is a ratchet: the code has known type
errors, and a change may lower their number but not raise it.

## Licence

By contributing you agree that your contribution is licensed under the Apache License 2.0, the
licence of this repository (section 5 of `LICENSE`).
