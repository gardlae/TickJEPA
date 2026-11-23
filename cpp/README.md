# latmpc_cpp: C++ MPPI core (L-10fa, L-10fb; D-026 b step 1)

Fixed-budget MPPI step in C++ with the same arithmetic as the reference path of
`latmpc.plan.mppi.MPPI.plan`, an abstract `Rollout` model (`include/latmpc/rollout.hpp`), a CPU
nominal-physics `Rollout` (the `latmpc/sim/quad.py` equations), and the loop's shift/hold
`select_action`. Noise is drawn in Python (`draw_noise`) and passed in, so draws are paired.
Anytime chunking with a time budget (L-10fb, `MPPICore::plan_anytime`): chunks of `cfg.chunk` samples,
the EWMA stop rule of `mppi.py`, weighting over the finished samples; the EWMA is kept per `U` in
`CppMPPI.chunk_cost_s`. `CppMPPI.stop_after_chunks` is a test hook for a deterministic early stop.
Python wrapper: `latmpc/plan/cpp.py` (`CppMPPI`).

The module records `SOURCE_HASH` (`source_hash.py`: sha256 of `src/*.cpp` and `include/**/*.hpp`); the
wrapper treats a module whose hash differs from the checkout as unavailable (warning; tests skip with the
reason), so rebuild after editing the sources.

## Build (CPU, no CUDA)

    pip install pybind11
    cd experiments/latent-mpc/cpp && python3 setup.py build_ext --inplace

or with CMake (module in `cpp/build/`):

    cmake -S experiments/latent-mpc/cpp -B experiments/latent-mpc/cpp/build \
          -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)"
    cmake --build experiments/latent-mpc/cpp/build -j

`latmpc/plan/cpp.py` finds the module in either place. Build outputs are git-ignored.

## Test

    cd experiments/latent-mpc && python3 -m unittest tests.test_cpp_planner -v

The tests skip (unittest skip) when the module is not built.

## Known differences from the Python planner

- If every rollout cost of a call is non-finite, the C++ planner raises before reporting that call's chunk times, so the wrapper skips that call's EWMA update; `MPPI.plan` keeps it (L-10fb critic, negligible).
- `SOURCE_HASH` covers `src/*.cpp` and `include/**/*.hpp`, not compile flags: a flag-only change does not mark the module stale.
