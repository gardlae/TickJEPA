#!/usr/bin/env bash
# Set up latent-mpc on a Raspberry Pi 5 (64-bit Raspberry Pi OS). CPU only. Idempotent. (WP A-03)
#
#   scripts/setup_pi5.sh              venv, torch (CPU), onnxruntime and requirements, unit tests
#   scripts/setup_pi5.sh --dry-run    print the plan; installs, creates and writes nothing
#   scripts/setup_pi5.sh --check      report versions only: no venv creation, no pip
#   scripts/setup_pi5.sh --no-tests   skip the unit tests at the end
#
# Usually not needed by hand: the device runner's `job:pi5_setup` (runner/jobs/pi5_setup.sh) creates
# the same venv over ssh from the Orin. This script is for a Pi with its own clone of the repo.
#
# DEFAULTS AND SOURCES (accessed 2026-11-11 by the A-03 researcher; written without a Pi and
# without web access, never run on a Pi).
#   [verified]   = stated by the cited source as read on 2026-11-11 (findings recorded in
#                  notes/outputs/projects/latent-mpc-orin/HARDWARE-RUNBOOK.md, "Sources").
#   [unverified] = not confirmed; the fallback the script tries is named.
# 1. venv: $HOME/.venv-youonai, the same default as job:pi5_setup (PI5_VENV). Override with VENV.
#    [unverified] Raspberry Pi OS ships `python3 -m venv` without an extra apt package; if it
#    fails, `sudo apt-get install python3-venv` is the fallback (printed, not run).
# 2. onnxruntime [partly verified]: the A-03 researcher found cp311 manylinux aarch64 wheels on
#    PyPI for a 1.25 dev build; the latest stable release is unverified. So plain `pip install
#    onnxruntime`; if it fails, pin an older release by hand.
#    Raspberry Pi OS Bookworm's python3 is 3.11 [unverified here; printed at run time].
# 3. torch (CPU) [unverified]: `pip install torch` from PyPI is assumed to resolve to a CPU aarch64
#    wheel. Fallback the script tries if `import torch` then fails: TORCH_INDEX_URL (default
#    https://download.pytorch.org/whl/cpu, also unverified for aarch64).
# 4. numpy, pyyaml, h5py, onnx from PyPI [unverified]: aarch64 cp311 wheels assumed.
set -euo pipefail

cd "$(dirname "$0")/.."

MODE=install
TESTS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) MODE=dry ;;
    --check) MODE=check ;;
    --no-tests) TESTS=0 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "setup_pi5.sh: unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
if [ "$MODE" != install ]; then export PYTHONDONTWRITEBYTECODE=1; fi

VENV="${VENV:-$HOME/.venv-youonai}"
VPY="$VENV/bin/python"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cpu}"
# pip name:import name, as in job:pi5_setup
PACKAGES="numpy:numpy pyyaml:yaml h5py:h5py onnx:onnx onnxruntime:onnxruntime"

run() {
  printf "+"; printf " %q" "$@"; echo
  if [ "$MODE" = dry ]; then return 0; fi
  "$@"
}

echo "== setup_pi5.sh mode=$MODE (venv $VENV)"

echo "== 1. Platform"
echo "machine: $(uname -m)"
IS_PI=0
if [ -r /proc/device-tree/model ]; then
  model="$(tr -d '\0' < /proc/device-tree/model)"; echo "model: $model"
  case "$model" in *"Raspberry Pi 5"*) IS_PI=1 ;; esac
fi
[ "$IS_PI" = 1 ] || echo "NOT A RASPBERRY PI 5 (report and plan only are meaningful here)."
if [ "$(uname -m)" != aarch64 ]; then echo "WARNING: expected aarch64 (64-bit Raspberry Pi OS)." >&2; fi
echo "system python3: $(python3 --version 2>&1)"
echo "cpufreq governor: $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a)"
if command -v vcgencmd >/dev/null 2>&1; then vcgencmd measure_clock arm || true; fi
if [ "$MODE" = install ] && [ "$(uname -m)" != aarch64 ]; then
  echo "setup_pi5.sh: refusing to install on a non-aarch64 machine (use --check or --dry-run)." >&2
  exit 3
fi

echo "== 2. venv $VENV"
VENV_OK=0
if [ -x "$VPY" ]; then
  VENV_OK=1; echo "venv present: $("$VPY" --version 2>&1)"
elif [ "$MODE" = check ]; then
  echo "venv missing (--check: not created)"
else
  run python3 -m venv "$VENV" || { echo "venv failed: try sudo apt-get install python3-venv [unverified need], then rerun" >&2; exit 5; }
  run "$VPY" -m pip install --upgrade pip
  [ "$MODE" = dry ] || VENV_OK=1
fi
vimport() { [ "$VENV_OK" = 1 ] && "$VPY" -c "import $1" 2>/dev/null; }

if [ "$MODE" != check ]; then
  echo "== 3. torch (CPU)"
  if vimport torch; then
    echo "torch present"
  else
    run "$VPY" -m pip install torch
    if [ "$MODE" = install ] && ! vimport torch; then
      echo "WARNING: PyPI torch does not import; trying $TORCH_INDEX_URL" >&2
      run "$VPY" -m pip install torch --index-url "$TORCH_INDEX_URL"
    fi
  fi

  echo "== 4. Requirements"
  NEED=()
  for pair in $PACKAGES; do
    if vimport "${pair#*:}"; then echo "${pair%%:*}: present"; else NEED+=("${pair%%:*}"); fi
  done
  if [ "${#NEED[@]}" -gt 0 ]; then run "$VPY" -m pip install "${NEED[@]}"; fi

  echo "== 5. Unit tests"
  if [ "$TESTS" = 0 ]; then echo "skipped (--no-tests)"; else run "$VPY" -m unittest discover -s tests; fi
fi

echo "== Report"
if [ "$VENV_OK" = 1 ]; then
  "$VPY" - <<'PY' || true
import importlib
for m in ("torch", "onnxruntime", "onnx", "numpy", "h5py", "yaml"):
    try:
        mod = importlib.import_module(m)
        print(f"{m:12s} {getattr(mod, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"{m:12s} MISSING ({e.__class__.__name__})")
try:
    import onnxruntime as ort
    print("ort providers:", ort.get_available_providers())
except Exception:  # noqa: BLE001
    pass
PY
else
  echo "venv: not present, nothing to report from it"
fi

if [ "$MODE" = check ]; then
  if [ "$IS_PI" = 0 ]; then echo "check: NOT A RASPBERRY PI 5 (report only)"; exit 0; fi
  if [ "$VENV_OK" = 1 ] && "$VPY" -c "import torch, onnxruntime, numpy, yaml, h5py, onnx" 2>/dev/null; then
    echo "check: ready"; exit 0
  fi
  echo "check: NOT READY: run scripts/setup_pi5.sh (or queue job:pi5_setup on the Orin)"; exit 1
fi
if [ "$MODE" = dry ]; then echo "dry run: nothing was installed, created or written."; fi
echo "Next: $VPY -m latmpc.timing.cli --backend onnxruntime --device pi5 --help"
