#!/usr/bin/env bash
# Orin bring-up kit: check the 100 Hz closed loop LIVE on the Orin (evidence for gate G2; this script makes
# NO pass/fail judgement, it prints the numbers).
#
#   scripts/run_live_check.sh --dry-run                    # print the plan, run nothing, no sudo
#   scripts/run_live_check.sh                              # current power mode, S in 128 256 512
#   scripts/run_live_check.sh --modes "<id> <id>" --S "128 256 512" --seeds "0 1 2"
#
# Per mode: (switch + settle), then configs/orin/live_exact.yaml (LIVE clock, CUDA, exact model,
# Fixed(S, U=10), ~10 s) at each S. Appends one `episode` row per run to manifest.csv and keeps the
# per-tick log in traces/<device>/mode<id>/live/S<S>/seed<seed>/. Resumable: an existing log is
# skipped unless --force. The original power mode is restored on exit (trap). Fan untouched;
# jetson_clocks only with --jetson-clocks (recorded in the mode label). Nothing is committed.
#
# Written without a device. VERIFY on the device: the plant process keeps 1 ms ticks with the
# pinning in the config (check `sim_overruns` in the log line), nvpmodel -q format.
set -euo pipefail
. "$(dirname "$0")/_power_mode.sh"   # before the cd: found however the script is invoked
cd "$(dirname "$0")/.."

PY="${PY:-$(if [ -n "${VIRTUAL_ENV:-}" ]; then echo "$VIRTUAL_ENV/bin/python"; elif [ -x "$PWD/.venv/bin/python" ]; then echo "$PWD/.venv/bin/python"; elif [ -x "$PWD/.venv-orin/bin/python" ]; then echo "$PWD/.venv-orin/bin/python"; elif [ -x "$HOME/.venv-youonai/bin/python" ]; then echo "$HOME/.venv-youonai/bin/python"; else echo python3; fi)}"
DRY=0
MODES=""
S_LIST="128 256 512"
SEEDS="0"
DEVICE="orin-nano"
CONFIG="configs/orin/live_exact.yaml"
MANIFEST="manifest.csv"
TRACES="traces"
SETTLE=30
JC=0
FORCE=0

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --modes) MODES="$2"; shift ;;
    --S) S_LIST="$2"; shift ;;
    --seeds) SEEDS="$2"; shift ;;
    --device-label) DEVICE="$2"; shift ;;
    --config) CONFIG="$2"; shift ;;
    --manifest) MANIFEST="$2"; shift ;;
    --traces-dir) TRACES="$2"; shift ;;
    --settle) SETTLE="$2"; shift ;;
    --jetson-clocks) JC=1 ;;
    --force) FORCE=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

run() { echo "+ $*"; if [ "$DRY" = 0 ]; then "$@"; fi; }

pm_init                # the current power mode, the refusal and the restore trap (_power_mode.sh)

echo "== plan: device=$DEVICE modes=[$MODES] S=[$S_LIST] seeds=[$SEEDS] config=$CONFIG dry_run=$DRY"
echo "   original power mode: ${ORIG_ID:-unknown} (${ORIG_NAME:-unknown}); restored on exit by a trap"
echo "   no G2 judgement is made here; the table below is evidence only"

FAILED=()

for m in $MODES; do
  pm_enter_mode "$m"
  for S in $S_LIST; do
    for seed in $SEEDS; do
      LDIR="$TRACES/$DEVICE/mode$m$JCSUF/live/S$S/seed$seed"
      if [ "$FORCE" = 0 ] && compgen -G "$LDIR/*.csv" >/dev/null; then
        echo "skip (log exists, use --force to redo): mode $m S=$S seed=$seed"; continue
      fi
      run mkdir -p "$LDIR"
      if ! run "$PY" -m latmpc.runtime.loop --config "$CONFIG" --manifest "$MANIFEST" --log-dir "$LDIR" \
            --set "policy.S=$S" --set "mppi.S=$S" --set "seed=$seed" --set "device_name=\"$DEVICE\"" \
            --set "device_mode=\"$LABEL\""; then
        FAILED+=("mode $m S=$S seed=$seed"); echo "FAILED: mode $m S=$S seed=$seed" >&2
      fi
    done
  done
done

echo
echo "== G2 evidence (LIVE episode rows of $DEVICE under $TRACES/$DEVICE/): miss rate, Lambda, stale_frac, RMSE per S"
run "$PY" -m latmpc.analysis.timing_card --live --manifest "$MANIFEST" --device "$DEVICE" \
    --trace-prefix "$TRACES/$DEVICE/" || true
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "== INCOMPLETE: re-run the same command to resume:"; printf '   - %s\n' "${FAILED[@]}"
fi
echo
echo "== commit yourself when happy (NOT run by this script):"
echo "   git add manifest.csv $TRACES/"
echo "   git commit -m \"Orin LIVE check\""
echo "   git push"
[ "${#FAILED[@]}" -eq 0 ]
