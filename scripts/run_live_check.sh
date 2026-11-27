#!/usr/bin/env bash
# L-10c: check the 100 Hz closed loop LIVE on the Orin (evidence for gate G2; this script makes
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
cd "$(dirname "$0")/.."

PY="${PY:-$(if [ -n "${VIRTUAL_ENV:-}" ]; then echo "$VIRTUAL_ENV/bin/python"; elif [ -x "$PWD/.venv/bin/python" ]; then echo "$PWD/.venv/bin/python"; else echo python3; fi)}"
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

ORIG_ID=""; ORIG_NAME=""
if [ "$DRY" = 0 ] && command -v nvpmodel >/dev/null 2>&1; then
  q="$(nvpmodel -q 2>/dev/null || sudo nvpmodel -q 2>/dev/null || true)"   # VERIFY: name line, then ID line
  ORIG_NAME="$(printf '%s\n' "$q" | sed -n 's/^NV Power Mode: *//p' | head -n1)"
  ORIG_ID="$(printf '%s\n' "$q" | grep -E '^[0-9]+$' | tail -n1 || true)"
fi
[ -n "$MODES" ] || MODES="${ORIG_ID:-current}"
CHANGED=0; JC_ON=0; JC_STORED=0
JCSUF=""; if [ "$JC" = 1 ]; then JCSUF="_jc"; fi   # jetson_clocks runs live in their own dirs
CUR_ID="$ORIG_ID"
if [ "$DRY" = 0 ] && [ -z "$ORIG_ID" ] && [ "$MODES" != current ]; then
  # Never switch power modes if we cannot put the board back afterwards (L-10c critic).
  echo "ERROR: could not read the current power mode from 'nvpmodel -q', so it could not be restored." >&2
  echo "       Run 'sudo nvpmodel -q' yourself, then rerun with --modes, or omit --modes to stay in the current mode." >&2
  exit 2
fi
JC_STORE="$(mktemp -u /tmp/latmpc_jc_XXXXXX 2>/dev/null || echo /tmp/latmpc_jc_store)"

restore() {
  local rc=$?
  if [ "$DRY" = 0 ]; then
    if [ "$JC_ON" = 1 ]; then
      sudo jetson_clocks --restore "$JC_STORE" || echo "WARNING: jetson_clocks restore failed (VERIFY)" >&2
    fi
    if [ "$CHANGED" = 1 ] && [ -n "$ORIG_ID" ]; then
      echo "restoring power mode $ORIG_ID ($ORIG_NAME)"
      sudo nvpmodel -m "$ORIG_ID" || echo "WARNING: could not restore power mode $ORIG_ID; run: sudo nvpmodel -m $ORIG_ID" >&2
    fi
  fi
  exit $rc
}
trap restore EXIT
trap 'exit 130' INT TERM

echo "== plan: device=$DEVICE modes=[$MODES] S=[$S_LIST] seeds=[$SEEDS] config=$CONFIG dry_run=$DRY"
echo "   original power mode: ${ORIG_ID:-unknown} (${ORIG_NAME:-unknown}); restored on exit by a trap"
echo "   no G2 judgement is made here; the table below is evidence only"

FAILED=()

for m in $MODES; do
  echo; echo "=== power mode $m"
  if [ "$m" = current ] || [ "$m" = "$CUR_ID" ]; then
    echo "already in this mode: not switching"
  else
    CHANGED=1                       # set before the call: a failed switch is still restored
    run sudo nvpmodel -m "$m"; CUR_ID="$m"
    echo "settling ${SETTLE} s"; run sleep "$SETTLE"
  fi
  if [ "$DRY" = 1 ]; then NAME="<name of mode $m>"; else
    NAME="$(nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: *//p' | head -n1 || true)"; NAME="${NAME:-mode$m}"
  fi
  if [ "$JC" = 1 ]; then
    if [ "$JC_STORED" = 0 ]; then    # store the un-pinned state ONCE (L-10c critic)
      run sudo jetson_clocks --store "$JC_STORE"; JC_STORED=1
    fi
    JC_ON=1                         # set before the call
    run sudo jetson_clocks
    LABEL="${NAME}+jetson_clocks"
  else
    LABEL="$NAME"
  fi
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
echo "   git commit -m \"L-11: Orin LIVE check\""
echo "   git push"
[ "${#FAILED[@]}" -eq 0 ]
