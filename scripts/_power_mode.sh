# Sourced by run_timing_card.sh and run_live_check.sh (Orin bring-up kit): read, switch and restore the power mode.
# The caller sets DRY, JC and MODES and defines run(). pm_init reads the original mode and installs the
# restore trap; pm_enter_mode <id> switches, settles, pins jetson_clocks if asked and sets NAME and LABEL.
# VERIFY on the device: nvpmodel -q output format, `jetson_clocks --store/--restore`.

pm_init() {        # read-only; skipped in --dry-run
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
    # Never switch power modes if we cannot put the board back afterwards (found in review).
    echo "ERROR: could not read the current power mode from 'nvpmodel -q', so it could not be restored." >&2
    echo "       Run 'sudo nvpmodel -q' yourself, then rerun with --modes, or omit --modes to stay in the current mode." >&2
    exit 2
  fi
  JC_STORE="$(mktemp -u /tmp/latmpc_jc_XXXXXX 2>/dev/null || echo /tmp/latmpc_jc_store)"
  trap pm_restore EXIT
  trap 'exit 130' INT TERM
}

pm_restore() {
  local rc=$?
  if [ "$DRY" = 0 ]; then
    if [ "$JC_ON" = 1 ]; then
      echo "restoring jetson_clocks state"; sudo jetson_clocks --restore "$JC_STORE" || echo "WARNING: jetson_clocks restore failed (VERIFY)" >&2
    fi
    if [ "$CHANGED" = 1 ] && [ -n "$ORIG_ID" ]; then
      echo "restoring power mode $ORIG_ID ($ORIG_NAME)"
      sudo nvpmodel -m "$ORIG_ID" || echo "WARNING: could not restore power mode $ORIG_ID; run: sudo nvpmodel -m $ORIG_ID" >&2
    fi
  fi
  exit $rc
}

pm_enter_mode() {  # mode id (or "current")
  local m="$1"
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
    if [ "$JC_STORED" = 0 ]; then    # store the un-pinned state ONCE (found in review)
      run sudo jetson_clocks --store "$JC_STORE"; JC_STORED=1
    fi
    JC_ON=1                         # set before the call
    run sudo jetson_clocks
    LABEL="${NAME}+jetson_clocks"
  else
    LABEL="$NAME"
  fi
}
