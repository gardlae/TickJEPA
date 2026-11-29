#!/usr/bin/env bash
# Orin bring-up kit: record the whole Orin timing card (HARDWARE-RUNBOOK steps 2-6) with one command.
#
#   scripts/run_timing_card.sh --dry-run                       # print the plan, run nothing, no sudo
#   scripts/run_timing_card.sh                                 # current power mode only
#   scripts/run_timing_card.sh --modes "<id> <id>"             # IDs from `python3 -m latmpc.timing.doctor`
#   scripts/run_timing_card.sh --precisions "fp32 fp16 int8" --S "128 256 512 1024" --U "10 20"
#   scripts/run_timing_card.sh --modes "<id>" --model jepa_p2          # the P2-prober JEPA (untrained)
#
# Per mode: sudo nvpmodel -m <id>, settle, idle baseline, torch-cuda rollout + plan, TensorRT
# rollout (int8 only if calibration files exist). Traces: traces/<device>/mode<id>/, rows: manifest.csv.
# --model (jepa, the default, or jepa_p2) is passed to latmpc.timing.cli. A non-default model's timing
# traces go to traces/<device>/mode<id>/<model>/ (the idle baseline and run_info.txt stay in the mode dir),
# so the skip check below never mistakes one model's traces for another's.
# --planner cpp (the planner-stack factor): instead of the torch-cuda / TensorRT cells, time the C++ MPPI step (latmpc_cpp, CPU):
#   python3 -m latmpc.timing.cli --backend torch-cpu --model exact --exact-dt-sim 0.025 --what plan --planner cpp
# per mode and U (fp32 only; the idle baseline as usual). Traces: traces/<device>/mode<id>/cpp/; rows carry
# planner=cpp. Needs the module built (cpp/README.md); refused with --model jepa_p2 (learned models need a C++ TensorRT runner, not built yet).
# The default (--planner python) runs exactly the cells it ran before.
# Resumable: a cell whose trace file exists is skipped (and said so); delete the trace to redo it.
# The original power mode is restored on exit (trap), also after Ctrl-C or an error.
# Never touches the fan. jetson_clocks only with --jetson-clocks (then recorded in the mode label
# "<name>+jetson_clocks" and in <mode dir>/run_info.txt).
#
# Written without a device. VERIFY on the device: nvpmodel -q output format, `jetson_clocks --store/--restore`,
# that `sudo nvpmodel -m` needs no reboot or prompt. Nothing here commits or pushes.
set -euo pipefail
. "$(dirname "$0")/_power_mode.sh"   # before the cd: found however the script is invoked
cd "$(dirname "$0")/.."

PY="${PY:-$(if [ -n "${VIRTUAL_ENV:-}" ]; then echo "$VIRTUAL_ENV/bin/python"; elif [ -x "$PWD/.venv/bin/python" ]; then echo "$PWD/.venv/bin/python"; elif [ -x "$PWD/.venv-orin/bin/python" ]; then echo "$PWD/.venv-orin/bin/python"; elif [ -x "$HOME/.venv-youonai/bin/python" ]; then echo "$HOME/.venv-youonai/bin/python"; else echo python3; fi)}"
DRY=0
MODES=""
PRECISIONS="fp32 fp16 int8"
S_LIST="128 256 512 1024"
U_LIST="10 15 20"
DEVICE="orin-nano"
JC=0
MANIFEST="manifest.csv"
TRACES="traces"
SETTLE=30
IDLE_S=60
CALIB="runs/calib/smoke"       # prefix; per U: ${CALIB}_U<U>.{x_hist,a_hist,a_fut}.npy
SKIP_DOCTOR=0
MODEL="jepa"
PLANNER="python"
CPP_DT_SIM="0.025"             # the closed loop's model_dt_sim (configs/episode_smoke.yaml, prereg base)

usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --modes) MODES="$2"; shift ;;
    --precisions) PRECISIONS="$2"; shift ;;
    --S) S_LIST="$2"; shift ;;
    --U) U_LIST="$2"; shift ;;
    --device-label) DEVICE="$2"; shift ;;
    --jetson-clocks) JC=1 ;;
    --manifest) MANIFEST="$2"; shift ;;
    --traces-dir) TRACES="$2"; shift ;;
    --settle) SETTLE="$2"; shift ;;
    --idle-seconds) IDLE_S="$2"; shift ;;
    --calib-prefix) CALIB="$2"; shift ;;
    --skip-doctor) SKIP_DOCTOR=1 ;;
    --model) MODEL="$2"; shift ;;
    --planner) PLANNER="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
case "$MODEL" in
  jepa|jepa_p2) ;;
  *) echo "unknown --model: $MODEL (jepa or jepa_p2)" >&2; exit 2 ;;
esac
case "$PLANNER" in
  python|cpp) ;;
  *) echo "unknown --planner: $PLANNER (python or cpp)" >&2; exit 2 ;;
esac
if [ "$PLANNER" = cpp ] && [ "$MODEL" != jepa ]; then
  echo "--planner cpp times the exact model only (learned models need a C++ TensorRT runner, not built yet); drop --model" >&2
  exit 2
fi
MODEL_ARGS=(); MSUB=""
if [ "$MODEL" != jepa ]; then MODEL_ARGS=(--model "$MODEL"); MSUB="/$MODEL"; fi
if [ "$PLANNER" = cpp ]; then MSUB="/cpp"; fi

run() {            # print every command; execute unless --dry-run
  echo "+ $*"
  if [ "$DRY" = 0 ]; then "$@"; fi
}

pm_init                # the current power mode, the refusal and the restore trap (_power_mode.sh)

PLAN_MODEL="$MODEL"; if [ "$PLANNER" = cpp ]; then PLAN_MODEL="exact"; fi
echo "== plan: device=$DEVICE planner=$PLANNER model=$PLAN_MODEL modes=[$MODES] precisions=[$PRECISIONS] S=[$S_LIST] U=[$U_LIST] jetson_clocks=$JC dry_run=$DRY"
echo "   original power mode: ${ORIG_ID:-unknown} (${ORIG_NAME:-unknown}); restored on exit by a trap"
echo "   manifest=$MANIFEST traces=$TRACES/$DEVICE/mode<id>[_jc]$MSUB/ ; the fan is never touched"
echo "   idle baselines assume nothing else is running on the board: stop other jobs first"

# ---- 1. doctor
if [ "$SKIP_DOCTOR" = 1 ]; then echo "(doctor skipped)"; else
  if [ "$DRY" = 1 ]; then echo "+ $PY -m latmpc.timing.doctor"; else
    "$PY" -m latmpc.timing.doctor || { echo "doctor reported FAIL: fix the items above or pass --skip-doctor" >&2; exit 1; }
  fi
fi

FAILED=()

cell_group() {     # backend precision what U
  local backend="$1" prec="$2" what="$3" U="$4" S missing=()
  for S in $S_LIST; do
    if compgen -G "$TDIR/timing_${what}_${backend}_${prec}_S${S}_U${U}_*.csv" >/dev/null; then
      echo "skip (trace exists): $backend $prec $what S=$S U=$U"
    else
      missing+=("$S")
    fi
  done
  [ "${#missing[@]}" -gt 0 ] || return 0
  local extra=()
  if [ "$prec" = int8 ]; then extra=(--calib "${CALIB}_U${U}"); fi
  run "$PY" -m latmpc.timing.cli --backend "$backend" --precision "$prec" --what "$what" \
      --device "$DEVICE" --device-mode "$LABEL" --S "${missing[@]}" --U "$U" \
      --out-dir "$TDIR" --manifest "$MANIFEST" --work-dir runs/export ${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"} \
      ${extra[@]+"${extra[@]}"}
}

try_group() {
  if ! cell_group "$@"; then FAILED+=("$*"); echo "FAILED cell group: $*" >&2; fi
}

cpp_group() {      # U: the C++ MPPI step on the CPU (--planner cpp)
  local U="$1" S missing=()
  for S in $S_LIST; do
    if compgen -G "$TDIR/timing_plan_cpp_torch-cpu_fp32_S${S}_U${U}_*.csv" >/dev/null; then
      echo "skip (trace exists): cpp torch-cpu fp32 plan S=$S U=$U"
    else
      missing+=("$S")
    fi
  done
  [ "${#missing[@]}" -gt 0 ] || return 0
  run "$PY" -m latmpc.timing.cli --backend torch-cpu --precision fp32 --what plan --planner cpp --model exact \
      --exact-dt-sim "$CPP_DT_SIM" --device "$DEVICE" --device-mode "$LABEL" --S "${missing[@]}" --U "$U" \
      --out-dir "$TDIR" --manifest "$MANIFEST" --work-dir runs/export
}

has_prec() { case " $PRECISIONS " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }

for m in $MODES; do
  pm_enter_mode "$m"
  MDIR="$TRACES/$DEVICE/mode$m$JCSUF"
  TDIR="$MDIR$MSUB"                 # timing traces of this model (= MDIR for the default jepa)
  run mkdir -p "$TDIR"
  if [ "$DRY" = 0 ]; then
    { echo "time=$(date -Is)"; echo "mode_id=$m"; echo "mode_name=$NAME"; echo "jetson_clocks=$JC";
      echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"; echo "settle_s=$SETTLE"; echo "model=$PLAN_MODEL";
      echo "planner=$PLANNER"; } >> "$MDIR/run_info.txt"
  fi

  # idle baseline
  if compgen -G "$MDIR/idle_*.csv" >/dev/null; then echo "skip (trace exists): idle baseline"; else
    run "$PY" -m latmpc.timing.idle --seconds "$IDLE_S" --device "$DEVICE" --device-mode "$LABEL" \
        --out-dir "$MDIR" --manifest "$MANIFEST" || FAILED+=("idle mode $m")
  fi

  if [ "$PLANNER" = cpp ]; then
    if [ "$PRECISIONS" != fp32 ]; then echo "--planner cpp: fp32 only (precisions [$PRECISIONS] ignored)"; fi
    for U in $U_LIST; do
      if ! cpp_group "$U"; then FAILED+=("cpp plan U=$U"); echo "FAILED cell group: cpp plan U=$U" >&2; fi
    done
    continue
  fi
  for U in $U_LIST; do
    for what in rollout plan; do
      for prec in fp32 fp16; do
        has_prec "$prec" && try_group torch-cuda "$prec" "$what" "$U"
      done
      for prec in fp32 fp16 int8; do
        has_prec "$prec" || continue
        if [ "$prec" = int8 ] && [ "$DRY" = 0 ] && [ ! -f "${CALIB}_U${U}.x_hist.npy" ]; then
          echo "skip int8 U=$U: no calibration files ${CALIB}_U${U}.*.npy. Make them with:"
          echo "    $PY -m latmpc.data.gen --config configs/data_smoke.yaml   # ~10 min, or copy runs/data/*.h5 from the laptop"
          echo "    $PY -m latmpc.export.calib --h5 \$(ls -t runs/data/*.h5 | head -n1) --U $U --n 1024 --seed 0 --out $CALIB"
          continue
        fi
        try_group tensorrt "$prec" "$what" "$U"
      done
    done
  done
done

echo
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "== INCOMPLETE: ${#FAILED[@]} failed step(s); re-run the same command to resume:"
  printf '   - %s\n' "${FAILED[@]}"
fi
echo "== summary table"
if [ "$MODEL" = jepa ]; then
  run "$PY" -m latmpc.analysis.timing_card --manifest "$MANIFEST" --device "$DEVICE" --out runs/timing_card/ || true
else
  # The card's cell key has no model, so a $MODEL run would overwrite the
  # default jepa cells. Skipped until timing_card.py keys cells by model.
  echo "   skipped for --model $MODEL (the shared card is keyed without the model)"
fi
echo
echo "== when you are happy, commit the card yourself (NOT run by this script):"
echo "   git add manifest.csv $TRACES/"
echo "   git commit -m \"Orin timing card\""
echo "   git push"
[ "${#FAILED[@]}" -eq 0 ]
