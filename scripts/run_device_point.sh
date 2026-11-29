#!/usr/bin/env bash
# Device point, protocol devpoint-v0 (V2 sprint, 2026-11-13): the SAME measurement on every compute
# unit, so that points from different devices can share one (B, Lambda, m) plot.
#
#   scripts/run_device_point.sh --device-label rtx5080 --dry-run          # print the plan, run nothing
#   scripts/run_device_point.sh --device-label rtx5080                    # GPU if torch sees one, else CPU
#   scripts/run_device_point.sh --device-label orin-nano-cpu --torch-device cpu
#   scripts/run_device_point.sh --device-label pi5 --skip-tests
#
# Steps (each resumable: a cell whose trace or log exists is skipped; delete the file to redo it):
#   1. unit tests (skip with --skip-tests); a failure is reported and written to run_info.txt.
#   2. timing: the trained-size JEPA with the P2 prober (rollout and whole plan) and the exact model
#      (plan, at the LIVE substep), on the torch backend of --torch-device, over --timing-S x --U.
#      On cuda also fp16. On cpu also onnxruntime (rollout). The timing S list covers every LIVE S,
#      so each LIVE cell has a `what=plan` trace of its own device and model to REPLAY.
#   3. LIVE closed loop, 10 s each: --models x --S x --seeds (24 episodes), Fixed(S, U = 10), from
#      configs/orin/live_exact.yaml with the exact model's substep pinned to 0.025 s on every device
#      (the value of the cloud-x86 rows Q-018), reference 0, the config's MPPI settings and its
#      10 ms deadline. jepa_p2 plans with --ckpt through plain torch (no TensorRT; the Orin's
#      engines are run_timing_card.sh / run_live_check.sh).
#      One deadline only: under a Fixed policy the deadline does not change what the loop does, it
#      only relabels misses, so a second deadline would be the same run counted twice. --deadlines
#      exists for a later Anytime protocol.
# Every LIVE row's notes carry `protocol=devpoint-v0; model_dt_sim=...; torch_device=...; ckpt=...`,
# so these rows can be told from run_live_check.sh rows under the same device label.
# One compute unit per label: for a GPU box's CPU, run again with --torch-device cpu and its own label.
# Traces: traces/<label>/<mode>/{timing/<model>,live/<model>/S<S>/dl<ms>/seed<s>}/, rows: manifest.csv.
# Nothing is committed or pushed; the last lines print the git commands.
# Never switches power modes, never calls sudo. --mode-label is a label only (default: the nvpmodel
# name if the board has one, else "default").
# Clocks (D-053 b, 2026-11-15): rows are recorded at fixed clocks (Jetson: `sudo jetson_clocks` first; other
# Linux: the `performance` governor). `python3 -m latmpc.clocks` reads the state; it goes into run_info.txt and
# every LIVE row's notes (`clocks=fixed|scaling|unknown`), and a default mode label gets the suffix `-jc` (Jetson)
# or `-perf` when the clocks are fixed, so fixed- and scaling-clock rows never share a cell. Scaling clocks only
# warn; --require-fixed-clocks stops instead. A given --mode-label is kept as it is.
#
# These rows are a shakedown before PREREG.md is frozen: exploratory, never pooled into the
# confirmatory sweep (D-046).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-$(if [ -n "${VIRTUAL_ENV:-}" ]; then echo "$VIRTUAL_ENV/bin/python"; elif [ -x "$PWD/.venv/bin/python" ]; then echo "$PWD/.venv/bin/python"; elif [ -x "$PWD/.venv-orin/bin/python" ]; then echo "$PWD/.venv-orin/bin/python"; elif [ -x "$HOME/.venv-youonai/bin/python" ]; then echo "$HOME/.venv-youonai/bin/python"; else echo python3; fi)}"
PROTOCOL="devpoint-v0"
EXACT_DT="0.025"     # the exact model's substep, in the timing cells and in LIVE alike
DRY=0
DEVICE=""
TDEV=""
MODE=""
S_LIST="64 128 256 512"
TIMING_S=""
U_LIST="10 15 20"
DEADLINES="0.01"
SEEDS="0 1 2"
MODELS="exact jepa_p2"
CKPT="weights/ckpt/g1long-jepa_p2-s0.pt"
T_S="10.0"
SIM_CPUS=""; CTRL_CPUS=""
MANIFEST="manifest.csv"
TRACES="traces"
SKIP_TESTS=0; SKIP_TIMING=0; SKIP_LIVE=0
REQ_CLK=0
CLK_ROOT="${LATMPC_SYSFS_ROOT:-/}"   # tests point it at a fake sysfs
N_REPS=""

cpus_arg() { if [[ "$1" =~ ^[0-9]+(,[0-9]+)*$ ]]; then echo "[$1]"; else echo "$1"; fi; }
usage() { sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --device-label) DEVICE="$2"; shift ;;
    --torch-device) TDEV="$2"; shift ;;
    --mode-label) MODE="$2"; shift ;;
    --S) S_LIST="${2//,/ }"; shift ;;            # lists: spaces or commas ("64 128" or 64,128)
    --timing-S) TIMING_S="${2//,/ }"; shift ;;
    --U) U_LIST="${2//,/ }"; shift ;;
    --deadlines) DEADLINES="${2//,/ }"; shift ;;
    --seeds) SEEDS="${2//,/ }"; shift ;;
    --models) MODELS="${2//,/ }"; shift ;;
    --ckpt) CKPT="$2"; shift ;;
    --T) T_S="$2"; shift ;;
    --sim-cpus) SIM_CPUS="$(cpus_arg "$2")"; shift ;;      # 4,5 | "[4, 5]" | null
    --ctrl-cpus) CTRL_CPUS="$(cpus_arg "$2")"; shift ;;
    --n-reps) N_REPS="$2"; shift ;;
    --manifest) MANIFEST="$2"; shift ;;
    --traces-dir) TRACES="$2"; shift ;;
    --skip-tests) SKIP_TESTS=1 ;;
    --skip-timing) SKIP_TIMING=1 ;;
    --skip-live) SKIP_LIVE=1 ;;
    --require-fixed-clocks) REQ_CLK=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

[[ "$DEVICE" =~ ^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$ ]] || { echo "--device-label is required (letters, digits, _ . + -), e.g. rtx5080, pi5, orin-nano-cpu" >&2; exit 2; }
for m in $MODELS; do
  case "$m" in exact|jepa_p2) ;; *) echo "unknown model in --models: $m (exact, jepa_p2)" >&2; exit 2 ;; esac
done

if [ -z "$TDEV" ]; then
  TDEV="$("$PY" -c 'import torch; print("cuda" if torch.cuda.is_available() else "cpu")')"
fi
case "$TDEV" in
  cuda) BACKEND="torch-cuda"; PRECS="fp32 fp16"; : "${TIMING_S:=64 128 256 512 1024}" ;;
  cpu)  BACKEND="torch-cpu";  PRECS="fp32";      : "${TIMING_S:=64 128 256 512}" ;;
  *) echo "--torch-device must be cpu or cuda" >&2; exit 2 ;;
esac
if [ "$TDEV" = cuda ] && [ "$DRY" = 0 ]; then
  "$PY" -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)' \
    || { echo "torch cannot see a CUDA device: fix the install or pass --torch-device cpu" >&2; exit 1; }
fi

MODE_AUTO=0
if [ -z "$MODE" ]; then
  MODE_AUTO=1; MODE="default"
  if command -v nvpmodel >/dev/null 2>&1; then
    n="$(nvpmodel -q 2>/dev/null | sed -n 's/^NV Power Mode: *//p' | head -n1 || true)"
    [ -n "$n" ] && MODE="$n"
  fi
fi

# Clocks (D-053 b; header). On the Orin at default clocks the GPU sat at 306 MHz and the CPU at 730 MHz between
# replans: the graphs plan took 15-25 ms, 6-9 ms after jetson_clocks (results/diagnostics/trt-stages-2026-11-15/).
CLK_INFO="$("$PY" -m latmpc.clocks --root "$CLK_ROOT" 2>/dev/null || echo "clocks=unknown")"
CLOCKS="$(printf '%s\n' "$CLK_INFO" | sed -n 's/^clocks=//p')"; : "${CLOCKS:=unknown}"
CLK_TAG="$(printf '%s\n' "$CLK_INFO" | sed -n 's/^clock_tag=//p')"
if [ "$MODE_AUTO" = 1 ] && [ -n "$CLK_TAG" ]; then MODE="$MODE-$CLK_TAG"; fi
if [ "$CLOCKS" != fixed ]; then
  echo "WARNING: clocks=$CLOCKS. D-053 records at fixed clocks: on a Jetson run 'sudo jetson_clocks' first," >&2
  echo "         elsewhere set the 'performance' CPU governor (cloud VMs: unknown, say so when reporting)." >&2
  if [ "$REQ_CLK" = 1 ] && [ "$DRY" = 0 ]; then echo "--require-fixed-clocks: stopping before any step" >&2; exit 2; fi
fi
[[ "$MODE" =~ ^[A-Za-z0-9][A-Za-z0-9_.+-]{0,63}$ ]] || { echo "bad --mode-label: $MODE" >&2; exit 2; }

# CPU pinning for the LIVE loop: the plant gets its own cores so its 1 ms ticks are not preempted.
NPROC="$(nproc --all 2>/dev/null || echo 1)"   # --all: plain nproc follows OMP_NUM_THREADS
if [ -z "$SIM_CPUS" ] && [ -z "$CTRL_CPUS" ]; then
  if [ "$NPROC" -ge 6 ]; then SIM_CPUS="[4, 5]"; CTRL_CPUS="[0, 1, 2, 3]"
  elif [ "$NPROC" -ge 4 ]; then SIM_CPUS="[3]"; CTRL_CPUS="[0, 1, 2]"
  else SIM_CPUS="null"; CTRL_CPUS="null"; fi
fi
: "${SIM_CPUS:=null}"; : "${CTRL_CPUS:=null}"

# Threads: one OpenMP thread per controller CPU unless OMP_NUM_THREADS is set (2026-11-14). The loop's
# torch.set_num_threads(len(ctrl_cpus)) alone was not enough: the Pi 5 with the variable unset planned
# JEPA-P2 in 80-95 ms LIVE, with OMP_NUM_THREADS=3 in 20-46 ms (traces/pi5/{default,omp3}). Exported here,
# so the timing step uses the LIVE thread count too.
OMP_SOURCE="environment"
if [ -z "${OMP_NUM_THREADS:-}" ]; then
  N_CTRL="$(printf '%s\n' "$CTRL_CPUS" | { grep -o '[0-9]\+' || true; } | wc -l | tr -d ' ')"
  if [ "$N_CTRL" -gt 0 ]; then export OMP_NUM_THREADS="$N_CTRL"; OMP_SOURCE="controller CPUs"
  else OMP_SOURCE="unset, no controller pinning"; fi
fi

MDIR="$TRACES/$DEVICE/$MODE"
run() { echo "+ $*"; if [ "$DRY" = 0 ]; then "$@"; fi; }
FAILED=()

echo "== $PROTOCOL: device=$DEVICE mode=$MODE torch-device=$TDEV backend=$BACKEND dry_run=$DRY"
echo "   timing: S=[$TIMING_S] U=[$U_LIST] precisions=[$PRECS]"
echo "   LIVE:   models=[$MODELS] S=[$S_LIST] deadlines=[$DEADLINES] seeds=[$SEEDS] T=${T_S}s, exact substep ${EXACT_DT}s"
echo "   pinning: plant on $SIM_CPUS, controller on $CTRL_CPUS ($NPROC cores); threads: ${OMP_NUM_THREADS:-library default} ($OMP_SOURCE)"
echo "   clocks: $CLOCKS ($(printf '%s\n' "$CLK_INFO" | sed -n 's/^cpu_governors=//p'))"
echo "   traces under $MDIR/, rows appended to $MANIFEST"

if [ "$DRY" = 0 ]; then
  mkdir -p "$MDIR"
  { echo "--- $(date -Is)"; echo "protocol=$PROTOCOL"; echo "device=$DEVICE"; echo "mode=$MODE"
    echo "torch_device=$TDEV"; echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "nproc=$NPROC"; echo "omp_num_threads=${OMP_NUM_THREADS:-}"; echo "omp_num_threads_source=$OMP_SOURCE"; echo "sim_cpus=$SIM_CPUS"; echo "ctrl_cpus=$CTRL_CPUS"
    echo "uname=$(uname -srm)"
    printf '%s\n' "$CLK_INFO"
    "$PY" - <<'EOF' || true
import platform, sys
print("python=" + platform.python_version())
try:
    import torch
    print("torch=" + torch.__version__)
    print("cuda=" + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"))
except Exception as e:  # noqa: BLE001
    print(f"torch=missing ({e})")
try:
    import onnxruntime
    print("onnxruntime=" + onnxruntime.__version__)
except Exception:  # noqa: BLE001
    print("onnxruntime=missing")
EOF
    grep -m1 'model name' /proc/cpuinfo 2>/dev/null | sed 's/.*: */cpu=/' || true
  } >> "$MDIR/run_info.txt"
fi

# ---- 1. unit tests
if [ "$SKIP_TESTS" = 1 ]; then echo; echo "(unit tests skipped)"; else
  echo; echo "=== 1. unit tests"
  if [ "$DRY" = 1 ]; then echo "+ $PY -m unittest discover -s tests"; else
    if "$PY" -m unittest discover -s tests 2>&1 | tail -n 5; then echo "tests=ok" >> "$MDIR/run_info.txt"
    else echo "tests=FAILED" >> "$MDIR/run_info.txt"; FAILED+=("unit tests"); echo "UNIT TESTS FAILED: continuing, but say so when you report these rows" >&2; fi
  fi
fi

# ---- 2. timing
timing_group() {   # backend precision what model U S-list
  local backend="$1" prec="$2" what="$3" model="$4" U="$5" S missing=()
  local tdir="$MDIR/timing/$model"
  for S in $6; do
    if compgen -G "$tdir/timing_${what}_${backend}_${prec}_S${S}_U${U}_*.csv" >/dev/null; then
      echo "skip (trace exists): $backend $prec $what $model S=$S U=$U"
    else missing+=("$S"); fi
  done
  [ "${#missing[@]}" -gt 0 ] || return 0
  local extra=(); [ -z "$N_REPS" ] || extra=(--n-reps "$N_REPS")
  [ "$model" != exact ] || extra+=(--exact-dt-sim "$EXACT_DT")
  run mkdir -p "$tdir"
  run "$PY" -m latmpc.timing.cli --backend "$backend" --precision "$prec" --what "$what" --model "$model" \
      --device "$DEVICE" --device-mode "$MODE" --S "${missing[@]}" --U "$U" \
      --out-dir "$tdir" --manifest "$MANIFEST" --work-dir runs/export ${extra[@]+"${extra[@]}"} \
    || { FAILED+=("timing $backend $prec $what $model U=$U"); echo "FAILED: timing $backend $prec $what $model U=$U" >&2; }
}

if [ "$SKIP_TIMING" = 1 ]; then echo; echo "(timing skipped)"; else
  echo; echo "=== 2. timing"
  for U in $U_LIST; do
    for prec in $PRECS; do
      timing_group "$BACKEND" "$prec" rollout jepa_p2 "$U" "$TIMING_S"
      timing_group "$BACKEND" "$prec" plan jepa_p2 "$U" "$TIMING_S"
    done
    timing_group "$BACKEND" fp32 plan exact "$U" "$TIMING_S"
    if [ "$TDEV" = cpu ]; then timing_group onnxruntime fp32 rollout jepa_p2 "$U" "$TIMING_S"; fi
  done
fi

# ---- 3. LIVE closed loop
if [ "$SKIP_LIVE" = 1 ]; then echo; echo "(LIVE skipped)"; else
  echo; echo "=== 3. LIVE closed loop"
  for model in $MODELS; do
    margs=(--set model.kind=exact); ckname="none"
    if [ "$model" = jepa_p2 ]; then
      if [ "$DRY" = 0 ] && [ ! -f "$CKPT" ]; then
        echo "skip jepa_p2: no checkpoint $CKPT" >&2; FAILED+=("LIVE jepa_p2: no checkpoint"); continue
      fi
      margs=(--set model.kind=jepa --set "model.ckpt=$CKPT"); ckname="$(basename "$CKPT" .pt)"
    fi
    for S in $S_LIST; do
      for dl in $DEADLINES; do
        dlms="$(awk -v d="$dl" 'BEGIN { printf "%d", d * 1000 + 0.5 }')"
        for seed in $SEEDS; do
          ldir="$MDIR/live/$model/S$S/dl$dlms/seed$seed"
          # done = a non-empty metrics.json: the loop prints it only after the manifest row is written
          if [ -s "$ldir/metrics.json" ]; then echo "skip (done): $model S=$S deadline=${dlms}ms seed=$seed"; continue; fi
          run mkdir -p "$ldir"
          [ "$DRY" = 1 ] || rm -f "$ldir"/*.csv "$ldir/metrics.json"    # leftovers of an interrupted cell
          echo "+ $PY -m latmpc.runtime.loop [$model S=$S deadline=${dlms}ms seed=$seed] -> $ldir"
          [ "$DRY" = 0 ] || continue
          if ! "$PY" -m latmpc.runtime.loop --config configs/orin/live_exact.yaml --manifest "$MANIFEST" --log-dir "$ldir" \
                --set "name=devpoint_$model" --set "device=$TDEV" --set "device_name=\"$DEVICE\"" --set "device_mode=\"$MODE\"" \
                --set "model_dt_sim=$EXACT_DT" --set "T_s=$T_S" --set "deadline_s=$dl" --set "seed=$seed" \
                --set "notes=\"protocol=$PROTOCOL; model_dt_sim=$EXACT_DT; torch_device=$TDEV; ckpt=$ckname; clocks=$CLOCKS;\"" \
                --set "policy.S=$S" --set "mppi.S=$S" --set "sim_cpus=$SIM_CPUS" --set "ctrl_cpus=$CTRL_CPUS" \
                "${margs[@]}" > "$ldir/metrics.json"; then
            FAILED+=("LIVE $model S=$S dl=${dlms}ms seed=$seed"); echo "FAILED: LIVE $model S=$S dl=${dlms}ms seed=$seed" >&2
            rm -f "$ldir"/*.csv "$ldir/metrics.json"    # a failed cell must not look done
          fi
        done
      done
    done
  done
fi

# ---- summary
if [ "$DRY" = 0 ] && [ -d "$MDIR/live" ]; then
  echo; echo "== LIVE summary (seed means; evidence only, no gate is judged here)"
  "$PY" - "$MDIR/live" <<'EOF' || true
import collections, glob, json, os, sys
root = sys.argv[1]
cells = collections.defaultdict(list)
for p in sorted(glob.glob(os.path.join(root, "*", "S*", "dl*", "seed*", "metrics.json"))):
    model, S, dl = p.split(os.sep)[-5:-2]
    try:
        last = [ln for ln in open(p).read().splitlines() if ln.startswith("{")][-1]
        cells[(model, int(S[1:]), int(dl[2:]))].append(json.loads(last))
    except Exception:  # noqa: BLE001
        pass
print(f"{'model':8} {'S':>5} {'deadline':>9} {'n':>2} {'miss':>6} {'Lambda':>7} {'p50 ms':>7} {'p95 ms':>7} {'rmse m':>7}")
for (model, S, dl), ms in sorted(cells.items()):
    mean = lambda k: sum(float(m[k]) for m in ms) / len(ms)
    print(f"{model:8} {S:5d} {dl:6d} ms {len(ms):2d} {mean('miss_rate'):6.2f} {mean('Lambda'):7.2f} "
          f"{1e3 * mean('p50'):7.2f} {1e3 * mean('p95'):7.2f} {mean('rmse_pos'):7.3f}")
EOF
fi

echo
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "== INCOMPLETE: ${#FAILED[@]} failed step(s); re-run the same command to resume:"
  printf '   - %s\n' "${FAILED[@]}"
fi
echo "== next: turn the LIVE episodes into an in-loop trace (README, \"Test your own computer\"):"
echo "   python -m latmpc.timing.from_live --device $DEVICE --model exact --S <one of: $S_LIST>"

echo "   then replay that trace with the REPLAY clock (README)"
[ "${#FAILED[@]}" -eq 0 ]
