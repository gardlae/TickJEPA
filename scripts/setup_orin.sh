#!/usr/bin/env bash
# Set up latent-mpc on a Jetson Orin Nano (JetPack 6.2.x). Idempotent; safe to re-run. (WP A-03)
#
#   scripts/setup_orin.sh              install: apt prerequisites and cuSPARSELt (sudo, asks once if needed),
#                                venv, torch (+ cuSOLVER 11.7 if needed), onnxruntime-gpu, requirements, unit tests
#   scripts/setup_orin.sh --dry-run    print the plan; installs, creates and writes nothing
#   scripts/setup_orin.sh --check      report versions only: no venv creation, no pip, no apt, no sudo
#   scripts/setup_orin.sh --no-tests   skip the unit tests at the end
#
# Ends by printing the next step: scripts/run_device_point.sh with this venv's python.
#
# DEFAULTS AND SOURCES (items 1-8 accessed 2026-11-11 by the A-03 research pass, whose findings are
# recorded in notes/outputs/projects/latent-mpc-orin/HARDWARE-RUNBOOK.md, "Sources"; the script itself
# was written without a Jetson and without web access). First run on a device 2026-11-14: the Orin Nano of
# the V2 device session, JetPack 6.2.3 (results/logs/orin-nano-window/), which needed manual steps; items
# 9-11, the checksums in item 4 and R36.5 in item 1 fold them in. This version re-ran over that board's venv the
# same day (results/logs/orin-nano-window/setup-pr57/); a fresh board has not been set up with it yet.
#   [verified]   = stated by the cited source as read on 2026-11-11. Sources of the form
#                  forums.developer.nvidia.com/t/... are NVIDIA developer-forum threads (answers by
#                  NVIDIA moderators or users), not product documentation; each is marked [forum].
#   [unverified] = not confirmed; the fallback the script tries is named.
#
# 1. Target platform [verified]: JetPack 6.2 = L4T 36.4.3, CUDA 12.6, TensorRT 10.3.0, cuDNN 9.3;
#    JetPack 6.2.1 = L4T 36.4.4.
#      https://docs.nvidia.com/jetson/jetpack/6.2/release-notes/index.html
#      https://developer.nvidia.com/embedded/jetpack-sdk-62
#      https://developer.nvidia.com/embedded/jetson-linux-r3643
#    JetPack 6.2.3 = L4T R36.5.2 [verified on the V2 board, 2026-11-14: /etc/nv_tegra_release; CUDA 12.6.68,
#    TensorRT 10.3.0, cuDNN 9.3]; other R36.5.x revisions are accepted too [assume].
#    Check: /etc/nv_tegra_release must read R36 with REVISION 4.x (x >= 3) or 5.x; otherwise a WARNING.
# 2. torch [verified]: pip install torch==2.8.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
#    (the sources give `torch==2.8.0 torchvision==0.23.0`; latmpc does not use torchvision, so it
#    is not installed).
#      https://docs.pytorch.org/TensorRT/getting_started/jetpack.html
#      https://forums.developer.nvidia.com/t/difficulties-installing-pytorch-on-jetson-orin-nano/341356 [forum, NVIDIA moderator]
#    Not cu129 / torch 2.9: reported to need libcudss, which JetPack 6.2 lacks (A-03 research
#    note; not re-checked here). Overrides: TORCH_WHEEL_URL (a wheel URL or file; wins),
#    TORCH_INDEX_URL, TORCH_SPEC.
#    Manual fallback [unverified, no file name confirmed]: a JP 6 wheel from NVIDIA's redist tree
#    https://developer.download.nvidia.com/compute/redist/jp/v61/pytorch/ , passed as TORCH_WHEEL_URL.
# 3. Prerequisites [verified]: apt-get install python3-pip libopenblas-dev
#      https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/index.html
#    python3-venv [unverified]: Ubuntu 22.04 needs it for `python3 -m venv`; added to the same apt call.
#    numpy<2 [assume]: the NVIDIA page above pins numpy==1.26.1 for its wheels; we pin <2 on the
#    assumption that the Jetson wheels and the system TensorRT bindings are built against numpy 1.x.
# 4. cuSPARSELt [verified]: if /usr/local/cuda/lib64/libcusparseLt.so is missing, unpack
#      https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-sbsa/libcusparse_lt-linux-sbsa-0.5.2.1-archive.tar.xz
#    and copy its include/ and lib/ into /usr/local/cuda (torch-TensorRT jetpack page, item 2).
#    sha256 [verified 2026-11-14]: the linux-sbsa entry of NVIDIA's redistrib JSON in the same tree,
#      https://developer.download.nvidia.com/compute/cusparselt/redist/redistrib_0.5.2.json
#    checked before anything is copied. CUSPARSELT_ARCHIVE=<file> uses a local copy (offline set-up).
# 5. TensorRT Python [verified: version from the release notes; venv flag from a forum thread]: a JetPack system package, so the venv uses --system-site-packages.
#      https://forums.developer.nvidia.com/t/tensorrt-on-jetson-orin-nano-with-python-3-10/299145 [forum, user fix acknowledged by an NVIDIA moderator]
#    [unverified] its apt name is python3-libnvinfer: tried with apt only if the system python3
#    cannot `import tensorrt`; otherwise a hint is printed (the nvidia-jetpack meta package is not
#    installed automatically, it is large).
#    [unverified] trtexec at /usr/src/tensorrt/bin/trtexec: checked at run time, PATH first.
# 6. onnxruntime-gpu [forum source, version unverified]: same index as torch.
#      https://forums.developer.nvidia.com/t/onnxruntime-for-jetpack-6-2/325234 [forum, NVIDIA moderator; given for the older .dev domain]
#    Not pinned. Fallback: CPU onnxruntime from PyPI (PyPI onnxruntime-gpu has no aarch64 wheels).
#    Overrides: ORT_GPU_WHEEL_URL, ORT_GPU_INDEX_URL, ORT_GPU=0 (CPU only).
# 7. Power modes [verified]: on the Orin Nano, nvpmodel mode 2 = MAXN SUPER, which needs the
#    jetson-orin-nano-devkit-super flash configuration (NVIDIA Technical Blog, "NVIDIA JetPack 6.2
#    Brings Super Mode to NVIDIA Jetson Orin Nano and Jetson Orin NX Modules"). Other IDs are not
#    hard-coded: the script lists /etc/nvpmodel.conf and `nvpmodel -q`. It never changes the mode.
# 8. pyyaml, h5py, onnx from PyPI [unverified]: aarch64 cp310 wheels assumed; if pip has to build
#    h5py from source it needs libhdf5-dev (not installed by this script).
# 9. cuSOLVER >= 11.7 [verified on the V2 board, 2026-11-14: by hand, then this .pth loader in non-login and
#    login shells, results/logs/orin-nano-window/setup-pr57/]: the torch 2.8.0 wheel's torch/lib/libtorch_cuda_linalg.so imports cusolverDnXsyevBatched and
#    its _bufferSize (new in cuSOLVER 11.7), and JetPack 6.2.3 ships 11.6.4, so torch.linalg on CUDA (the
#    exact model's reset) fails: "undefined symbol: cusolverDnXsyevBatched_bufferSize". If
#    $CUDA_HOME/lib64/libcusolver.so.11 lacks the symbol, the venv gets libcusolver 11.7.1.2 (CUDA 12.6.3
#    redist, linux-aarch64, 175 MB; CUSOLVER_ARCHIVE=<file> uses a local copy):
#      https://developer.download.nvidia.com/compute/cuda/redist/libcusolver/linux-aarch64/libcusolver-linux-aarch64-11.7.1.2-archive.tar.xz
#    sha256 from https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.6.3.json. Only its
#    LICENSE and lib/libcusolver.so.11* are kept, in $VENV/cusolver-11.7.1.2/, and a .pth file in the venv's
#    site-packages loads the library when the venv's python starts. A loaded library then satisfies torch's
#    libcusolver.so.11 by its soname before any search path, so this holds for every process of that python,
#    activated or not, also with /usr/local/cuda/lib64 on LD_LIBRARY_PATH (the bring-up's
#    /etc/profile.d/cuda.sh puts it there); nothing outside the venv changes, and deleting the .pth file
#    undoes it. Its imports from JetPack's cuBLAS 12.6.1.4, cuSPARSE 12.5.3.3 and nvJitLink 12.6.68 are all
#    exported there (symbol check on the board, 2026-11-14); links to those four libraries sit beside it,
#    where its RUNPATH ($ORIGIN) finds them, so it loads whether or not the linker cache lists CUDA (the V2
#    board's does).
# 10. ml_dtypes [verified 2026-11-14]: onnx 1.19.0 declares ml_dtypes with no version but needs
#    ml_dtypes.float4_e2m1fn (0.5+), and ml_dtypes 0.6 needs numpy >= 2. So REQS has ml_dtypes>=0.5,<0.6
#    (0.5.4 on Python 3.10), and every pip install gets that and numpy<2 as constraints (pip -c):
#    onnxruntime-gpu needs numpy >= 1.21.6, above the system's 1.21.5, and would pull numpy 2 otherwise.
#    For an offline set-up, resolve the wheels for Python 3.10: ml_dtypes 0.5.x needs numpy >= 2.1 on
#    Python 3.13+, so a resolver running there falls back to 0.4.1, which fails at `import onnx`.
# 11. Downloads [verified 2026-11-14]: a stock JetPack 6.2.3 image has no curl, so fetch() uses curl, else
#    wget, else python3's urllib.
set -euo pipefail

CALLER_DIR="$(pwd)"   # relative *_ARCHIVE paths are the caller's
cd "$(dirname "$0")/.."
LM_DIR="$(pwd -P)"

MODE=install
TESTS=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) MODE=dry ;;
    --check) MODE=check ;;
    --no-tests) TESTS=0 ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "setup_orin.sh: unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done

if [ "$MODE" != install ]; then export PYTHONDONTWRITEBYTECODE=1; fi   # --check/--dry-run write nothing
VENV="${VENV:-.venv-orin}"
case "$VENV" in /*) VENV_ABS="$VENV" ;; *) VENV_ABS="$LM_DIR/$VENV" ;; esac
VPY="$VENV_ABS/bin/python"
JP_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-$JP_INDEX}"
TORCH_SPEC="${TORCH_SPEC:-torch==2.8.0}"
TORCH_WHEEL_URL="${TORCH_WHEEL_URL:-}"
ORT_GPU="${ORT_GPU:-1}"
ORT_GPU_INDEX_URL="${ORT_GPU_INDEX_URL:-$JP_INDEX}"
ORT_GPU_WHEEL_URL="${ORT_GPU_WHEEL_URL:-}"
APT_PKGS="python3-pip python3-venv libopenblas-dev"
TRT_APT_PKG="python3-libnvinfer"
CUSPARSELT_URL="https://developer.download.nvidia.com/compute/cusparselt/redist/libcusparse_lt/linux-sbsa/libcusparse_lt-linux-sbsa-0.5.2.1-archive.tar.xz"
CUSPARSELT_SHA256="389167df60404fe9d49f5975239bd095c440328d951152082d8603f8bdac1a97"
CUSPARSELT_ARCHIVE="${CUSPARSELT_ARCHIVE:-}"
case "$CUSPARSELT_ARCHIVE" in ""|/*) ;; *) CUSPARSELT_ARCHIVE="$CALLER_DIR/$CUSPARSELT_ARCHIVE" ;; esac
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
CUSOLVER_VER=11.7.1.2
CUSOLVER_URL="https://developer.download.nvidia.com/compute/cuda/redist/libcusolver/linux-aarch64/libcusolver-linux-aarch64-$CUSOLVER_VER-archive.tar.xz"
CUSOLVER_SHA256="d7e578143ebd90582873cb4c84f0f29ae1b3f086104a7660f5a63a28a115b9e6"
CUSOLVER_ARCHIVE="${CUSOLVER_ARCHIVE:-}"
case "$CUSOLVER_ARCHIVE" in ""|/*) ;; *) CUSOLVER_ARCHIVE="$CALLER_DIR/$CUSOLVER_ARCHIVE" ;; esac
CUSOLVER_HOME="$VENV_ABS/cusolver-$CUSOLVER_VER"
CUSOLVER_LIB="$CUSOLVER_HOME/lib/libcusolver.so.11"
CUSOLVER_PTH="latmpc-cusolver-$CUSOLVER_VER.pth"
PINS=("numpy<2" "ml_dtypes>=0.5,<0.6")   # constraints for every pip install (header items 3 and 10)
PIP_CONS="$VENV_ABS/pip-constraints.txt"
REQS=("numpy<2" "ml_dtypes>=0.5,<0.6" pyyaml h5py onnx)

# run: print, and execute unless --dry-run. Never called under --check.
run() {
  printf "+"; printf " %q" "$@"; echo
  if [ "$MODE" = dry ]; then return 0; fi
  "$@"
}
have_dpkg() { dpkg-query -W -f='${Status}' "$1" 2>/dev/null | grep -q "install ok installed"; }
SETUP_TMP=""
trap '[ -z "$SETUP_TMP" ] || rm -rf "$SETUP_TMP"' EXIT
tmpdir() { [ -n "$SETUP_TMP" ] || SETUP_TMP="$(mktemp -d)"; }
# fetch URL FILE: curl, else wget, else python3 (header item 11). Install mode only.
fetch() {
  echo "+ fetch $1"
  if command -v curl >/dev/null 2>&1; then curl -fSL --retry 3 --connect-timeout 30 --speed-limit 1024 --speed-time 120 -o "$2" "$1"
  elif command -v wget >/dev/null 2>&1; then wget --tries=3 --timeout=60 --progress=dot:giga -O "$2" "$1"
  else python3 -I -c 'import shutil, sys, urllib.request
with urllib.request.urlopen(sys.argv[1], timeout=60) as r, open(sys.argv[2], "wb") as f:
    shutil.copyfileobj(r, f)' "$1" "$2"
  fi
}
# archive URL SHA256 LOCAL NAME VAR: sets ARCHIVE to LOCAL if given (VAR names its variable), else to a
# download of URL (temp dir, file NAME), and stops unless its sha256 matches. Install mode only.
archive() {
  if [ -n "$3" ]; then
    ARCHIVE="$3"
    [ -f "$ARCHIVE" ] || { echo "ERROR: $5=$ARCHIVE: no such file" >&2; exit 5; }
  else
    tmpdir; ARCHIVE="$SETUP_TMP/$4"
    if ! fetch "$1" "$ARCHIVE"; then
      echo "ERROR: download failed: $1" >&2
      echo "  Offline? Copy that file to this machine and pass it as $5=<file> (same sha256 check)." >&2
      exit 6
    fi
  fi
  if ! echo "$2  $ARCHIVE" | sha256sum -c -; then
    echo "ERROR: $ARCHIVE does not match the published sha256 $2" >&2
    exit 5
  fi
}
# has_xsyev LIB: exit 0 if LIB exports cusolverDnXsyevBatched (cuSOLVER >= 11.7, header item 9), 1 if it
# does not, 2 if it does not load. Read-only.
has_xsyev() {
  python3 -I -c 'import ctypes, sys
try:
    lib = ctypes.CDLL(sys.argv[1])
except OSError:
    sys.exit(2)
sys.exit(0 if hasattr(lib, "cusolverDnXsyevBatched") else 1)' "$1" 2>/dev/null
}
# linalg_check: torch.linalg on CUDA in the venv, which loads torch's CUDA linalg library and its cuSOLVER
# (header item 9); prints the result and the cuSOLVER file loaded. Exit 1 if it fails, 0 without CUDA.
linalg_check() {
  "$VPY" - <<'PY'
import sys
try:
    import torch
except Exception as e:  # noqa: BLE001
    print("torch cuda linalg: not checked (torch does not import: %s)" % e.__class__.__name__)
    sys.exit(1)
if not torch.cuda.is_available():
    print("torch cuda linalg: not checked (no CUDA)")
    sys.exit(0)
try:
    torch.linalg.svd(torch.eye(3, device="cuda"))
except RuntimeError as e:
    print("torch cuda linalg: FAILED:", str(e).strip().splitlines()[0][:300])
    sys.exit(1)
libs = sorted({line.split()[-1] for line in open("/proc/self/maps") if "libcusolver" in line})
print("torch cuda linalg: ok; cuSOLVER", " ".join(libs) or "?")
PY
}

echo "== setup_orin.sh mode=$MODE (lm dir $LM_DIR, venv $VENV_ABS)"

echo "== 1. Platform (JetPack 6.2.x = L4T R36 REVISION 4.x with x >= 3, or 5.x)"
IS_JETSON=0
L4T_OK=0
echo "machine: $(uname -m)"
if [ -r /etc/nv_tegra_release ]; then
  IS_JETSON=1
  line="$(head -n1 /etc/nv_tegra_release)"
  echo "$line"
  major="$(printf '%s\n' "$line" | sed -n 's/^# R\([0-9]*\) .*/\1/p')"
  rev="$(printf '%s\n' "$line" | sed -n 's/.*REVISION: \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p')"
  rmaj="${rev%%.*}"; rmin="${rev#*.}"
  if [ "${major:-}" = 36 ] && { [ "${rmaj:-}" = 5 ] || { [ "${rmaj:-}" = 4 ] && [ "${rmin:-0}" -ge 3 ] 2>/dev/null; }; }; then
    L4T_OK=1; echo "L4T R$major.$rev: JetPack 6.2.x"
  else
    echo "WARNING: L4T R${major:-?} REVISION ${rev:-?} is not R36.4.3+ or R36.5.x (JetPack 6.2.x); the defaults may not fit." >&2
  fi
else
  echo "NOT A JETSON: /etc/nv_tegra_release not found. Only --check and --dry-run are meaningful here."
fi
if [ -r /proc/device-tree/model ]; then echo "model: $(tr -d '\0' < /proc/device-tree/model)"; fi
SYS_PYVER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || echo none)"
echo "system python3: $SYS_PYVER (JetPack 6.2 / Ubuntu 22.04: 3.10, which the cu126 index targets)"
if [ "$IS_JETSON" = 1 ] && [ "$SYS_PYVER" != 3.10 ]; then
  echo "WARNING: system python3 is $SYS_PYVER, not 3.10; the jp6/cu126 wheels may not match." >&2
fi
if [ "$MODE" = install ] && [ "$IS_JETSON" = 0 ]; then
  echo "setup_orin.sh: refusing to install on a non-Jetson (use --check or --dry-run)." >&2
  exit 3
fi

echo "== 2. Power modes (read only; the timing jobs switch modes, this script never does)"
if [ -r /etc/nvpmodel.conf ]; then
  sed -n 's/.*POWER_MODEL[[:space:]]*ID=\([0-9]*\)[[:space:]]*NAME=\([^[:space:]>]*\).*/  mode \1: \2/p' /etc/nvpmodel.conf
  if ! grep -q 'NAME=MAXN_SUPER' /etc/nvpmodel.conf; then
    echo "WARNING: no MAXN_SUPER mode in /etc/nvpmodel.conf: was the board flashed with jetson-orin-nano-devkit-super?" >&2
  fi
else
  echo "/etc/nvpmodel.conf not found"
fi
if command -v nvpmodel >/dev/null 2>&1; then nvpmodel -q 2>&1 | head -n3 || true; else echo "nvpmodel not found"; fi
command -v tegrastats >/dev/null 2>&1 && echo "tegrastats: $(command -v tegrastats)" || echo "tegrastats not found (energy columns stay empty)"

echo "== 3. System prerequisites (apt: $APT_PKGS; TensorRT Python; cuSPARSELt; cuSOLVER)"
MISSING_APT=()
for p in $APT_PKGS; do
  if have_dpkg "$p"; then echo "apt $p: installed"; else echo "apt $p: missing"; MISSING_APT+=("$p"); fi
done
SYS_TRT="$(python3 -c 'import tensorrt; print(tensorrt.__version__)' 2>/dev/null || true)"
echo "system tensorrt (python3): ${SYS_TRT:-not importable} (JetPack 6.2 ships 10.3.0)"
TRTEXEC="$(command -v trtexec 2>/dev/null || true)"
if [ -z "$TRTEXEC" ] && [ -x /usr/src/tensorrt/bin/trtexec ]; then TRTEXEC=/usr/src/tensorrt/bin/trtexec; fi
echo "trtexec: ${TRTEXEC:-not found (PATH, /usr/src/tensorrt/bin)}"
CUSPARSELT_OK=0
if ls "$CUDA_HOME"/lib64/libcusparseLt.so* >/dev/null 2>&1; then
  CUSPARSELT_OK=1; echo "cuSPARSELt: $(ls "$CUDA_HOME"/lib64/libcusparseLt.so* | head -n1)"
else
  echo "cuSPARSELt: missing in $CUDA_HOME/lib64 (torch 2.8 needs it)"
fi
CUSOLVER_STOCK_OK=0
CUSOLVER_STOCK="$CUDA_HOME/lib64/libcusolver.so.11"
if [ -e "$CUSOLVER_STOCK" ]; then
  rc=0; has_xsyev "$CUSOLVER_STOCK" || rc=$?
  case "$rc" in
    0) CUSOLVER_STOCK_OK=1; echo "cuSOLVER: $(readlink -f "$CUSOLVER_STOCK") has cusolverDnXsyevBatched (>= 11.7)" ;;
    1) echo "cuSOLVER: $(readlink -f "$CUSOLVER_STOCK") lacks cusolverDnXsyevBatched (< 11.7), which torch's CUDA linalg needs: the venv gets $CUSOLVER_VER (header item 9)" ;;
    *) echo "cuSOLVER: $CUSOLVER_STOCK does not load" ;;
  esac
else
  echo "cuSOLVER: $CUSOLVER_STOCK not found"
fi

if [ "$MODE" != check ]; then
  if [ "${#MISSING_APT[@]}" -gt 0 ]; then
    run sudo apt-get update
    run sudo apt-get install -y "${MISSING_APT[@]}"
  fi
  if [ -z "$SYS_TRT" ]; then
    echo "TensorRT Python missing: trying apt $TRT_APT_PKG [unverified package name]"
    if [ "$MODE" = dry ]; then
      run sudo apt-get install -y "$TRT_APT_PKG"
    elif ! run sudo apt-get install -y "$TRT_APT_PKG"; then
      echo "WARNING: apt $TRT_APT_PKG failed. Install TensorRT's Python bindings from JetPack (e.g. the" >&2
      echo "  nvidia-tensorrt or nvidia-jetpack apt meta packages) and re-run. Continuing without it." >&2
    fi
  fi
  if [ "$CUSPARSELT_OK" = 0 ]; then
    if [ "$MODE" = dry ]; then
      echo "+ ${CUSPARSELT_ARCHIVE:-fetch $CUSPARSELT_URL}: check sha256 $CUSPARSELT_SHA256, unpack to a temp dir"
      echo "+ sudo cp -r --no-preserve=ownership <archive>/include/. $CUDA_HOME/include/ && sudo cp -r --no-preserve=ownership <archive>/lib/. $CUDA_HOME/lib64/ && sudo ldconfig"
    else
      archive "$CUSPARSELT_URL" "$CUSPARSELT_SHA256" "$CUSPARSELT_ARCHIVE" cusparselt.tar.xz CUSPARSELT_ARCHIVE
      tmpdir; x="$SETUP_TMP/cusparselt"
      mkdir "$x"
      tar -xJf "$ARCHIVE" -C "$x" --strip-components=1
      run sudo cp -r --no-preserve=ownership "$x/include/." "$CUDA_HOME/include/"
      run sudo cp -r --no-preserve=ownership "$x/lib/." "$CUDA_HOME/lib64/"
      run sudo chmod -R go-w "$CUDA_HOME/include" "$CUDA_HOME/lib64"
      run sudo ldconfig
    fi
  fi
fi

echo "== 4. venv $VENV_ABS (--system-site-packages, for JetPack's TensorRT bindings)"
VENV_OK=0
if [ -x "$VPY" ]; then
  VENV_OK=1; echo "venv present: $("$VPY" --version 2>&1)"
elif [ "$MODE" = check ]; then
  echo "venv missing (--check: not created)"
else
  run python3 -m venv --system-site-packages "$VENV_ABS"
  run "$VPY" -m pip install --upgrade pip
  [ "$MODE" = dry ] || VENV_OK=1
fi
if [ "$MODE" = install ]; then
  printf '%s\n' "${PINS[@]}" > "$PIP_CONS"; echo "pip constraints $PIP_CONS: ${PINS[*]}"
elif [ "$MODE" = dry ]; then
  echo "+ write $PIP_CONS: ${PINS[*]} (pip -c for every install below)"
fi
SITE="<venv site-packages>"
if [ "$VENV_OK" = 1 ]; then SITE="$("$VPY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; fi

# vimport MODULE -> prints the version, or fails (venv only; never installs).
vimport() { [ "$VENV_OK" = 1 ] && "$VPY" -c "import $1 as m; print(getattr(m, '__version__', '?'))" 2>/dev/null; }

if [ "$MODE" != check ]; then
  echo "== 5. torch for JetPack 6 (CUDA)"
  if [ "$VENV_OK" = 1 ] && "$VPY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "torch with CUDA already present: $(vimport torch)"
  else
    # numpy<2 into the venv first (newest 1.x, from PyPI), so neither torch nor onnxruntime-gpu (numpy >= 1.21.6,
    # above the system's 1.21.5) needs one from the Jetson index, which the constraint would then limit too.
    run "$VPY" -m pip install -c "$PIP_CONS" --upgrade "${REQS[0]}"
    FORCE=()   # a non-CUDA torch already in the venv would satisfy the pin: reinstall it
    if [ "$VENV_OK" = 1 ] && "$VPY" -c "import torch" 2>/dev/null; then FORCE=(--force-reinstall); fi
    if [ -n "$TORCH_WHEEL_URL" ]; then
      run "$VPY" -m pip install -c "$PIP_CONS" "${FORCE[@]}" "$TORCH_WHEEL_URL"
    else
      run "$VPY" -m pip install -c "$PIP_CONS" "${FORCE[@]}" "$TORCH_SPEC" --index-url "$TORCH_INDEX_URL"
    fi
    if [ "$MODE" = install ] && ! "$VPY" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
      echo "ERROR: torch installed but torch.cuda.is_available() is False (or the import failed)." >&2
      echo "  Check cuSPARSELt above and the L4T version; override with TORCH_WHEEL_URL or TORCH_INDEX_URL." >&2
      echo "  Never use the default PyPI torch here." >&2
      exit 4
    fi
  fi

  echo "== 6. cuSOLVER $CUSOLVER_VER for torch's CUDA linalg, if the stock one lacks cusolverDnXsyevBatched (header item 9)"
  if [ "$CUSOLVER_STOCK_OK" = 1 ]; then
    echo "not needed: the stock cuSOLVER has the symbol"
    if [ -f "$SITE/$CUSOLVER_PTH" ]; then run rm -f "$SITE/$CUSOLVER_PTH"; fi   # else it would pin $CUSOLVER_VER over it
  else
    if has_xsyev "$CUSOLVER_LIB"; then
      echo "present: $(readlink -f "$CUSOLVER_LIB")"
    elif [ "$MODE" = dry ]; then
      echo "+ ${CUSOLVER_ARCHIVE:-fetch $CUSOLVER_URL}: check sha256 $CUSOLVER_SHA256"
      echo "+ unpack its LICENSE and lib/libcusolver.so.11* into $CUSOLVER_HOME; link JetPack's cuBLAS, cuBLASLt, cuSPARSE, nvJitLink beside it"
    else
      archive "$CUSOLVER_URL" "$CUSOLVER_SHA256" "$CUSOLVER_ARCHIVE" cusolver.tar.xz CUSOLVER_ARCHIVE
      d="libcusolver-linux-aarch64-$CUSOLVER_VER-archive"
      mkdir -p "$CUSOLVER_HOME"
      tar -xJf "$ARCHIVE" -C "$CUSOLVER_HOME" --strip-components=1 \
        "$d/LICENSE" "$d/lib/libcusolver.so.11" "$d/lib/libcusolver.so.$CUSOLVER_VER"
      # Its CUDA dependencies stay JetPack's, linked beside it: its RUNPATH ($ORIGIN) finds them there, so it
      # loads before torch whether or not the linker cache or LD_LIBRARY_PATH lists $CUDA_HOME/lib64.
      for n in libcublas.so.12 libcublasLt.so.12 libcusparse.so.12 libnvJitLink.so.12; do
        ln -sfn "$CUDA_HOME/lib64/$n" "$CUSOLVER_HOME/lib/$n"
      done
      if ! has_xsyev "$CUSOLVER_LIB"; then
        echo "ERROR: $CUSOLVER_LIB does not load, or lacks cusolverDnXsyevBatched." >&2
        exit 4
      fi
      echo "unpacked: $(readlink -f "$CUSOLVER_LIB")"
    fi
    if [ "$MODE" = dry ]; then
      echo "+ write $SITE/$CUSOLVER_PTH, which loads $CUSOLVER_LIB when the venv's python starts; check torch.linalg.svd on CUDA"
    else
      { echo "# setup_orin.sh (latent-mpc), header item 9: load NVIDIA cuSOLVER $CUSOLVER_VER before torch. Delete this file to undo."
        echo "import os, sys, ctypes; p = os.path.join(sys.prefix, \"cusolver-$CUSOLVER_VER\", \"lib\", \"libcusolver.so.11\"); os.path.isfile(p) and ctypes.CDLL(p)"
      } > "$SITE/$CUSOLVER_PTH"
      echo "loader: $SITE/$CUSOLVER_PTH"
      if ! "$VPY" -c "import sys; sys.exit(0 if any('/cusolver-$CUSOLVER_VER/lib/' in l for l in open('/proc/self/maps')) else 1)"; then
        echo "ERROR: a new $VPY does not load $CUSOLVER_LIB at start-up (is $SITE a site directory?)." >&2
        exit 4
      fi
    fi
  fi
  if [ "$MODE" = install ] && ! linalg_check; then
    echo "ERROR: torch.linalg on CUDA fails (above); see header item 9 for the cuSOLVER it needs." >&2
    exit 4
  fi

  echo "== 7. onnxruntime (GPU build from the Jetson index, CPU from PyPI as fallback)"
  if [ "$VENV_OK" = 1 ] && "$VPY" -c "import onnxruntime as o, sys; sys.exit(0 if 'CUDAExecutionProvider' in o.get_available_providers() else 1)" 2>/dev/null; then
    echo "onnxruntime with CUDAExecutionProvider already present: $(vimport onnxruntime)"
  elif [ "$ORT_GPU" = 1 ]; then
    if [ "$VENV_OK" = 1 ] && "$VPY" -m pip show onnxruntime >/dev/null 2>&1; then
      run "$VPY" -m pip uninstall -y onnxruntime      # the CPU and GPU packages share the module name
    fi
    if [ -n "$ORT_GPU_WHEEL_URL" ]; then ORT_ARGS=("$ORT_GPU_WHEEL_URL"); else ORT_ARGS=(onnxruntime-gpu --index-url "$ORT_GPU_INDEX_URL"); fi
    if ! run "$VPY" -m pip install -c "$PIP_CONS" "${ORT_ARGS[@]}"; then
      echo "WARNING: onnxruntime-gpu failed; falling back to CPU onnxruntime from PyPI." >&2
      run "$VPY" -m pip install -c "$PIP_CONS" onnxruntime
    fi
  elif [ "$VENV_OK" != 1 ] || ! "$VPY" -c "import onnxruntime" 2>/dev/null; then
    run "$VPY" -m pip install -c "$PIP_CONS" onnxruntime
  fi

  echo "== 8. Requirements (${REQS[*]})"
  # Through pip even when importable: pip checks the versions (an importable ml_dtypes 0.4.1 broke onnx).
  run "$VPY" -m pip install -c "$PIP_CONS" "${REQS[@]}"
  if [ "$MODE" = install ] && ! "$VPY" -c "import numpy, sys; sys.exit(0 if int(numpy.__version__.split('.')[0]) < 2 else 1)"; then
    echo "numpy >= 2 found (something pulled it in): reinstalling numpy<2 [assume, see header item 3]" >&2
    run "$VPY" -m pip install -c "$PIP_CONS" "numpy<2"
  fi

  echo "== 9. Unit tests"
  if [ "$TESTS" = 0 ]; then
    echo "skipped (--no-tests)"
  else
    run "$VPY" -m unittest discover -s tests
  fi
fi

echo "== Report"
LINALG_OK=0
if [ "$VENV_OK" = 1 ]; then
  "$VPY" - <<'PY' || true
import importlib
for m in ("torch", "tensorrt", "onnxruntime", "onnx", "ml_dtypes", "numpy", "h5py", "yaml"):
    try:
        mod = importlib.import_module(m)
        print(f"{m:12s} {getattr(mod, '__version__', '?')}")
    except Exception as e:  # noqa: BLE001
        print(f"{m:12s} MISSING ({e.__class__.__name__})")
try:
    import torch
    ok = torch.cuda.is_available()
    print("torch cuda:", ok, torch.cuda.get_device_name(0) if ok else "")
except Exception:  # noqa: BLE001
    pass
try:
    import onnxruntime as ort
    print("ort providers:", ort.get_available_providers())
except Exception:  # noqa: BLE001
    pass
PY
  if [ -f "$SITE/$CUSOLVER_PTH" ]; then echo "cuSOLVER overlay: $CUSOLVER_HOME, loaded by $SITE/$CUSOLVER_PTH (header item 9)"
  elif [ -e "$CUSOLVER_LIB" ]; then echo "cuSOLVER overlay: $CUSOLVER_HOME, not loaded (no $CUSOLVER_PTH)"
  else echo "cuSOLVER overlay: none"; fi
  if linalg_check; then LINALG_OK=1; fi
else
  echo "venv: not present, nothing to report from it"
fi

if [ "$MODE" = check ]; then
  READY=1
  [ "${#MISSING_APT[@]}" -eq 0 ] || READY=0
  [ -n "$SYS_TRT" ] || READY=0
  [ "$CUSPARSELT_OK" = 1 ] || READY=0
  [ "$LINALG_OK" = 1 ] || READY=0
  [ "$VENV_OK" = 1 ] && "$VPY" -c "import torch, onnxruntime, numpy, yaml, h5py, onnx, sys; sys.exit(0 if torch.cuda.is_available() and int(numpy.__version__.split('.')[0]) < 2 else 1)" 2>/dev/null || READY=0
  if [ "$IS_JETSON" = 0 ]; then
    echo "check: NOT A JETSON (report only; nothing to fix here)"; exit 0
  fi
  if [ "$READY" = 1 ]; then echo "check: ready (L4T ok=$L4T_OK)"; exit 0; fi
  echo "check: NOT READY: run scripts/setup_orin.sh"; exit 1
fi

if [ "$MODE" = dry ]; then echo "dry run: nothing was installed, created or written."; fi
echo "Next: PY=$VPY scripts/run_device_point.sh --device-label orin-nano --dry-run (README, \"Test your own computer\")"
