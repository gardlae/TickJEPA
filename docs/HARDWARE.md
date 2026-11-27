# Hardware notes

The CPU path in the README needs no special hardware. For the edge devices, use the setup scripts
instead of the lock; each one accepts `--dry-run` (print the plan, change nothing), `--check`
(report versions only) and `--no-tests`. Neither script changes the power mode or the fan.

## NVIDIA Jetson Orin Nano (`scripts/setup_orin.sh`)
- Target: JetPack 6.2.x (L4T 36.4.3 or later, CUDA 12.6, TensorRT 10.3, cuDNN 9.3). The script
  checks `/etc/nv_tegra_release` and warns on anything else.
- torch 2.8.0 from the Jetson AI Lab index for JetPack 6 / CUDA 12.6, not from PyPI; numpy is
  kept below 2 for the Jetson wheels and the system TensorRT bindings. Override with
  `TORCH_WHEEL_URL`, `TORCH_INDEX_URL` or `TORCH_SPEC`.
- The venv uses `--system-site-packages`, because TensorRT's Python bindings come with JetPack.
  TensorRT is never redistributed here.
- It installs cuSPARSELt into `/usr/local/cuda` if missing (this step uses `sudo`), and
  onnxruntime-gpu where a Jetson wheel is available, else the CPU onnxruntime.
- The torch wheel's CUDA linear algebra needs cuSOLVER 11.7, and JetPack 6.2.3 ships 11.6. When the
  board's own cuSOLVER is too old, the script downloads NVIDIA's cuSOLVER 11.7.1.2 (CUDA 12.6.3
  redistributable, checksum-checked) into the venv only, and loads it before torch. It is not
  redistributed here.
- Power modes: on the Orin Nano, `nvpmodel` mode 2 is MAXN SUPER (needs the Super flash
  configuration). The script only lists the modes; `scripts/run_timing_card.sh` and `scripts/run_live_check.sh`
  switch them, and restore the original mode on exit. The clock governors, not the power mode
  alone, set the planner's latency: lock them with `jetson_clocks` and log the state.
- `scripts/run_timing_card.sh` records the timing card (per power mode: idle baseline, PyTorch CUDA and
  TensorRT timing, board power from `tegrastats`); `scripts/run_live_check.sh` runs the 100 Hz closed loop
  LIVE with the exact model. Both are resumable and take `--dry-run`.

## Raspberry Pi 5 (`scripts/setup_pi5.sh`)
- 64-bit Raspberry Pi OS, CPU only. torch (CPU) and onnxruntime come from PyPI as aarch64 wheels;
  if `import torch` fails the script retries with the PyTorch CPU index. As on the Orin
  (`scripts/setup_orin.sh` notes it), h5py needs `libhdf5-dev` if pip has to build it from source.

Both scripts were written and reviewed off-device; items marked `VERIFY on the device` or
`[unverified]` in their headers are not yet confirmed on hardware.
