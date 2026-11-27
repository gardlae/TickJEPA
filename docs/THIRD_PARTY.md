# Third-party software

TickJEPA is MIT-licensed (`LICENSE`). No third-party code is copied into this repository: every
package below is installed separately and keeps its own licence.

| Package | Needed for | Licence |
|---|---|---|
| PyTorch | everything (simulator, models, planner, training) | BSD-3-Clause (bundled components: Apache-2.0, MIT and others) |
| NumPy | traces, reference generator, analysis | BSD-3-Clause |
| PyYAML | configs | MIT |
| h5py | training-data files | BSD-3-Clause |
| matplotlib (optional) | figures in `latmpc/analysis/` | PSF-based (matplotlib licence) |
| ONNX, ONNX Runtime (optional) | model export and ONNX timing | Apache-2.0, MIT |
| NVIDIA TensorRT, `tegrastats`, `nvpmodel` (optional) | timing on a Jetson | NVIDIA's own licence; comes with JetPack and is never redistributed here |

The nominal quadrotor parameters in `configs/platform_nominal.yaml` are numbers taken from the
RotorS "hummingbird" model (github.com/ethz-asl/rotors_simulator, Apache-2.0) and scaled; no
RotorS file is copied. No dataset is distributed: `latmpc/data/gen.py` generates the training data.

Where each algorithm comes from is in [PROVENANCE.md](PROVENANCE.md).
