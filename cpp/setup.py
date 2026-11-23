"""Build the latmpc_cpp pybind11 module (L-10fa, L-10fb) without CUDA.

    cd experiments/latent-mpc/cpp && python3 setup.py build_ext --inplace

puts ``latmpc_cpp*.so`` next to this file, where ``latmpc/plan/cpp.py`` looks for it.
Needs a C++17 compiler and ``pip install pybind11``. No -ffast-math: the parity tests need IEEE order.
The module records the hash of its sources (``source_hash.py``) so the wrapper can refuse a stale build.
"""

import sys
from pathlib import Path

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from source_hash import source_hash  # noqa: E402

ext = Pybind11Extension(
    "latmpc_cpp",
    sorted(str(p.relative_to(HERE)) for p in (HERE / "src").glob("*.cpp")),
    include_dirs=["include"],
    cxx_std=17,
    extra_compile_args=["-O2", "-fno-fast-math"],
    define_macros=[("LATMPC_SOURCE_HASH", '"%s"' % source_hash(HERE))],
)

setup(
    name="latmpc_cpp",
    version="0.1.0",
    description="C++ MPPI core for latmpc (L-10fa, L-10fb)",
    ext_modules=[ext],
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
