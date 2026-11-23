"""Source hash of the latmpc_cpp C++ sources (L-10fb): catches a stale built module.

``source_hash()`` = sha256 over the files ``src/*.cpp`` and ``include/**/*.hpp`` under this directory,
sorted by their POSIX relative path, each contributing ``relpath + "\\n" + bytes + "\\n"``. setup.py and
CMakeLists.txt (same scheme, ``string(SHA256)``) compile it into the module as ``latmpc_cpp.SOURCE_HASH``;
``latmpc.plan.cpp`` recomputes it from the checkout and refuses a module built from other sources.
Standard library only (setup.py imports it before torch or pybind11 are needed).
"""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def source_files(root: Path = HERE) -> list:
    root = Path(root)
    files = list((root / "src").glob("*.cpp")) + list((root / "include").rglob("*.hpp"))
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def source_hash(root: Path = HERE) -> str:
    root = Path(root)
    h = hashlib.sha256()
    for p in source_files(root):
        h.update(p.relative_to(root).as_posix().encode() + b"\n" + p.read_bytes() + b"\n")
    return h.hexdigest()


if __name__ == "__main__":
    print(source_hash())
