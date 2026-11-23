"""Data generation and dataset windows (DESIGN §2, §3.2). See :mod:`latmpc.data.gen`
and :mod:`latmpc.data.dataset`. Submodules are imported lazily so that
``python3 -m latmpc.data.gen`` does not import ``gen`` twice."""

__all__ = ["gen", "dataset"]
