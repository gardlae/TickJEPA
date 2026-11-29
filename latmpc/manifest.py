"""Append-only run manifest (DESIGN §3.6, collaboration/FACTORY.md).

One CSV row per episode or per run, columns exactly as DESIGN §3.6. The only
write operations are :func:`init_manifest` (header, if the file is missing)
and :func:`append_row`. There is deliberately no update or delete API: a
wrong row is superseded by a new run, never edited.

``git_commit`` and ``dirty`` are always filled by the writer, never by the
caller. Missing values are written empty, never zero.

Run start vs append time: a run that lasts minutes or hours should call
:func:`git_state` when it starts and pass that snapshot as ``git_start``.
The row then records the commit the run started on; if HEAD or the dirty
state moved before the append, ``notes`` gains ``git_moved=<start>..<end>``
(each side a commit, with ``-dirty`` when dirty, as ``git describe --dirty``).
Without ``git_start`` the state at append time is recorded (the old behaviour).
"""

from __future__ import annotations

import contextlib
import csv
import datetime as _dt
import math
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import config_hash

try:                                   # POSIX advisory locks; absent on Windows (then no lock)
    import fcntl
except ImportError:                    # pragma: no cover
    fcntl = None


@contextlib.contextmanager
def _exclusive(path: Path):
    """Exclusive advisory lock on the manifest file itself, so parallel writers (sharded data
    generation, concurrent runners) never interleave rows or race the header (L-04b review)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as lk:     # an empty file reads as 'missing header'
        if fcntl is not None:
            fcntl.flock(lk.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lk.fileno(), fcntl.LOCK_UN)

COLUMNS: tuple[str, ...] = (
    "run_id", "kind", "git_commit", "dirty", "config_hash", "seed", "device",
    "device_mode", "model", "policy", "clock", "contention", "ref_id", "S", "U",
    "B", "lambda", "miss_rate", "rmse_pos", "rmse_att", "j_per_s", "p50", "p95",
    "p99", "wall_s", "trace_path", "notes",
)
KINDS = frozenset({"data", "train", "eval", "episode", "timing"})
WRITER_ONLY = ("git_commit", "dirty")

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = EXPERIMENT_DIR / "manifest.csv"
# Paths (relative to the experiment dir) whose uncommitted changes make a run
# dirty. Other agents' edits elsewhere in the repo do not affect these runs.
DEFAULT_DIRTY_SCOPE: tuple[str, ...] = ("latmpc", "configs")


def git_state(cwd: str | Path = EXPERIMENT_DIR,
              scope: Iterable[str] = DEFAULT_DIRTY_SCOPE) -> tuple[str, str]:
    """Return (commit, dirty) with dirty in {"true", "false"}.

    ``dirty`` is "true" if ``git status --porcelain`` (untracked files
    included) reports anything under ``scope`` (paths relative to ``cwd``).
    Outside a Git checkout, or with no commit yet, both are "" (missing).
    """
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", *scope], cwd=cwd,
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "", ""
    return commit, ("true" if status.strip() else "false")


def _git_label(commit: str, dirty: str) -> str:
    """One side of ``git_moved``: the commit ("none" outside Git), ``-dirty`` appended when dirty."""
    return (commit or "none") + ("-dirty" if dirty == "true" else "")


def _start_snapshot(git_start: Any) -> tuple[str, str]:
    """Validate a ``git_start`` snapshot: the (commit, dirty) pair :func:`git_state` returns."""
    try:
        commit, dirty = git_start
    except (TypeError, ValueError):
        raise ValueError(f"git_start must be the (commit, dirty) pair from git_state(), got {git_start!r}") from None
    if not isinstance(commit, str) or dirty not in ("true", "false", ""):
        raise ValueError(f"git_start must be the (commit, dirty) pair from git_state(), got {git_start!r}")
    return commit, dirty


def new_run_id() -> str:
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def parse_notes(notes: str | None) -> dict[str, str]:
    """``"a; k=v; k2=v2"`` -> ``{"k": "v", "k2": "v2"}`` (segments without ``=`` ignored)."""
    out = {}
    for seg in (notes or "").split(";"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _fmt(value: Any) -> str:
    """Stringify one cell. None -> "" (missing); bools -> true/false."""
    if value is None:
        return ""
    if hasattr(value, "item") and callable(value.item):  # numpy / 0-d torch
        value = value.item()
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else str(value)  # nan/inf kept explicit
    return str(value)


def _read_header(path: Path) -> list[str] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    with open(path, newline="", encoding="utf-8") as fh:
        return next(csv.reader(fh), None)


def init_manifest(path: str | Path = DEFAULT_MANIFEST) -> Path:
    """Create the file with the §3.6 header if missing; verify it otherwise."""
    path = Path(path)
    header = _read_header(path)
    if header is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh, lineterminator="\n").writerow(COLUMNS)
    elif tuple(header) != COLUMNS:
        raise ValueError(
            f"Manifest header mismatch in {path}; columns must be exactly DESIGN §3.6. "
            "Start a new manifest or migrate it explicitly (a recorded change)."
        )
    return path


def read_manifest(path: str | Path = DEFAULT_MANIFEST) -> list[dict[str, str]]:
    """All rows as fresh dicts of strings (header verified)."""
    path = Path(path)
    if _read_header(path) is None:
        return []
    init_manifest(path)
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(r) for r in csv.DictReader(fh)]


def append_row(
    row: Mapping[str, Any],
    path: str | Path = DEFAULT_MANIFEST,
    *,
    cfg: Any = None,
    git_cwd: str | Path = EXPERIMENT_DIR,
    dirty_scope: Iterable[str] = DEFAULT_DIRTY_SCOPE,
    git_start: tuple[str, str] | None = None,
) -> dict[str, str]:
    """Append one row and return it as written.

    - ``kind`` is required and must be one of :data:`KINDS`.
    - ``run_id`` is generated if absent and must be unique in the file.
    - If ``cfg`` is given, ``config_hash`` is computed from it (and must
      agree with any ``config_hash`` the caller passed).
    - Unknown columns, or caller-supplied ``git_commit``/``dirty``, raise.
    - ``git_start``: the ``git_state()`` snapshot taken when the run started
      (same ``git_cwd`` and scope). The row records it; when the state now
      differs, ``git_moved=<start>..<end>`` is appended to ``notes`` (module
      docstring). ``None``: the state at append time (the old behaviour).
    """
    row = dict(row)
    unknown = sorted(set(row) - set(COLUMNS))
    if unknown:
        raise ValueError(f"Unknown manifest columns: {unknown}")
    forged = [c for c in WRITER_ONLY if c in row]
    if forged:
        raise ValueError(f"{forged} are recorded by the writer, not the caller")
    if row.get("kind") not in KINDS:
        raise ValueError(f"kind must be one of {sorted(KINDS)}, got {row.get('kind')!r}")
    start = None if git_start is None else _start_snapshot(git_start)
    if cfg is not None:
        h = config_hash(cfg)
        if row.get("config_hash") not in (None, h):
            raise ValueError(f"config_hash {row['config_hash']!r} != hash of cfg {h!r}")
        row["config_hash"] = h
    if not row.get("run_id"):
        row["run_id"] = new_run_id()

    now = git_state(git_cwd, dirty_scope)
    if start is None:
        row["git_commit"], row["dirty"] = now
    else:
        row["git_commit"], row["dirty"] = start
        if tuple(now) != start:
            moved = f"git_moved={_git_label(*start)}..{_git_label(*now)}"
            notes = _fmt(row.get("notes"))
            row["notes"] = f"{notes}; {moved}" if notes else moved
    out = {c: _fmt(row.get(c)) for c in COLUMNS}
    path = Path(path)
    with _exclusive(path):
        init_manifest(path)
        existing = {r["run_id"] for r in read_manifest(path)}
        if str(row["run_id"]) in existing:
            raise ValueError(f"run_id {row['run_id']!r} already in {path}")
        with open(path, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n").writerow(out)
            fh.flush()
            os.fsync(fh.fileno())
    return out
