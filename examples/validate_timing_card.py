#!/usr/bin/env python3
"""Validate timing-card CSVs against examples/timing_card.schema.json (stdlib only).

  python3 examples/validate_timing_card.py examples/timing-card/            # every *.csv below, recursively
  python3 examples/validate_timing_card.py a.csv b.csv --quiet          # only failures and the summary
  python3 examples/validate_timing_card.py DIR --schema my.schema.json  # another schema file

Exit code 0 if every file is valid, 1 if any file is invalid or no CSV was found, 2 on bad usage.
The checks implemented are the subset of JSON Schema the schema uses (type number / integer /
string, minimum, exclusiveMinimum, maximum, enum, pattern, minLength, required,
additionalProperties false) plus its ``x-csv`` file rules (header order, no comment lines but an optional
leading ``# cadence_s:`` line, constant columns, ``call`` = row index, non-decreasing ``t``, file-name consistency).
At most ``--max-errors`` messages are printed per file (default 10).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

SCHEMA = Path(__file__).resolve().with_name("timing_card.schema.json")
_INT = re.compile(r"^[+-]?[0-9]+$")


def load_schema(path: str | Path = SCHEMA) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cast(value: str, typ: str):
    """CSV string -> typed value, or raise ValueError."""
    if typ == "integer":
        if not _INT.match(value.strip()):
            raise ValueError(f"not an integer: {value!r}")
        return int(value)
    if typ == "number":
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"not a finite number: {value!r}")
        return x
    if typ == "string":
        return value
    raise ValueError(f"schema type {typ!r} is not supported by this validator")


def check_value(name: str, value: str, spec: dict) -> tuple[object, str | None]:
    """(typed value, error message or None) for one cell."""
    try:
        v = _cast(value, spec.get("type", "string"))
    except ValueError as e:
        return None, f"{name}: {e}"
    if "enum" in spec and v not in spec["enum"]:
        return v, f"{name}: {v!r} not in {spec['enum']}"
    if isinstance(v, (int, float)):
        if "minimum" in spec and v < spec["minimum"]:
            return v, f"{name}: {v!r} < minimum {spec['minimum']}"
        if "exclusiveMinimum" in spec and v <= spec["exclusiveMinimum"]:
            return v, f"{name}: {v!r} <= exclusiveMinimum {spec['exclusiveMinimum']}"
        if "maximum" in spec and v > spec["maximum"]:
            return v, f"{name}: {v!r} > maximum {spec['maximum']}"
    if isinstance(v, str):
        if len(v) < spec.get("minLength", 0):
            return v, f"{name}: shorter than {spec['minLength']} characters"
        if "pattern" in spec and not re.search(spec["pattern"], v):
            return v, f"{name}: {v!r} does not match {spec['pattern']}"
    return v, None


def validate_file(path: str | Path, schema: dict, max_errors: int = 10) -> list[str]:
    """Error messages for one CSV ([] = valid)."""
    path = Path(path)
    rules, props = schema.get("x-csv", {}), schema["properties"]
    errs: list[str] = []

    def err(msg: str) -> bool:
        errs.append(msg)
        return len(errs) >= max_errors

    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return [f"cannot read: {e}"]
    lines = text.splitlines()
    lead = rules.get("leading_comment")
    if lead and lines and re.match(lead, lines[0]):
        lines = lines[1:]
    if rules.get("comment_lines") == "none" and any(l.startswith("#") for l in lines):
        if err("comment lines ('#') are not allowed"):
            return errs
    reader = csv.reader([l for l in lines if l.strip()])
    header = next(reader, None)
    want = rules.get("header") or list(props)
    if header != want:
        return errs + [f"header {header} != expected {want}"]
    extra = [c for c in header if c not in props]
    if extra and schema.get("additionalProperties") is False:
        return errs + [f"columns not in the schema: {extra}"]
    first: dict = {}
    prev_t = None
    n = 0
    for i, row in enumerate(reader):
        n += 1
        where = f"row {i + 2}"
        if len(row) != len(header):
            if err(f"{where}: {len(row)} fields, expected {len(header)}"):
                return errs
            continue
        vals = {}
        for name, raw in zip(header, row):
            v, e = check_value(name, raw, props[name])
            vals[name] = v
            if e and err(f"{where}: {e}"):
                return errs
        for c in rules.get("constant_within_file", ()):
            if i == 0:
                first[c] = vals.get(c)
            elif vals.get(c) != first.get(c):
                if err(f"{where}: {c}={vals.get(c)!r} differs from the first row's {first.get(c)!r}"):
                    return errs
        if rules.get("call_is_row_index") and vals.get("call") is not None and vals["call"] != i:
            if err(f"{where}: call={vals['call']} but this is measured call {i}"):
                return errs
        t = vals.get("t")
        if rules.get("t_non_decreasing") and isinstance(t, float):
            if prev_t is not None and t < prev_t:
                if err(f"{where}: t={t!r} < previous t={prev_t!r}"):
                    return errs
            prev_t = t
    if n < rules.get("min_rows", 1):
        errs.append(f"{n} data rows, need at least {rules.get('min_rows', 1)}")
    pat = rules.get("file_name_pattern")
    if pat and path.name.startswith("timing_") and n:
        m = re.match(pat, path.name)
        if not m:
            errs.append(f"file name does not match {pat}")
        else:
            for k, v in m.groupdict().items():
                if str(first.get(k)) != v:
                    errs.append(f"file name says {k}={v} but the rows have {first.get(k)!r}")
    return errs[:max_errors]


def collect(paths) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(q for q in p.rglob("*.csv") if q.is_file())
        else:
            out.append(p)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+", help="CSV files and/or directories (searched recursively)")
    ap.add_argument("--schema", default=str(SCHEMA))
    ap.add_argument("--max-errors", type=int, default=10)
    ap.add_argument("--quiet", action="store_true", help="print only invalid files and the summary")
    a = ap.parse_args(argv)
    schema = load_schema(a.schema)
    files = collect(a.paths)
    if not files:
        print("no CSV files found", file=sys.stderr)
        return 1
    bad = 0
    for f in files:
        errs = validate_file(f, schema, a.max_errors) if f.exists() else ["no such file"]
        if errs:
            bad += 1
            print(f"INVALID {f}")
            for e in errs:
                print(f"  - {e}")
        elif not a.quiet:
            print(f"ok      {f}")
    print(f"{len(files) - bad}/{len(files)} valid against {Path(a.schema).name}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
