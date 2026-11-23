"""Preflight for a Jetson Orin (L-10c): `python3 -m latmpc.timing.doctor [--inventory]`.

Prints a PASS / WARN / FAIL table and writes ``runs/doctor/<hostname>.json``. It only reads:
it never runs sudo, never changes a power mode, never starts jetson_clocks. It must not crash
off-device: every check is wrapped, and on a machine without ``/etc/nv_tegra_release`` the
Jetson-only failures are reported as WARN (the exit code is then 0).

[assume, verify on device] everything below was written without a Jetson:
* ``/etc/nv_tegra_release`` first line looks like ``# R36 (release), REVISION: 4.3, ...``; JetPack 6.2
  is L4T R36.4.x (the exact revision is not checked, only major 36).
* ``/etc/nvpmodel.conf`` lists modes as ``< POWER_MODEL ID=<n> NAME=<name> >``; ``nvpmodel -q``
  prints the mode name on one line and its ID on the next, and works without sudo.
* ``trtexec`` is on PATH or at ``/usr/src/tensorrt/bin/trtexec``.
* One tegrastats line within a few seconds, with a ``VDD_IN`` (or ``VIN_SYS_5V0``) rail.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
NV_TEGRA_RELEASE = "/etc/nv_tegra_release"
NVPMODEL_CONF = "/etc/nvpmodel.conf"
TRTEXEC_FALLBACK = "/usr/src/tensorrt/bin/trtexec"   # [assume] JetPack path
_MODE_RE = re.compile(r"<\s*POWER_MODEL\s+ID=(\d+)\s+NAME=([^\s>]+)\s*>")
VERIFY = "[assume, verify]"


def parse_nvpmodel_conf(text: str) -> list[dict]:
    """Modes from ``/etc/nvpmodel.conf`` text: ``[{"id": int, "name": str}, ...]``."""
    return [{"id": int(i), "name": n} for i, n in _MODE_RE.findall(text)]


def parse_nvpmodel_query(text: str) -> dict:
    """``nvpmodel -q`` output -> ``{"name": str|None, "id": int|None}``. [assume] name line, then ID line."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    name = idv = None
    for i, ln in enumerate(lines):
        if ln.startswith("NV Power Mode"):
            name = ln.split(":", 1)[-1].strip()
            if i + 1 < len(lines) and lines[i + 1].lstrip("-").isdigit():
                idv = int(lines[i + 1])
    return {"name": name, "id": idv}


def parse_l4t(text: str) -> dict:
    """``# R36 (release), REVISION: 4.3, ...`` -> ``{"major": 36, "revision": "4.3"}`` (None if absent)."""
    m = re.search(r"R(\d+)\s*\(release\)\s*,\s*REVISION:\s*([\d.]+)", text)
    return {"major": int(m.group(1)) if m else None, "revision": m.group(2) if m else None}


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return None


class Report:
    def __init__(self, on_jetson: bool):
        self.on_jetson = on_jetson
        self.items: list[dict] = []

    def add(self, name: str, status: str, detail: str = "", **data) -> None:
        self.items.append({"name": name, "status": status, "detail": detail, "data": data})

    def need(self, name: str, ok: bool, ok_detail: str, bad_detail: str, **data) -> None:
        """PASS if ok; else FAIL on a Jetson and WARN elsewhere (expected off-device)."""
        if ok:
            self.add(name, PASS, ok_detail, **data)
        else:
            self.add(name, FAIL if self.on_jetson else WARN,
                     bad_detail + ("" if self.on_jetson else " (not a Jetson)"), **data)

    def get(self, name: str) -> dict | None:
        return next((i for i in self.items if i["name"] == name), None)


def _safe(rep: Report, name: str, fn) -> None:
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - the doctor must never crash
        rep.add(name, WARN, f"check raised {exc.__class__.__name__}: {exc}")


def _run(cmd: list[str], timeout: float = 10.0) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return (r.stdout or "") + (r.stderr or "")


def check_l4t(rep: Report) -> None:
    txt = _read(NV_TEGRA_RELEASE)
    if txt is None:
        rep.add("L4T / JetPack", WARN, f"{NV_TEGRA_RELEASE} not found: not a Jetson", release=None)
        return
    info = parse_l4t(txt)
    first = txt.splitlines()[0].strip() if txt.strip() else ""
    ok = info["major"] == 36
    rep.add("L4T / JetPack", PASS if ok else WARN,
            f"{first}  (JetPack 6.x = L4T R36 {VERIFY})", release=first, **info)


def check_python(rep: Report) -> None:
    v = sys.version_info
    rep.add("Python", PASS if v >= (3, 10) else FAIL,
            f"{platform.python_version()} ({sys.executable}); need >= 3.10",
            version=platform.python_version(), machine=platform.machine())


def check_torch(rep: Report) -> None:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        rep.need("torch", False, "", f"not importable: {exc}")
        rep.need("torch CUDA", False, "", "torch missing")
        return
    rep.add("torch", PASS, f"{torch.__version__} (cuda build: {torch.version.cuda})",
            version=torch.__version__, cuda_build=torch.version.cuda)
    avail = bool(torch.cuda.is_available())
    name = torch.cuda.get_device_name(0) if avail else None
    cap = list(torch.cuda.get_device_capability(0)) if avail else None
    rep.need("torch CUDA", avail, f"available: {name}, capability {cap}",
             "torch.cuda.is_available() is False (a CPU-only wheel? need NVIDIA's JetPack wheel)",
             available=avail, device_name=name, capability=cap)


def check_gpu_op(rep: Report) -> None:
    try:
        import torch
    except Exception:  # noqa: BLE001
        rep.need("GPU torch op", False, "", "skipped: no torch")
        return
    if not torch.cuda.is_available():
        rep.need("GPU torch op", False, "", "skipped: no CUDA")
        return
    a = torch.randn(256, 256, device="cuda")
    t0 = time.perf_counter()
    b = (a @ a).sum()
    torch.cuda.synchronize()
    ok = bool(torch.isfinite(b).item())
    rep.need("GPU torch op", ok, f"256x256 matmul ok ({(time.perf_counter() - t0) * 1e3:.1f} ms incl. warm-up)",
             "matmul gave a non-finite result")


def check_trt(rep: Report) -> None:
    try:
        import tensorrt
        rep.add("tensorrt (python)", PASS, f"{tensorrt.__version__}", version=tensorrt.__version__)
    except Exception as exc:  # noqa: BLE001
        rep.need("tensorrt (python)", False, "",
                 f"not importable ({exc.__class__.__name__}); venv needs --system-site-packages")
    exe = shutil.which("trtexec") or (TRTEXEC_FALLBACK if Path(TRTEXEC_FALLBACK).exists() else None)
    rep.need("trtexec", exe is not None, str(exe), f"not on PATH, nor at {TRTEXEC_FALLBACK} {VERIFY}",
             path=exe)


def check_ort(rep: Report) -> None:
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        rep.add("onnxruntime", PASS, f"{ort.__version__}: {', '.join(prov)}",
                version=ort.__version__, providers=prov)
    except Exception as exc:  # noqa: BLE001
        rep.add("onnxruntime", WARN, f"not importable ({exc.__class__.__name__}); needed for the ORT backend only")


def read_one_tegrastats_line(exe: str, timeout: float = 6.0) -> str | None:
    """Start tegrastats, return its first output line within ``timeout`` s, then stop it."""
    proc = subprocess.Popen([exe, "--interval", "200"], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1)
    box: list[str] = []

    def pump():
        try:
            line = proc.stdout.readline()
            if line:
                box.append(line)
        except Exception:  # noqa: BLE001
            pass

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    th.join(timeout)
    proc.terminate()
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
    return box[0].strip() if box else None


def check_tegrastats(rep: Report) -> None:
    from latmpc.timing.tegrastats import parse_line
    exe = shutil.which("tegrastats")
    if exe is None:
        rep.need("tegrastats", False, "", "not on PATH")
        return
    line = read_one_tegrastats_line(exe)
    if not line:
        rep.add("tegrastats", FAIL if rep.on_jetson else WARN, f"{exe}: no output within 6 s "
                "(may need sudo on some releases, VERIFY)")
        return
    d = parse_line(line)
    if d["power_mw"] is None:
        rep.add("tegrastats", WARN, f"line parsed but no total-power rail {VERIFY}; rails seen: "
                f"{sorted(d['rails'])}. Fix POWER_RAILS in latmpc/timing/tegrastats.py", sample=line)
    else:
        rep.add("tegrastats", PASS, f"power {d['power_mw']:.0f} mW, GPU {d['gpu_util']}%@{d['gpu_mhz']} MHz, "
                f"temps {d['temps']}", sample=line, power_mw=d["power_mw"], rails=sorted(d["rails"]))


def check_nvpmodel(rep: Report) -> None:
    exe = shutil.which("nvpmodel")
    conf = _read(NVPMODEL_CONF)
    modes = parse_nvpmodel_conf(conf) if conf else []
    if exe is None:
        rep.need("nvpmodel -q", False, "", "nvpmodel not on PATH")
    else:
        out = _run([exe, "-q"])
        cur = parse_nvpmodel_query(out)
        rep.need("nvpmodel -q", cur["name"] is not None,
                 f"current mode: {cur['name']} (ID {cur['id']})",
                 f"could not parse output {VERIFY}: {out.strip()[:120]!r}", current=cur)
    if conf is None:
        rep.need("nvpmodel modes", False, "", f"{NVPMODEL_CONF} not found")
    else:
        lst = "; ".join(f"{m['id']}={m['name']}" for m in modes)
        rep.need("nvpmodel modes", bool(modes), f"{lst}  {VERIFY} (POWER_MODEL ID/NAME format)",
                 f"no '< POWER_MODEL ID=.. NAME=.. >' lines {VERIFY}", modes=modes)


def check_system(rep: Report) -> None:
    jc = shutil.which("jetson_clocks")
    rep.need("jetson_clocks", jc is not None, f"{jc} (the doctor never runs it)", "not on PATH", path=jc)
    n = os.cpu_count()
    try:
        aff = len(os.sched_getaffinity(0))
    except AttributeError:
        aff = n
    rep.add("CPUs", PASS if (n or 0) >= 6 or not rep.on_jetson else WARN,
            f"{n} logical, {aff} usable (Orin Nano: 6 cores; configs/orin pins sim 4-5, ctrl 0-3, [assume])",
            cpus=n, usable=aff)
    mem = _read("/proc/meminfo") or ""
    m = re.search(r"MemTotal:\s+(\d+)\s*kB", mem)
    a = re.search(r"MemAvailable:\s+(\d+)\s*kB", mem)
    if m:
        avail = f"{int(a.group(1)) / 1048576:.1f}" if a else "?"
        rep.add("Memory", PASS, f"{int(m.group(1)) / 1048576:.1f} GiB total, {avail} GiB available",
                total_kb=int(m.group(1)))
    else:
        rep.add("Memory", WARN, "/proc/meminfo unreadable")
    free = shutil.disk_usage(".").free / 2**30
    rep.add("Free disk (cwd)", PASS if free >= 5 else WARN, f"{free:.1f} GiB (engines + traces need a few GiB)",
            free_gib=round(free, 2))


def run_checks() -> Report:
    on_jetson = Path(NV_TEGRA_RELEASE).exists()
    rep = Report(on_jetson)
    for name, fn in (("L4T / JetPack", check_l4t), ("Python", check_python), ("torch", check_torch),
                     ("GPU torch op", check_gpu_op), ("tensorrt", check_trt), ("onnxruntime", check_ort),
                     ("tegrastats", check_tegrastats), ("nvpmodel", check_nvpmodel),
                     ("system", check_system)):
        _safe(rep, name, lambda fn=fn: fn(rep))
    return rep


def format_table(rep: Report) -> str:
    w = max(len(i["name"]) for i in rep.items) if rep.items else 10
    lines = [f"{'check'.ljust(w)}  status  detail", "-" * (w + 40)]
    for i in rep.items:
        lines.append(f"{i['name'].ljust(w)}  {i['status']:<6}  {i['detail']}")
    n = {s: sum(i["status"] == s for i in rep.items) for s in (PASS, WARN, FAIL)}
    lines.append(f"\n{n[PASS]} PASS, {n[WARN]} WARN, {n[FAIL]} FAIL"
                 + ("" if rep.on_jetson else "  (not a Jetson: device checks are WARN by design)"))
    return "\n".join(lines)


def inventory_block(rep: Report) -> str:
    """Markdown to paste into experiments/hardware-inventory.md (values are as read, unverified)."""
    def g(n, k, d="?"):
        return ((rep.get(n) or {}).get("data", {}) or {}).get(k, d)
    cur = g("nvpmodel -q", "current", {}) or {}
    modes = g("nvpmodel modes", "modes", []) or []
    lines = [f"### {socket.gethostname()} (doctor, {time.strftime('%Y-%m-%d')})", "",
             f"- L4T: {g('L4T / JetPack', 'release')}",
             f"- Python: {g('Python', 'version')} on {g('Python', 'machine')}",
             f"- torch: {g('torch', 'version')} (CUDA build {g('torch', 'cuda_build')}); "
             f"GPU: {g('torch CUDA', 'device_name')}, capability {g('torch CUDA', 'capability')}",
             f"- TensorRT: {g('tensorrt (python)', 'version', 'not importable')}; trtexec: {g('trtexec', 'path', 'none')}",
             f"- onnxruntime: {g('onnxruntime', 'version', 'not importable')} {g('onnxruntime', 'providers', '')}",
             f"- Power mode now: {cur.get('name')} (ID {cur.get('id')}); modes: "
             + (", ".join(f"{m['id']}={m['name']}" for m in modes) or "unknown"),
             f"- CPUs: {g('CPUs', 'cpus')}; RAM: {int(g('Memory', 'total_kb', 0)) / 1048576:.1f} GiB; "
             f"free disk {g('Free disk (cwd)', 'free_gib')} GiB",
             f"- jetson_clocks: {g('jetson_clocks', 'path', 'none')}",
             f"- tegrastats sample: `{g('tegrastats', 'sample', 'none')}`", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", default="runs/doctor")
    ap.add_argument("--inventory", action="store_true", help="also print a Markdown inventory block")
    a = ap.parse_args(argv)
    rep = run_checks()
    print(format_table(rep))
    out = Path(a.out_dir) / f"{socket.gethostname()}.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"hostname": socket.gethostname(), "on_jetson": rep.on_jetson,
                                   "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": rep.items},
                                  indent=2, default=str))
        print(f"wrote {out}")
    except OSError as exc:
        print(f"could not write {out}: {exc}", file=sys.stderr)
    if a.inventory:
        print("\n" + inventory_block(rep))
    return 1 if rep.on_jetson and any(i["status"] == FAIL for i in rep.items) else 0


if __name__ == "__main__":
    raise SystemExit(main())
