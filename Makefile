# TickJEPA: common tasks. Run from the repository root.
#
#   make venv    create .venv from the pinned lock (requirements-lock.txt), CPU torch preferred
#   make test    unit tests and the examples/ tests (CPU; about 2-4 minutes)
#   make smoke   end-to-end CPU smoke test: data, training, evaluation, three closed-loop
#                episodes and a timing cell (target: under 10 minutes on 2 CPUs)
#   make cliff   the plan-age cliff in simulation: 180 exact-model episodes under constant latencies
#                and three replan periods, then crashes by the age of the executed plan (no weights
#                needed; about 10 minutes with WORKERS=4)
#   make figures the paper's numbers, tables and figures from the released data (data/manifest.csv)
#                into runs/figures/ (docs/REPRODUCE.md; no weights or simulation; under a minute)
#   make clean   remove .venv (runs/ and manifest.csv are left alone)
#
# `make test` and `make smoke` use .venv/bin/python if .venv exists, otherwise python3 (so an
# activated environment of your own works too). Variables: PYTHON (the interpreter that creates
# the venv; by default the first of python3.13, python3.12 and python3 that is 3.12 or 3.13),
# VENV, TORCH_INDEX (the PyTorch CPU wheel index; set it empty to use PyPI only), WORKERS
# (parallel sweep workers for `make cliff`, two threads each).

OK_PYTHON    = $(shell for p in python3.13 python3.12 python3; do $$p -c 'import sys; sys.exit(sys.version_info[:2] not in ((3, 12), (3, 13)))' 2>/dev/null && { echo $$p; break; }; done)
PYTHON      ?= $(or $(OK_PYTHON),python3)
VENV        ?= .venv
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
WORKERS     ?= 4
PY          := $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)

.PHONY: help venv test smoke cliff figures clean

help:
	@sed -n '3,12p' Makefile

venv: $(VENV)/.installed

$(VENV)/.installed: requirements-lock.txt pyproject.toml
	@$(PYTHON) -c 'import sys; v = "%d.%d" % sys.version_info[:2]; sys.exit(0 if v in ("3.12", "3.13") else f"$(PYTHON) is Python {v}; the lock needs 3.12 or 3.13 and none was found on PATH. Install one (for example: uv python install 3.13, or conda create -n tickjepa python=3.13) and run make venv PYTHON=python3.13")'
	@echo "== creating $(VENV) with $(PYTHON) ($$($(PYTHON) -c 'import platform; print(platform.python_version())'))"
	$(PYTHON) -m venv $(VENV)
	@# Use the CPU index only if it answers: an unreachable extra index makes pip retry every package.
	@if [ -n "$(TORCH_INDEX)" ] && $(PYTHON) -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1] + "/torch/", timeout=15)' "$(TORCH_INDEX)" 2>/dev/null; then \
	  echo "== installing the lock, CPU torch from $(TORCH_INDEX)"; \
	  $(VENV)/bin/python -m pip install --disable-pip-version-check -r requirements-lock.txt --extra-index-url "$(TORCH_INDEX)"; \
	else \
	  echo "== $(TORCH_INDEX) not reachable: installing the lock from PyPI only (torch then brings CUDA wheels, about 2.4 GB more on Linux x86_64)"; \
	  $(VENV)/bin/python -m pip install --disable-pip-version-check -r requirements-lock.txt; \
	fi
	$(VENV)/bin/python -m pip install --disable-pip-version-check --no-deps --no-build-isolation -e .
	@touch $@

test:
	$(PY) -m unittest discover -s tests
	$(PY) -m unittest discover -s examples

smoke:
	$(PY) scripts/smoke.py

CLIFF_GRID := configs/exploratory/cliff_plan_age_exact_esc2.yaml
cliff:
	@mkdir -p runs/cliff
	@pids=; for i in $$(seq 0 $$(( $(WORKERS) - 1 ))); do \
	  $(PY) -m latmpc.sweep --grid $(CLIFF_GRID) --manifest manifest.csv --log-dir runs/cliff \
	    --worker $$i/$(WORKERS) --threads 2 > runs/cliff/worker-$$i.log 2>&1 & pids="$$pids $$!"; \
	done; rc=0; for p in $$pids; do wait $$p || rc=1; done; tail -qn1 runs/cliff/worker-*.log; \
	if [ $$rc -ne 0 ]; then echo "== a sweep worker failed: see runs/cliff/worker-*.log" >&2; exit 1; fi
	$(PY) scripts/cliff/plan_age.py --manifest manifest.csv --out-dir runs/cliff | sed -n '/^## exact/,$$p'

figures:
	$(PY) tools/make_figures.py --manifest data/manifest.csv --out runs/figures

clean:
	rm -rf $(VENV)
