# TickJEPA: common tasks. Run from the repository root.
#
#   make venv    create .venv from the pinned lock (requirements-lock.txt), CPU torch preferred
#   make test    unit tests (CPU; about 2-4 minutes)
#   make smoke   end-to-end CPU smoke test: data, training, evaluation, three closed-loop
#                episodes and a timing cell (target: under 10 minutes on 2 CPUs)
#   make clean   remove .venv (runs/ and manifest.csv are left alone)
#
# `make test` and `make smoke` use .venv/bin/python if .venv exists, otherwise python3 (so an
# activated environment of your own works too). Variables: PYTHON (the interpreter that creates
# the venv), VENV, TORCH_INDEX (the PyTorch CPU wheel index; set it empty to use PyPI only).

PYTHON      ?= python3
VENV        ?= .venv
TORCH_INDEX ?= https://download.pytorch.org/whl/cpu
PY          := $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)

.PHONY: help venv test smoke clean

help:
	@sed -n '3,7p' Makefile

venv: $(VENV)/.installed

$(VENV)/.installed: requirements-lock.txt pyproject.toml
	@$(PYTHON) -c 'import sys; sys.exit(0 if sys.version_info[:2] in ((3, 12), (3, 13)) else "the lock needs Python 3.12 or 3.13; set PYTHON=python3.12 (or 3.13)")'
	$(PYTHON) -m venv $(VENV)
	@# Use the CPU index only if it answers: an unreachable extra index makes pip retry every package.
	@if [ -n "$(TORCH_INDEX)" ] && $(PYTHON) -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1] + "/torch/", timeout=15)' "$(TORCH_INDEX)" 2>/dev/null; then \
	  echo "== installing the lock, CPU torch from $(TORCH_INDEX)"; \
	  $(VENV)/bin/python -m pip install -r requirements-lock.txt --extra-index-url "$(TORCH_INDEX)"; \
	else \
	  echo "== $(TORCH_INDEX) not reachable: installing the lock from PyPI only (torch then brings CUDA wheels, about 2.4 GB more on Linux x86_64)"; \
	  $(VENV)/bin/python -m pip install -r requirements-lock.txt; \
	fi
	$(VENV)/bin/python -m pip install --no-deps --no-build-isolation -e .
	@touch $@

test:
	$(PY) -m unittest discover -s tests

smoke:
	$(PY) tools/smoke.py

clean:
	rm -rf $(VENV)
