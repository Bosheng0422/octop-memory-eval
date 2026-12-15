PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup doctor setup-personamem dashboard

setup:
	@test -f "$(VENV)/pyvenv.cfg" || "$(PYTHON)" -m venv "$(VENV)"
	@"$(PY)" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info >= (3, 12) else "Expected a Python 3.12+ virtual environment")'
	@"$(PY)" -m pip --version >/dev/null 2>&1 || "$(PY)" -m ensurepip --default-pip
	# Refresh the eval metadata and the published memory wheel in the same
	# transaction so an older editable install cannot retain a stale pin.
	"$(PY)" -m pip install --force-reinstall --only-binary=octop-memory -e . -r requirements.txt
	"$(PY)" -m pip install -r requirements-data.txt -r requirements-dev.txt
	@$(MAKE) doctor

doctor:
	"$(PY)" -m pip check
	"$(PY)" scripts/doctor.py
	@"$(VENV)/bin/memory-evals" list >/dev/null

setup-personamem: setup
	"$(PY)" scripts/prepare_personamem.py

PORT ?= 8771
dashboard:
	"$(PY)" -m memory_evals dashboard --port $(PORT)
