PYTHON ?= python3.12
VENV := .venv
PY := $(VENV)/bin/python

.PHONY: setup doctor setup-personamem

setup:
	@test -f "$(VENV)/pyvenv.cfg" || "$(PYTHON)" -m venv "$(VENV)"
	@"$(PY)" -c 'import sys; sys.exit(0 if sys.prefix != sys.base_prefix and sys.version_info >= (3, 12) else "Expected a Python 3.12+ virtual environment")'
	@"$(PY)" -m pip --version >/dev/null 2>&1 || "$(PY)" -m ensurepip --default-pip
	# An editable checkout can claim the same version as the published wheel.
	"$(PY)" -m pip install --force-reinstall --only-binary=octop-memory -r requirements.txt
	"$(PY)" -m pip install -e '.[data]' -r requirements-dev.txt
	@$(MAKE) doctor

doctor:
	"$(PY)" -m pip check
	"$(PY)" scripts/doctor.py
	@"$(VENV)/bin/memory-evals" list >/dev/null

setup-personamem: setup
	"$(PY)" scripts/prepare_personamem.py
