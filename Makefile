# Bytecode goes to .data/pycache: Apple's Python otherwise writes it under ~/Library/Caches.
export PYTHONPYCACHEPREFIX := $(CURDIR)/.data/pycache

.PHONY: ci ci-fast test
ci:
	ci/run.sh
ci-fast:
	ci/run.sh --fast
test:
	.venv/bin/python -m pytest -q -p no:cacheprovider
