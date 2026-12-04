.PHONY: ci ci-fast test
ci:
	ci/run.sh
ci-fast:
	ci/run.sh --fast
test:
	.venv/bin/python -m pytest -q
