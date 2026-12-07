# Contributing to edge-model-lab

Thanks for your interest! edge-model-lab is Model Scout (find small models that fit your hardware), Edge Bench (measure them through Ollama) and the Quantisation Lab. Issues, ideas and pull
requests are all welcome, from first-time contributors too.

## Getting started

You need: Python 3.9+ (standard library only for the core); Ollama for benchmarks.

```bash
ci/run.sh --fast            # creates .venv and runs the unit tests
bin/scout --help
bin/bench --help
```

## Checks

CI runs locally, so you get the same results on your machine as the maintainer:

```bash
ci/run.sh --fast            # quick: static checks and unit tests
ci/run.sh                   # + live stage (needs Ollama and a small model)
```

Please run the quick checks before opening a pull request, and add or update
tests for any behaviour you change.

## Good places to start

- device profiles for more boards (Jetson, Rockchip, Coral, phones)
- benchmark suites for new jobs
- a llama.cpp or MLX backend beside Ollama
- more Hugging Face model families in Scout's ranking

Issues labelled `good first issue` or `help wanted` are a good way in. If you
plan something bigger, open an issue first so we can agree on the approach.

## Pull requests

- Keep each pull request to one change, with a short description of what and why.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/),
  e.g. `feat: add fountain sides parser` or `fix: handle empty transcripts`.
- Unit tests never touch the network or a real model: use the fakes in `tests/fakes.py` and the recorded Hugging Face fixtures.

How changes land: this repository is published from the maintainer's main
workspace. Accepted pull requests are applied there with your authorship kept,
then synced back here, so your PR may be closed as "merged upstream" instead of
merged with the button. Your commits and credit stay intact.

## Code of conduct

Be kind and constructive. See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
