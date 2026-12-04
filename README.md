# edge-model-lab

Find small models that fit your hardware, then measure them on it.

- **Model Scout**: describe a device and a job; it searches the Hugging Face Hub,
  filters by licence, format and memory fit, and returns a ranked shortlist with reasons.
- **Edge Bench**: runs a model in Ollama on your own prompts and records tokens/s,
  first-token latency, peak RAM and a score into a local leaderboard that Scout reads back.

Design: `docs/superpowers/specs/2026-12-04-edge-model-lab-design.md` (repo root).

## Local CI

```bash
ci/run.sh --fast   # compile, pyflakes, pytest; no network, no Ollama
ci/run.sh          # adds the live Ollama smoke bench when Ollama is running
```
