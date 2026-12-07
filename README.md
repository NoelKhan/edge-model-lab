# edge-model-lab

Find small models that fit your hardware, then measure them on it.

- **Model Scout** — describe a device and a job; it searches the Hugging Face Hub,
  filters by licence, format (GGUF, ONNX, TFLite, MLX) and memory fit, and returns a
  ranked shortlist with the reasons. When Ollama is running, a local model helps turn
  the job text into search terms and writes a one-line summary per pick. Sizes,
  licences and parameter counts always come from Hub metadata, never from the model.
- **Quantisation Lab** — benches one model at several quantisations (F16, Q8_0, Q5_K_M,
  Q4_K_M, Q3_K_M by default) with Edge Bench, into the same leaderboard, and charts quality
  lost against memory saved. Answers "how small can it get before it gets dumb?".
- **Edge Bench** — runs a prompt suite against an Ollama model and records tokens/s,
  first-token latency, peak RAM and a pass rate into a local SQLite leaderboard.
  Scout reads it back: models you have benched on a device rank higher and show
  their measured numbers.

Design: [`docs/superpowers/specs/2026-12-04-edge-model-lab-design.md`](../docs/superpowers/specs/2026-12-04-edge-model-lab-design.md).

## Use it

No install needed; Python 3.9+ and the standard library only.

```bash
bin/scout devices
bin/scout find --device pi5-8gb --task "summarise call sheets"
bin/scout find --device esp32-s3-8mb --task "wake word" --show-rejected
bin/scout find --device mac-m4-24gb --task "chat model under 3B" --json
bin/scout find --device pi5-4gb --task "transcribe self-tapes" --report html

bin/bench run --model mistral:7b-instruct --suite suites/call-sheet.json
bin/bench run --model hf.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF:Q4_K_M --suite suites/smoke.json --pull
bin/bench leaderboard --format md

bin/bench sweep --suite suites/quant-quality.json --pull --report html   # Quantisation Lab
bin/bench sweep-report                                                   # list sweeps
bin/bench sweep-report --sweep <id> --report md                          # rebuild a report
```

`bench sweep` defaults to `--repo bartowski/Qwen2.5-1.5B-Instruct-GGUF` and
`--quants F16,Q8_0,Q5_K_M,Q4_K_M,Q3_K_M` (`LABEL=TAG` when the Ollama tag differs from the
label you want in the report). Pick a repo whose file names carry the quant: Qwen's own
repo names its full-precision file `fp16`, which Ollama refuses to pull as a tag. Each quant is pulled as `hf.co/<repo>:<tag>` (only with
`--pull`; about 7.7 GB for the default five), benched like `bench run`, and stored with a sweep
id. The report compares each quant with the first one (or `--baseline`): size on disk (from
Ollama), memory saved, peak RAM, score, quality lost in points, speed, and the prompts that
started failing. The verdict names the smallest quant within 5 points of the baseline.
Design: [`docs/superpowers/specs/2026-12-05-quantisation-lab-design.md`](../docs/superpowers/specs/2026-12-05-quantisation-lab-design.md).

Useful flags: `--no-llm` (keyword plan only), `--any-license` / `--license mit`,
`--allow-gated`, `--refresh` (skip the 24 h Hub cache), `--debug` (tracebacks).
`--pull` downloads into Ollama's own store (`~/.ollama`); without it Bench only uses
models you already have.

Device profiles (memory budget for the model, formats):

| id             | budget       | formats                    |
| -------------- | ------------ | -------------------------- |
| `mac-m4-24gb`  | 16 GB        | gguf, mlx, onnx            |
| `pi5-8gb`      | 6 GB         | gguf, onnx, tflite         |
| `pi5-4gb`      | 2.5 GB       | gguf, onnx, tflite         |
| `esp32-s3-8mb` | 4 MB weights | tflite (TinyML tasks only) |

Add or override profiles with JSON files in `devices/`, e.g.
`{"id": "jetson-orin-nano", "name": "Jetson Orin Nano 8 GB", "budget_gb": 6, "formats": ["gguf", "onnx"]}`.

Estimated RAM = file size × 1.1 + 0.4 GB runtime (not for TFLite) + 0.1 GB KV cache per
1B parameters at 2k context.

Suites are JSON (`suites/*.json`): each prompt has checks — `contains_any`,
`contains_all`, `not_contains`, `regex`, `max_words`, `json_valid`. The score is the
fraction of checks passed. Bench uses temperature 0, seed 42, `num_ctx` 2048.

Everything it writes (leaderboard, Hub cache, reports, CI logs) lives in the
git-ignored `.data/` folder (override with `EML_DATA_DIR`).

## Example (M4, 2026-12-05)

```
$ bin/bench run --model mistral:7b-instruct --suite suites/call-sheet.json
  my-call-time       20.5 tok/s  ttft 1346 ms  score 1.00
  summary-json       20.3 tok/s  ttft 474 ms  score 1.00
  one-line           19.4 tok/s  ttft 517 ms  score 1.00
run 1: 20.3 tok/s median, TTFT 517 ms, peak RAM 4456 MB, score 1.00

$ bin/scout find --device pi5-8gb --task "summarise call sheets" --no-llm --top 5
#  repo                                  file    params  est RAM  licence     score
1  peasantsmith/GLM-5.3-Flash-Maya-GGUF  Q4_K_M  1.2B    1.2 GB   mit         84.7
2  HuggingFaceTB/SmolLM2-135M-Instruct   onnx    135M    1.0 GB   apache-2.0  74.7
3  distilbert/distilgpt2                 tflite  88M     0.3 GB   apache-2.0  73.6
4  Qwen/Qwen2.5-1.5B-Instruct-GGUF       Q4_K_M  1.8B    1.7 GB   apache-2.0  72.7
5  XHToken/Spark-X2.6-4B-GGUF            Q4_K_M  4.4B    4.5 GB   apache-2.0  71.3
```

## Example: Quantisation Lab (M4, 2026-12-05)

```
$ bin/bench sweep --suite suites/quant-quality.json --pull --report html
Q3_K_M is the smallest quant within 5 points of F16: 73% less memory, 5.0 points lost.
```

| quant  | size   | memory saved | peak RAM | score | quality lost | tok/s | newly failing           |
| ------ | ------ | ------------ | -------- | ----- | ------------ | ----- | ----------------------- |
| F16    | 3.1 GB | 0%           | 3061 MiB | 0.93  | 0.0 pts      | 36.8  |                         |
| Q8_0   | 1.6 GB | 47%          | 1681 MiB | 0.93  | 0.0 pts      | 66.4  |                         |
| Q5_K_M | 1.1 GB | 64%          | 1184 MiB | 0.96  | -2.5 pts     | 88.0  |                         |
| Q4_K_M | 1.0 GB | 68%          | 1051 MiB | 0.93  | 0.0 pts      | 100.2 |                         |
| Q3_K_M | 0.8 GB | 73%          | 897 MiB  | 0.88  | 5.0 pts      | 88.3  | translate, word-problem |

For this 1.5B model Q4_K_M keeps F16's score at a third of the memory and 2.7x the speed;
Q3_K_M is where it starts to slip. Each of the 20 prompts is worth 5 points, so one failed
check moves the score by about 2.5; treat a single step as noise.

## CI: local first

```bash
ci/run.sh --fast   # preflight, compile + pyflakes, pytest; no network, no Ollama (~5 s)
ci/run.sh          # adds the live stage: real Ollama smoke bench (skips if Ollama is down)
STAGES=unit ci/run.sh
```

Logs and a Markdown + JSON report go to `.data/ci/<run>/`. `EML_LIVE_MODEL` picks the
live model (default `mistral:7b-instruct`).

Cloud CI runs **only on demand**: `scripts/cloud-ci.sh [--ref <branch>] [--yes]`
dispatches `.github/workflows/edge-model-lab-ci.yml` (`workflow_dispatch` only), shows an
estimate first, watches the run and downloads the report. Pushes never start it, and
Projects CI skips this folder.

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the local checks and good first areas, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md). This project is developed in the maintainer's Self-made monorepo and published here; references to `scripts/ci/` or root `.github/workflows/` point to that monorepo.

## License

MIT, see [LICENSE](LICENSE).
