# mlx_models

Local benchmarking + a small chat demo for Qwen3.5 (0.8B / 2B), Gemma-4-E4B,
and Gemma-3-270M running on Apple Silicon via
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) and
[mlx-lm](https://github.com/ml-explore/mlx-lm).

**[Full benchmark report index](benchmarks/REPORT.md)** — three separate
evals across all eleven model/precision variants: [performance](benchmarks/performance/REPORT.md)
(tok/s, memory, disk), [code-reasoning quality](benchmarks/quality/code_reasoning/REPORT.md)
(does it produce correct code?), and [instruction-following](benchmarks/quality/instruction_following/REPORT.md)
(does it obey literal, checkable constraints?). Headline finding: Gemma-4-E4B
beat every Qwen3.5 variant on both quality evals at the cost of being
about 2-5x slower at the same precision, while the tiny Gemma-3-270M (about
10-13x faster than Gemma-4-E4B at the same precision) scored the three worst results of the whole set
on both quality evals, at every precision tested.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-vs-quality-dark.svg">
  <img alt="Scatter plot of generation speed against instruction checks passed. Gemma-4-E4B passes 94 to 100 percent at 12 to 19 tokens per second; Gemma-3-270M passes 22 to 39 percent at 94 to 187 tokens per second; Qwen3.5 falls in between." src="docs/images/speed-vs-quality-light.svg">
</picture>

## Results at a glance

**Speed and memory.** Higher precision costs both: going from 4-bit to bf16
makes a model 2-3x slower and takes 2-4x the memory. Full numbers are in the
[performance report](benchmarks/performance/REPORT.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/speed-and-memory-dark.svg">
  <img alt="Bar charts of generation speed and peak memory for all eleven variants, from Gemma-3-270M 4-bit at 187 tokens per second and 0.3 GB to Gemma-4-E4B 8-bit at 12 tokens per second and 9.2 GB." src="docs/images/speed-and-memory-light.svg">
</picture>

**Instruction following.** Every variant can return valid JSON, but only
Gemma-4-E4B manages to avoid a letter, a word or punctuation when told to.
Details are in the
[instruction-following report](benchmarks/quality/instruction_following/REPORT.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/instruction-grid-dark.svg">
  <img alt="Grid of pass and fail results for 18 instruction checks across eleven model variants. Totals range from 4 of 18 for Gemma-3-270M 4-bit to 18 of 18 for Gemma-4-E4B 8-bit." src="docs/images/instruction-grid-light.svg">
</picture>

## Setup

Requirements: an **Apple Silicon Mac** (MLX runs on the Apple GPU) and
**Python 3** (results were produced on 3.14.7). Roughly **28 GB** of free
disk if you download every model.

```bash
git clone <this-repo> mlx_models
cd mlx_models
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` pins the exact package versions the benchmark results were
produced with.

### Models download on first use

Nothing is downloaded during setup. The first time a model is loaded — by the
web demo, a benchmark, or an eval — it is fetched from Hugging Face into
`.hf_cache/` inside this folder (see [Model cache](#model-cache)). All repos
are public, so no account or token is needed. Big models are slow on a slow
connection (Gemma-4-E4B-8bit is ~9 GB), and the web demo shows only a spinner
while its first request downloads, so you may prefer to pre-fetch:

```bash
source env.sh   # keeps the download inside .hf_cache/
python -c "from huggingface_hub import snapshot_download as d; d('mlx-community/gemma-3-270m-it-4bit')"
```

| Key in the demo / evals | Hugging Face repo | Backend | Size on disk |
|---|---|---|---:|
| `0.8b-4bit` / `0.8b-8bit` / `0.8b-bf16` | `mlx-community/Qwen3.5-0.8B-{4bit,8bit,bf16}` | mlx-vlm | 0.65 / 1.0 / 1.7 GB |
| `2b-4bit` / `2b-8bit` / `2b-bf16` | `mlx-community/Qwen3.5-2B-{4bit,8bit,bf16}` | mlx-vlm | 1.7 / 2.7 / 4.5 GB |
| `gemma4-e4b-4bit` / `gemma4-e4b-8bit` | `mlx-community/gemma-4-e4b-it-{4bit,8bit}` | mlx-vlm | 5.2 / 8.9 GB |
| `gemma3-270m-4bit` / `-8bit` / `-bf16` | `mlx-community/gemma-3-270m-it-{4bit,8bit,bf16}` | mlx-lm (text-only) | 0.19 / 0.50 / 0.91 GB |

(Gemma-4-E4B bf16, ~16 GB, was left out as too large for the test machine.)

## Launch the web demo

```bash
./start.sh   # installs + starts a macOS LaunchAgent (survives reboot, restarts on crash)
./stop.sh    # stops the demo and removes the LaunchAgent entirely
```

Then open **http://127.0.0.1:5050**. Pick a model, type a prompt (optionally
attach an image on the vision-capable models), and watch live tokens/sec.
"Enable thinking" works on Qwen3.5 and Gemma-4-E4B, and shows the model's
reasoning in grey above its answer; raise "Max tokens" so both fit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/demo-dark.png">
  <img alt="The web demo after Gemma-4-E4B 4-bit answered a question, with prompt speed, generation speed and peak memory shown below the answer." src="docs/images/demo-light.png" width="640">
</picture>

*Gemma-4-E4B 4-bit answering in the demo, with live speed and memory below.*

To run it in the foreground instead, without the LaunchAgent:

```bash
source .venv/bin/activate
python webdemo/app.py
```

Single Flask backend, one static HTML page, no build step. It keeps only one
model in memory at a time and swaps it when you change the dropdown.

Under the hood `start.sh` renders `webdemo/launchagent.plist.template` with this
checkout's path into `~/Library/LaunchAgents/com.tarunkashyap.mlxdemo.plist`.
Logs go to `webdemo/webdemo.log`. Check status with
`launchctl print gui/$(id -u)/com.tarunkashyap.mlxdemo`.

## Reproduce the benchmarks

```bash
source .venv/bin/activate
source env.sh
```

**Performance** (speed / memory) — one model per run; 3x a short prompt and 3x
a long prompt, capturing prompt tok/s, generation tok/s and peak memory:

```bash
./benchmarks/performance/scripts/run_benchmark.sh mlx-community/Qwen3.5-0.8B-4bit \
    benchmarks/performance/results/qwen3.5-0.8b-4bit.csv
# text-only architectures (Gemma-3-270M) need the mlx-lm backend:
./benchmarks/performance/scripts/run_benchmark.sh mlx-community/gemma-3-270m-it-4bit \
    benchmarks/performance/results/gemma-3-270m-4bit.csv lm
python benchmarks/performance/scripts/summarize.py
```

Don't run two benchmarks that write the same CSV at the same time — the rows
interleave.

**Instruction following** — 18 prompts with deterministic pass/fail checkers,
run against every model by default:

```bash
python benchmarks/quality/instruction_following/scripts/run_eval.py                 # all 11
python benchmarks/quality/instruction_following/scripts/run_eval.py --models 2b-8bit
```

**Code reasoning** — a single realistic bug-fix prompt, judged by reading the
output; the exact commands are at the bottom of
[its report](benchmarks/quality/code_reasoning/REPORT.md).

**Charts** — redraw the images in this README from the results files:

```bash
python benchmarks/make_charts.py
```

## Model cache

Weights are **not** stored in the system-wide `~/.cache/huggingface`. The
scripts pin `HF_HOME` to `.hf_cache/` in this folder, so everything stays
self-contained and separate from any other project's Hugging Face cache.
`webdemo/app.py`, `run_benchmark.sh` and `run_eval.py` all set it themselves;
for any other `mlx_vlm` / `huggingface_hub` command, run `source env.sh` first.

```bash
source .venv/bin/activate
source env.sh
hf cache ls      # what's downloaded
hf cache rm ...  # delete a model (see `hf cache rm --help`)
```

`.hf_cache/` is git-ignored — it is recreated by the first-use downloads above.

## Layout

```
mlx_models/
├── LICENSE                    MIT
├── requirements.txt           pinned dependencies
├── env.sh                     source this to point HF_HOME at .hf_cache/
├── start.sh / stop.sh         install + start / stop + remove the LaunchAgent
├── benchmarks/
│   ├── REPORT.md               index linking the three reports below
│   ├── make_charts.py          draws the README charts from the results files
│   ├── performance/            speed / memory / disk
│   │   ├── REPORT.md
│   │   ├── scripts/{run_benchmark.sh,summarize.py}
│   │   ├── prompts/long_prompt.txt
│   │   └── results/<model>.csv
│   └── quality/                output-quality evals
│       ├── code_reasoning/     REPORT.md, prompt.txt, outputs/<model>.txt
│       └── instruction_following/
│           ├── REPORT.md
│           ├── testcases.py    the 18 prompts + deterministic checkers
│           ├── scripts/run_eval.py
│           └── results/<model>.json
├── docs/images/               README charts and demo screenshots
└── webdemo/
    ├── app.py                  Flask backend (dispatches to mlx-vlm or mlx-lm)
    ├── static/index.html       single-page UI
    ├── launchagent.plist.template
    └── install_launchagent.sh / uninstall_launchagent.sh
```

Git-ignored and created locally: `.venv/`, `.hf_cache/`, `webdemo/webdemo.log`.

## License

The code, evals and reports in this repository are released under the
[MIT License](LICENSE).

Model weights are **not** part of this repository and keep their own licenses:
the Qwen3.5 models are Apache-2.0, while Gemma-4-E4B and Gemma-3-270M are under
Google's [Gemma Terms of Use](https://ai.google.dev/gemma/terms). Check the
license shown on each model's Hugging Face page before redistributing weights
or model outputs.
