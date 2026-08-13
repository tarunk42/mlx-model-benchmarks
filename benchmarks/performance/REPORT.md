# Performance report: speed & memory

Local generation via [mlx-vlm](https://github.com/Blaizzy/mlx-vlm) (and
[mlx-lm](https://github.com/ml-explore/mlx-lm) for text-only architectures
mlx-vlm can't load — see Gemma-3-270M below) on Apple Silicon. Eleven model
variants: **Qwen3.5-0.8B** and **Qwen3.5-2B**, each at **4-bit**, **8-bit**,
and **bf16**; **Gemma-4-E4B** ("effective" 4B, MatFormer-style) at
**4-bit** and **8-bit** (bf16 ~16 GB, out of scope for this device); and
**Gemma-3-270M** at **4-bit**, **8-bit**, and **bf16** (`mlx-community` MLX
conversions).

Data source: `results/*.csv` — 3 short-prompt runs + 3 long-prompt runs per
model, via `scripts/run_benchmark.sh`.

## Prompts used

**Short prompt** (100 max tokens):
> In one sentence, what is the capital of France?

**Long prompt** (800 max tokens) — stored at `prompts/long_prompt.txt`, a
realistic backend-engineering question (also reused for the code-reasoning
quality eval, see `../quality/code_reasoning/`):

> You are a senior backend engineer. A production Python service processes incoming webhook events from a payment provider. The service currently has a race condition: two webhook deliveries for the same event ID can be processed concurrently, occasionally causing a customer to be charged twice because the idempotency check (a SELECT then INSERT into a Postgres table) is not atomic.
>
> 1. Explain precisely why the current SELECT-then-INSERT pattern is racy under concurrent requests.
> 2. Propose a concrete fix using Postgres primitives (mention the exact SQL/constraint you would use), and explain why it closes the race.
> 3. Write a short Python function (using psycopg2 or similar) implementing the fixed idempotent webhook handler, including how you would handle the case where the insert fails due to a duplicate.
> 4. Discuss one trade-off of your approach (e.g. performance, lock contention, or schema migration risk) and how you would mitigate it.
>
> Be precise and technically correct. Keep the whole answer under 500 words.

## Results

Averaged across 3 runs each (`scripts/summarize.py`):

| model | gen tok/s (short) | gen tok/s (long, 800 tok) | prompt tok/s (long, ~220 tok) | peak mem (long) | disk (HF cache) |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-0.8B-4bit  | 111.9 | 97.0 | 786.6 | 0.93 GB | 0.65 GB |
| Qwen3.5-0.8B-8bit  | 62.4  | 58.9 | 686.5 | 1.30 GB | 1.0 GB |
| Qwen3.5-0.8B-bf16  | 38.2  | 33.2 | 611.1 | 2.04 GB | 1.7 GB |
| Qwen3.5-2B-4bit    | 50.6  | 46.4 | 370.6 | 2.08 GB | 1.7 GB |
| Qwen3.5-2B-8bit    | 31.3  | 27.3 | 307.6 | 3.02 GB | 2.7 GB |
| Qwen3.5-2B-bf16    | 17.1  | 14.7 | 340.5 | 4.66 GB | 4.5 GB |
| Gemma-4-E4B-4bit   | 19.8  | 18.7 | 206.3 | 5.48 GB | 5.2 GB |
| Gemma-4-E4B-8bit   | 12.4  | 11.7 | 223.0 | 9.21 GB | 8.9 GB |
| Gemma-3-270M-4bit  | 342.5 | 186.5 | 1791.5 | 0.26 GB | 0.19 GB |
| Gemma-3-270M-8bit  | 235.8 | 148.3 | 2485.2 | 0.57 GB | 0.50 GB |
| Gemma-3-270M-bf16  | 143.2 | 94.1  | 2910.3 | 0.98 GB | 0.91 GB |

Total disk footprint of all eleven cached models: **27.8 GB**.

## Observations

- Generation speed scales roughly inversely with bit-width at fixed model
  size: 4-bit → 8-bit → bf16 costs ~1.6–1.9x speed each step at both
  0.8B and 2B (and ~1.6x from 4-bit to 8-bit for Gemma-4-E4B).
- Doubling parameter count (0.8B → 2B) roughly halves throughput at matched
  precision (e.g. 97.0 → 46.4 tok/s gen, 4-bit long-prompt).
- Gemma-4-E4B is markedly slower and heavier than either Qwen3.5 tier
  despite the "effective 4B" label: Gemma-4-E4B-4bit (18.7 tok/s gen,
  5.48 GB) is barely faster than Qwen3.5-2B-bf16 (14.7 tok/s, 4.66 GB) —
  a full bf16 2B model — while using more memory. At inference time it
  behaves like a genuinely bigger model than its name suggests.
- Peak memory scales with both size and precision, from 0.26 GB
  (Gemma-3-270M-4bit) to 9.21 GB (Gemma-4-E4B-8bit) — a 35x spread across
  the full matrix.
- Prompt (prefill) throughput is far higher than generation throughput
  everywhere (200–2900 tok/s vs 10–350 tok/s), as expected — prefill is
  parallel, generation is sequential/autoregressive. Gemma-4-E4B's prefill
  is noticeably slower than Qwen's at every tier, not just generation —
  Gemma-3-270M, being tiny, is the fastest model tested at everything.
- Gemma-3-270M is, unsurprisingly, dramatically faster and lighter than
  every other model here (up to 342 tok/s gen at 0.26 GB peak memory) —
  it has about 3x fewer parameters than the next-smallest model tested
  (Qwen3.5-0.8B). Its bf16 variant (94.1 tok/s, 0.98 GB) roughly matches
  Qwen3.5-0.8B-4bit (97.0 tok/s, 0.93 GB) and beats the 4-bit variants of
  Qwen3.5-2B and Gemma-4-E4B on both counts. Whether that speed is worth
  anything depends entirely on whether its output quality holds up
  — see the quality reports (short answer: it mostly doesn't).
- Gemma-3-270M's bf16 prefill (2910 tok/s) is the single fastest number in
  the whole matrix, faster even than its own 4-bit/8-bit prefill — small
  enough that quantization overhead outweighs the memory-bandwidth
  savings at this size for prompt processing specifically.

## Reproducing

```bash
source ../../.venv/bin/activate   # from this directory
source ../../env.sh
./scripts/run_benchmark.sh mlx-community/Qwen3.5-0.8B-4bit \
    results/qwen3.5-0.8b-4bit.csv
./scripts/run_benchmark.sh mlx-community/gemma-4-e4b-it-4bit \
    results/gemma-4-e4b-4bit.csv
# Gemma-3-270M needs the mlx_lm backend (3rd arg "lm") — mlx_vlm can't
# load its text-only architecture correctly.
./scripts/run_benchmark.sh mlx-community/gemma-3-270m-it-4bit \
    results/gemma-3-270m-4bit.csv lm
./scripts/run_benchmark.sh mlx-community/gemma-3-270m-it-bf16 \
    results/gemma-3-270m-bf16.csv lm
python scripts/summarize.py
```
