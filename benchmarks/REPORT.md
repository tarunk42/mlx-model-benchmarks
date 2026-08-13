# MLX Benchmark Report — Index

Local evaluation of three model families via
[mlx-vlm](https://github.com/Blaizzy/mlx-vlm) and
[mlx-lm](https://github.com/ml-explore/mlx-lm) on Apple Silicon:
- **Qwen3.5-0.8B** and **Qwen3.5-2B**, each at 4-bit, 8-bit, and bf16
- **Gemma-4-E4B** ("effective" 4B, MatFormer-style), at 4-bit and 8-bit
  (bf16 ~16 GB — out of scope for this device)
- **Gemma-3-270M** (text-only, needs the `mlx-lm` backend — mlx-vlm can't
  load its architecture), at 4-bit, 8-bit, and bf16

Eleven model variants total (`mlx-community` MLX conversions). Three
separate evals, each isolating a different question:

| Report | Question it answers | Headline result |
|---|---|---|
| [performance/REPORT.md](performance/REPORT.md) | How fast, how much memory, how much disk? | Speed/memory scale predictably with size × bit-width; Gemma-3-270M is the fastest/lightest by far, Gemma-4-E4B the slowest/heaviest |
| [quality/code_reasoning/REPORT.md](quality/code_reasoning/REPORT.md) | Can it produce a *correct* fix for a realistic backend bug? | Only the two Gemma-4-E4B variants got the core fix right; the best Qwen3.5 answer still mishandles duplicates, and Gemma-3-270M produced no usable fix |
| [quality/instruction_following/REPORT.md](quality/instruction_following/REPORT.md) | Does it follow literal, checkable instructions? | Gemma-4-E4B-8bit is the only variant of all eleven to score 100%; Gemma-3-270M scores the three lowest of the whole set |

## Three findings worth internalizing

1. **Scaling behavior isn't consistent even within one family.** The
   code-reasoning eval showed scaling can be *non-monotonic* for
   open-ended correctness within Qwen3.5 (bigger/more-bits was sometimes
   worse), while the instruction-following eval showed the opposite
   (bigger/more-bits was never worse). Don't generalize one pattern to
   the other.
2. **Architecture/training can matter more than size or quantization —
   above some minimum capacity.** Gemma-4-E4B-4bit — close
   in size on disk to Qwen3.5-2B-bf16 (5.2 vs 4.5 GB) — beat every single
   Qwen3.5 variant on both quality evals. But Gemma-3-270M, the *same family*, scored at
   or near the bottom of both evals at **all three precisions tested**:
   family alone doesn't rescue a model once parameter count drops far
   enough, and quantization within that small size doesn't rescue it
   either. There's a floor below which "try a different model family" (or
   "try more bits") stops helping.
3. **Speed and quality trade off consistently across the whole matrix.**
   Gemma-3-270M is about 10-13x faster than Gemma-4-E4B at the same
   precision and scores far worse on both quality evals; Gemma-4-E4B is
   about 2-5x slower than Qwen3.5 at the same precision and scores better. There is no variant
   tested here that is both fast and reliably correct on non-trivial tasks.

## Layout

```
benchmarks/
├── REPORT.md                        this file
├── performance/
│   ├── REPORT.md
│   ├── scripts/{run_benchmark.sh,summarize.py}
│   ├── prompts/long_prompt.txt
│   └── results/{qwen3.5-<size>-<precision>,gemma-4-e4b-<precision>,gemma-3-270m-<precision>}.csv
└── quality/
    ├── code_reasoning/
    │   ├── REPORT.md
    │   ├── prompt.txt
    │   └── outputs/{qwen3.5-<size>-<precision>,gemma-4-e4b-<precision>,gemma-3-270m-<precision>}.txt
    └── instruction_following/
        ├── REPORT.md
        ├── testcases.py            18 deterministic pass/fail checkers
        ├── scripts/run_eval.py     dispatches to mlx_vlm or mlx_lm per model
        └── results/<model>.json    raw outputs + per-test verdicts
```

All three evals share the same workspace-local model cache (`../.hf_cache`,
see the top-level `README.md`).
