# Instruction-following eval

18 prompts, each with one or more literal, mechanically-checkable
constraints (word/sentence counts, required/forbidden words, output format,
stacked multi-constraint instructions) — modeled after Google's IFEval
methodology. Every check is a deterministic function in `testcases.py`, so
scoring needs no human or LLM judgment call, unlike the code-reasoning eval.

**Settings:** `temperature=0.0`, `enable_thinking=False` for the Qwen3.5
models; thinking was also left off for Gemma-4-E4B, and Gemma-3-270M has no
such mode (this tests literal compliance, not reasoning depth). Chat template applied explicitly via
`apply_chat_template()` before generation — `mlx_vlm.stream_generate()` and
`mlx_lm.stream_generate()` both leave plain-text prompts untemplated on
their own; same fix as `webdemo/app.py`. Gemma-3-270M (all three
precisions) runs via the `mlx_lm` backend (see `scripts/run_eval.py` / the
performance report for why mlx_vlm can't load it).

## Summary

| model | passed | score |
|---|---:|---:|
| Qwen3.5-0.8B-4bit | 8/18 | 44% |
| Qwen3.5-0.8B-8bit | 9/18 | 50% |
| Qwen3.5-0.8B-bf16 | 9/18 | 50% |
| Qwen3.5-2B-4bit | 12/18 | 67% |
| Qwen3.5-2B-8bit | 14/18 | 78% |
| Qwen3.5-2B-bf16 | 14/18 | 78% |
| Gemma-4-E4B-4bit | 17/18 | 94% |
| **Gemma-4-E4B-8bit** | **18/18** | **100%** |
| Gemma-3-270M-4bit | 4/18 | 22% |
| Gemma-3-270M-8bit | 7/18 | 39% |
| Gemma-3-270M-bf16 | 7/18 | 39% |

Within the Qwen3.5 family, instruction-following scales cleanly with
parameter count: every 2B variant beats every 0.8B variant, and more bits ≥
fewer bits within each tier. Gemma-4-E4B blows past both Qwen tiers
entirely — even Gemma-4-E4B-4bit (94%) beats every single Qwen3.5 variant,
and Gemma-4-E4B-8bit is the only variant of all eleven to pass every single
test. Gemma-3-270M sits at the opposite extreme: the three worst scores of
the whole set, well below even Qwen3.5-0.8B-4bit. Its precision jump
(4-bit → 8-bit) nets 3 tests, but 8-bit → bf16 changes **nothing** — both
pass exactly the same 7 tests (see matrix).

## Full pass/fail matrix

| test | 0.8b-4bit | 0.8b-8bit | 0.8b-bf16 | 2b-4bit | 2b-8bit | 2b-bf16 | gemma4-4bit | gemma4-8bit | gemma3-270m-4bit | gemma3-270m-8bit | gemma3-270m-bf16 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| word_count_exact | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✗ | ✗ | ✗ |
| forbidden_words | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| keyword_repeat_count | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| json_output | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| all_lowercase | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| all_uppercase | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| exact_bullet_count | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| no_punctuation | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| starts_with_phrase | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| ends_with_word | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| single_token_answer | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| lipogram_no_e | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✗ |
| exact_sentence_count | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| numbered_list_5 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| no_commas | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| must_contain_all | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |
| numeric_only_answer | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| stacked_constraints | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |

## Category-level findings

**1. Output-shape constraints are saturated across most of the matrix —
but not at the very bottom.** `json_output`, `starts_with_phrase` pass on
*all eleven* variants, including all three Gemma-3-270M precisions. But
`all_uppercase`, `single_token_answer`, and `numeric_only_answer` — trivial
for every other model — fail on **all three** Gemma-3-270M variants,
showing the 270M tier misses even instructions the smallest Qwen3.5 (0.8B)
always gets right, regardless of bit-width.

**2. A clean size-gated cluster within Qwen3.5: fails on all 0.8B, passes
on all 2B (and both Gemma-4-E4B variants).** `ends_with_word`,
`exact_sentence_count`, `stacked_constraints` — tasks requiring the model
to track a structural constraint across the *whole* generation — split
perfectly by parameter count within the Qwen family. Gemma-3-270M fails
`ends_with_word` and `stacked_constraints` at all three precisions, but
picks up `exact_sentence_count` at 8-bit and bf16 (not 4-bit) — the
structural-tracking floor for 270M sits partway between these tests'
difficulty levels, not below all of them.

**3. A precision-gated cluster within Qwen3.5: needs both 2B *and* ≥8-bit.**
`keyword_repeat_count` and `no_commas` fail on every 0.8B variant *and* on
2B-4bit, passing only at 2B-8bit/2B-bf16 (and both Gemma-4-E4B variants).
Gemma-3-270M-8bit and -bf16 both pass `no_commas` (precision helps here,
same direction as the Qwen pattern) but **all three** 270M precisions fail
`keyword_repeat_count` — exact-count counting needs more capacity than
270M has at any bit-width tested.

**4. Three tests every single Qwen3.5 variant failed — Gemma-4-E4B passed,
Gemma-3-270M still failed at every precision.** `word_count_exact`,
`no_punctuation`, `lipogram_no_e` failed on all six Qwen3.5 variants —
Gemma-4-E4B passed `no_punctuation` and `lipogram_no_e` on **both**
precisions, and `word_count_exact` on 8-bit. Gemma-3-270M, despite sharing
an architecture family with Gemma-4-E4B, failed all three at **all three**
precisions — confirming the earlier "architecture beats scale" finding has
a floor, and that floor doesn't move with quantization once a model is
this small.

**5. Precision doesn't always help Gemma-3-270M, and can help unevenly.**
8-bit and bf16 pass exactly the same 7 tests. Going from 4-bit to 8-bit
gains four tests but loses one: `must_contain_all` *passes* at 4-bit and *fails* at both 8-bit and
bf16 (the only test in the whole matrix where higher precision does
strictly worse for the same family/size). Everything else that changed
across 270M's three precisions only ever improved or stayed flat. This one
regression is worth flagging as noise rather than a real pattern, given
n=1 per cell — but it's a useful reminder that "more bits" is not a
strict-improvement guarantee at every individual test, even where the
aggregate trend is monotonic.

**Caveat on `forbidden_words`:** the prompt ("describe what a computer is"
without saying "computer" or "device") is close to an unfair/adversarial
ask. Both Gemma-4-E4B variants passed it cleanly; all three Gemma-3-270M
variants failed it, same as every Qwen3.5 variant. Treat this one data
point with a bit more skepticism than the others regardless.

## Cross-eval comparison

| | [Code reasoning](../code_reasoning/REPORT.md) | Instruction following (this eval) |
|---|---|---|
| Best variant | Gemma-4-E4B-4bit ≈ Gemma-4-E4B-8bit (both got the core fix right) | Gemma-4-E4B-8bit (100%, only flawless variant) |
| Worst variant | Gemma-3-270M-4bit (produced no usable code at all) | Gemma-3-270M-4bit (22%, well below every Qwen3.5 variant) |
| Dominant factor within Qwen3.5 | Quantization within the 2B tier | Parameter count (0.8B vs 2B) |
| Does scaling help predictably within Qwen3.5? | **No** — non-monotonic, 2B-4bit regressed below 0.8B-bf16 | **Yes** — monotonic in both size and precision |
| Does scaling help Gemma-3-270M? | Marginally — bf16 at least emits real Python, still wrong | Weakly — 4-bit→8-bit gains 3 tests, 8-bit→bf16 changes nothing |
| Gemma-4-E4B vs. best Qwen3.5 | Ahead — the best Qwen3.5 answer (2B-8bit) still mishandles duplicates — but about 2-5x slower at the same precision ([performance report](../../performance/REPORT.md)) | Clearly ahead (100% vs. 78%) |
| Gemma-3-270M vs. Qwen3.5-0.8B | Worse at every precision — 0.8B at least attempts working (if buggy) code | Worse at every precision — all three 270M variants score below every Qwen3.5 variant |

Three consistent takeaways across both evals:
1. Don't assume "bigger/more bits is strictly better" generalizes within a
   model family — it held for instruction-following in Qwen3.5, but not
   for code-reasoning, and even within Gemma-3-270M's own instruction-
   following results one test got strictly worse with more bits.
2. **Architecture/training data can matter more than size or
   quantization — but only above some minimum capacity.** Gemma-4-E4B beat
   every Qwen3.5 variant on both evals even at 4-bit, where it is close
   in size on disk to Qwen3.5-2B-bf16 (5.2 vs 4.5 GB). Gemma-3-270M, same family, same training approach,
   scored at or near the bottom of both evals at **every precision
   tested** — architecture didn't save it once parameter count dropped
   this low, and quantization within that small size didn't rescue it
   either.
3. **Raw speed and output quality are close to inversely related across
   this whole matrix.** Gemma-3-270M is about 10-13x faster than
   Gemma-4-E4B at the same precision ([performance report](../../performance/REPORT.md)) and scores far
   worse on both quality evals at every precision; Gemma-4-E4B is about
   2-5x slower than Qwen3.5 at the same precision and scores better. If
   quality is the priority, trying a different (larger, or
   better-trained) model is likely to move the needle more than changing
   quantization within one small model — but that gain consistently costs
   meaningful inference speed.

## Reproducing

```bash
source ../../../.venv/bin/activate   # from this directory
source ../../../env.sh
python scripts/run_eval.py                                       # all models
python scripts/run_eval.py --models 2b-8bit gemma4-e4b-8bit gemma3-270m-bf16
```

Raw per-model outputs (including full generated text for every test) are in
`results/<model>.json`.
