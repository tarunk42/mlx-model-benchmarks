# Quality eval: code reasoning (webhook idempotency prompt)

Single realistic backend-engineering prompt (`prompt.txt`) with a
well-defined correct answer, run once per model variant at
`temperature=0.0`, `max_tokens=800`. Raw transcripts saved in `outputs/`.

The "correct" answer is well-defined: use a `UNIQUE` constraint on
`event_id` and a single `INSERT ... ON CONFLICT (event_id) DO NOTHING`
statement (no separate SELECT) — genuinely atomic under Postgres' MVCC.
This makes it a good, low-ambiguity probe for whether a small model's
fluent-sounding answer is *actually* correct.

## Results

| model | Names the correct fix (`ON CONFLICT DO NOTHING`)? | Code actually implements it correctly? | Key defect(s) |
|---|---|---|---|
| 0.8B-4bit | No — proposes a `NOT NULL` constraint mislabeled as fixing uniqueness | No — `cursor.commit()` (should be `conn.commit()`), bare `except Exception` swallows all errors | Self-contradictory race explanation ("INSERT is atomic... second request overwrites... duplicate key error" — can't be both) |
| 0.8B-8bit | No — invents a nonexistent `SERIALIZABLE` table constraint | No — `psycopg2.connect(...)` assigned to a variable literally named `cursor`, never turned into an actual cursor | Fabricated SQL constraint syntax |
| 0.8B-bf16 | Partial — names `ON CONFLICT` in prose | No — the Python code still does plain SELECT-then-INSERT, never calls `ON CONFLICT` | Bogus `charset="utf8"` kwarg passed to `psycopg2.connect` (not a real parameter); ran to the full 800-token cap without concluding |
| 2B-4bit | No — proposes `UNIQUE(event_id, payload_data)`, a materially different (and wrong) fix | No — the entire function body is commented-out placeholders; nothing actually executes | Claims a `UNIQUE` violation raises a "FOREIGN KEY CONSTRAINT VIOLATION" (wrong constraint type entirely) |
| **2B-8bit** | **Yes** | **Yes** — `INSERT ... ON CONFLICT (event_id) DO NOTHING` used correctly as the sole, sufficient atomic check | SQL shown for the table constraint itself is still invalid (`CHECK (event_id IS NOT NULL AND event_id IS UNIQUE)` is not valid Postgres syntax), but the prose correctly flags the `ON CONFLICT` clause as "the critical fix" |
| 2B-bf16 | Yes — names it correctly | Half — keeps the original racy SELECT-then-INSERT **and** redundantly bolts on `ON CONFLICT DO NOTHING`, undermining its own stated reasoning | Same invalid `CHECK ... IS UNIQUE` SQL as 2B-8bit |
| **Gemma-4-E4B-4bit** | **Yes** | **Yes** — `INSERT ... ON CONFLICT (event_id) DO NOTHING ... RETURNING id`, checks `cur.fetchone()` to detect whether the insert actually happened | None found — correct SQL, correct Python (proper `with conn.cursor()`, catches `psycopg2.Error` specifically, not bare `Exception`), coherent trade-off/mitigation discussion |
| **Gemma-4-E4B-8bit** | **Yes** | **Yes** — same `ON CONFLICT DO NOTHING` pattern, checks `cur.rowcount > 0`, and explicitly notes in prose that its own `except UniqueViolation` block is "technically redundant" given `DO NOTHING` | None found — also proposes a sensible Redis-precheck mitigation for the trade-off discussion |
| Gemma-3-270M-4bit | No | No — produces **no code at all**, not even a SQL snippet | Degenerates into a repetitive loop, restating "the code is designed to check if a row has a valid value for a specific value (e.g., a value of 0)" dozens of times until the 800-token cap |
| Gemma-3-270M-8bit | No | No — one generic `CREATE TABLE orders (...)` example, but never proposes an actual fix, never writes Python | Reasoning is largely circular/nonsensical: states "The `INSERT` operation is a `SELECT` operation" as if the two were the same operation |
| Gemma-3-270M-bf16 | No | No — writes a real, runnable `psycopg2` insert function, but it's a **plain unconditional INSERT with hardcoded values**, no idempotency check, no `ON CONFLICT`, no unique constraint anywhere | Repeats the same "`INSERT` ... is a simple `SELECT` statement" confusion as 8-bit; also claims "the `INSERT` statement is *not* atomic" — backwards from the actual Postgres guarantee it should have leaned on |

**Ranking, best to worst:** Gemma-4-E4B-8bit ≈ Gemma-4-E4B-4bit > 2B-8bit >
2B-bf16 > 0.8B-bf16 > 0.8B-4bit ≈ 0.8B-8bit > 2B-4bit > Gemma-3-270M-bf16 >
Gemma-3-270M-8bit > Gemma-3-270M-4bit. Both Gemma-4-E4B variants produced a
**fully correct, directly usable** answer — the only two of all eleven
variants tested with no defects found at all. All three Gemma-3-270M
variants produced **no usable fix** — bf16 at least emits real, syntactically
valid Python (unlike 4-bit/8-bit), but it never addresses the race
condition it was asked to fix.

## Takeaways

- Quality does **not** scale predictably with size or precision within the
  Qwen3.5 family. 2B-4bit was the worst of all six Qwen variants despite
  being mid-tier in parameter count.
- Only Qwen3.5-2B-8bit produced a fully correct, directly usable fix among
  the Qwen models — but **both** Gemma-4-E4B variants (4-bit and 8-bit)
  matched or exceeded it, with zero defects found in either transcript.
  This is a bigger quality gap than any quantization or size step produced
  within the Qwen family — suggesting architecture/training data matters
  more here than bit-width or raw parameter count.
- A recurring, quantization-independent defect within Qwen3.5: every Qwen
  variant produced invalid SQL syntax at least once (`CHECK (col IS
  UNIQUE)` or similar) — looks like a shared training-data artifact. Both
  Gemma-4-E4B variants avoided this entirely.
- **This task is simply beyond Gemma-3-270M at any precision.** Unlike
  every other model tested — which at minimum attempted a concrete (if
  sometimes wrong) SQL fix and Python function — Gemma-3-270M never
  produces a *correct* answer at all, ranging from degenerating into
  repetitive loops (4-bit) to circular non-reasoning (8-bit) to a
  syntactically valid but semantically empty INSERT with no idempotency
  logic whatsoever (bf16). This is a genuinely different failure mode from
  "confidently wrong" (seen throughout the Qwen3.5 0.8B tier) — it's closer
  to the model running out of capacity to hold the multi-step task
  together at all. Precision helps *coherence* monotonically (4-bit →
  8-bit → bf16 produces progressively more grammatical, better-structured
  prose and eventually real code) but never helps *correctness* — bf16's
  extra fluency just produces a more convincing-looking wrong answer.

Raw outputs: `outputs/<model>.txt`. Reproduce with:
```bash
source ../../../.venv/bin/activate  # from this directory
source ../../../env.sh
python -m mlx_vlm.generate --model mlx-community/Qwen3.5-<size>-<precision> \
    --max-tokens 800 --temperature 0.0 --prompt "$(cat prompt.txt)"
python -m mlx_vlm.generate --model mlx-community/gemma-4-e4b-it-<precision> \
    --max-tokens 800 --temperature 0.0 --prompt "$(cat prompt.txt)"
# Gemma-3-270M needs mlx_lm, not mlx_vlm (see performance report):
python -m mlx_lm generate --model mlx-community/gemma-3-270m-it-<precision> \
    --max-tokens 800 --temp 0.0 --prompt "$(cat prompt.txt)"
```
