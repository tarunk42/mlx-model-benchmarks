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
| 2B-8bit | Yes | Partly — a single `INSERT ... ON CONFLICT (event_id) DO NOTHING` with no racy SELECT, but it never checks whether a row was inserted | Waits for an `IntegrityError` that `DO NOTHING` never raises, so a duplicate returns `"processed"` and the caller could still charge twice. The constraint SQL is also invalid (`CHECK (event_id IS NOT NULL AND event_id IS UNIQUE)`), and without a real unique constraint the `ON CONFLICT` clause fails |
| 2B-bf16 | Yes | Partly — keeps the original SELECT check and adds `ON CONFLICT DO NOTHING` to the insert | Never checks whether a row was inserted, so the losing request in a race still returns `True`. Same invalid `CHECK ... IS UNIQUE` SQL as 2B-8bit |
| **Gemma-4-E4B-4bit** | **Yes** | **Yes** — `INSERT ... ON CONFLICT (event_id) DO NOTHING RETURNING id`, then `cur.fetchone()` to tell a new event from a duplicate | Minor: describes the `UNIQUE` constraint but gives no SQL for it, and never commits (the caller has to) |
| **Gemma-4-E4B-8bit** | **Yes** | **Yes** — valid `UNIQUE` constraint SQL, the same `ON CONFLICT DO NOTHING` insert, then `cur.rowcount > 0` to detect duplicates | Minor: never commits (the caller has to), and returns `False` for any database error, so a failure looks the same as a duplicate |
| Gemma-3-270M-4bit | No | No — produces **no code at all**, not even a SQL snippet | Degenerates into a repetitive loop, restating "the code is designed to check if a row has a valid value for a specific value (e.g., a value of 0)" dozens of times until the 800-token cap |
| Gemma-3-270M-8bit | No | No — one generic `CREATE TABLE orders (...)` example, but never proposes an actual fix, never writes Python | Reasoning is largely circular/nonsensical: states "The `INSERT` operation is a `SELECT` operation" as if the two were the same operation |
| Gemma-3-270M-bf16 | No | No — writes a real, runnable `psycopg2` insert function, but it's a **plain unconditional INSERT with hardcoded values**, no idempotency check, no `ON CONFLICT`, no unique constraint anywhere | Repeats the same "`INSERT` ... is a simple `SELECT` statement" confusion as 8-bit; also claims "the `INSERT` statement is *not* atomic" — backwards from the actual Postgres guarantee it should have leaned on |

**Ranking, best to worst:** Gemma-4-E4B-8bit ≈ Gemma-4-E4B-4bit > 2B-8bit >
2B-bf16 > 0.8B-bf16 > 0.8B-4bit ≈ 0.8B-8bit > 2B-4bit > Gemma-3-270M-bf16 >
Gemma-3-270M-8bit > Gemma-3-270M-4bit. The two Gemma-4-E4B
variants are the only ones of the eleven that both use the right fix and
correctly recognise a duplicate; their remaining gaps are minor. All three Gemma-3-270M
variants produced **no usable fix** — bf16 at least emits real, syntactically
valid Python (unlike 4-bit/8-bit), but it never addresses the race
condition it was asked to fix.

## Takeaways

- Quality does **not** scale predictably with size or precision within the
  Qwen3.5 family. 2B-4bit was the worst of all six Qwen variants despite
  being mid-tier in parameter count.
- **No Qwen3.5 variant produced a correct handler.** 2B-8bit came closest: it
  picks the right statement but reports duplicates as processed. Both
  Gemma-4-E4B variants (4-bit and 8-bit) got the core fix right. That gap is
  bigger than any quantization or size step produced within the Qwen family,
  which suggests architecture and training matter more here than bit-width.
- **Qwen3.5 struggles with constraint SQL.** Four of its six variants wrote an
  invalid constraint: 0.8B-4bit left out `ADD`, 0.8B-8bit invented a
  `SERIALIZABLE` constraint, and 2B-8bit and 2B-bf16 both wrote
  `CHECK (... IS UNIQUE)`. 2B-4bit's SQL is valid but covers the wrong
  columns, and 0.8B-bf16 gave no constraint at all.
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
