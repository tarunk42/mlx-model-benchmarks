#!/usr/bin/env bash
# Usage: ./run_benchmark.sh <model-id> <output-csv> [backend]
# backend: vlm (default, mlx_vlm — for VLM-format models) | lm (mlx_lm — for
# text-only "*_text" architecture models like gemma-3-270m, which mlx_vlm
# cannot load correctly)
set -euo pipefail
MODEL="$1"
OUT="$2"
BACKEND="${3:-vlm}"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export HF_HOME="$SCRIPT_DIR/../../../.hf_cache"
SHORT_PROMPT="In one sentence, what is the capital of France?"
LONG_PROMPT=$(cat "$SCRIPT_DIR/../prompts/long_prompt.txt")

echo "run,prompt_type,max_tokens,prompt_tokens,prompt_tps,gen_tokens,gen_tps,peak_mem_gb" > "$OUT"

run_case() {
  local label="$1" prompt="$2" max_tokens="$3" run_idx="$4"
  local log
  if [ "$BACKEND" = "lm" ]; then
    log=$(python -m mlx_lm generate --model "$MODEL" --max-tokens "$max_tokens" --temp 0.0 --prompt "$prompt" 2>&1)
  else
    log=$(python -m mlx_vlm.generate --model "$MODEL" --max-tokens "$max_tokens" --temperature 0.0 --verbose --prompt "$prompt" 2>&1)
  fi
  local prompt_line gen_line
  prompt_line=$(echo "$log" | grep -E "^Prompt:")
  gen_line=$(echo "$log" | grep -E "^Generation:")
  local mem_line
  mem_line=$(echo "$log" | grep -E "^Peak memory:")

  local ptok ptps gtok gtps mem
  ptok=$(echo "$prompt_line" | cut -d',' -f1 | grep -oE "[0-9.]+")
  ptps=$(echo "$prompt_line" | cut -d',' -f2 | grep -oE "[0-9.]+")
  gtok=$(echo "$gen_line" | cut -d',' -f1 | grep -oE "[0-9.]+")
  gtps=$(echo "$gen_line" | cut -d',' -f2 | grep -oE "[0-9.]+")
  mem=$(echo "$mem_line" | grep -oE "[0-9.]+ GB" | grep -oE "[0-9.]+")

  echo "$run_idx,$label,$max_tokens,$ptok,$ptps,$gtok,$gtps,$mem" >> "$OUT"
  echo "  [$label run $run_idx] prompt=${ptok}tok@${ptps}tps  gen=${gtok}tok@${gtps}tps  mem=${mem}GB"
}

echo "Benchmarking $MODEL"
for i in 1 2 3; do
  run_case "short" "$SHORT_PROMPT" 100 "$i"
done
for i in 1 2 3; do
  run_case "long" "$LONG_PROMPT" 800 "$i"
done

echo "Saved results to $OUT"
