#!/usr/bin/env python3
"""
Runs every testcase in testcases.py against one or more Qwen3.5 MLX model
variants, using apply_chat_template() explicitly (stream_generate() does not
template plain-text prompts on its own — see webdemo/app.py for the same
fix). Saves raw output + pass/fail + detail per model as JSON, and prints an
aggregate score table.

Usage:
    python run_eval.py --models 0.8b-4bit 0.8b-8bit ...   # default: all 6
    python run_eval.py --models 0.8b-4bit
"""
import argparse
import gc
import json
import os
import sys
import time

os.environ.setdefault(
    "HF_HOME", os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".hf_cache")
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from testcases import TESTS  # noqa: E402

from mlx_vlm import stream_generate as vlm_stream_generate  # noqa: E402
from mlx_vlm.prompt_utils import apply_chat_template as vlm_apply_chat_template  # noqa: E402
from mlx_vlm.utils import load as vlm_load  # noqa: E402
from mlx_lm import load as lm_load, stream_generate as lm_stream_generate  # noqa: E402

MODELS = {
    "0.8b-4bit": "mlx-community/Qwen3.5-0.8B-4bit",
    "0.8b-8bit": "mlx-community/Qwen3.5-0.8B-8bit",
    "0.8b-bf16": "mlx-community/Qwen3.5-0.8B-bf16",
    "2b-4bit": "mlx-community/Qwen3.5-2B-4bit",
    "2b-8bit": "mlx-community/Qwen3.5-2B-8bit",
    "2b-bf16": "mlx-community/Qwen3.5-2B-bf16",
    "gemma4-e4b-4bit": "mlx-community/gemma-4-e4b-it-4bit",
    "gemma4-e4b-8bit": "mlx-community/gemma-4-e4b-it-8bit",
    "gemma3-270m-4bit": "mlx-community/gemma-3-270m-it-4bit",
    "gemma3-270m-8bit": "mlx-community/gemma-3-270m-it-8bit",
    "gemma3-270m-bf16": "mlx-community/gemma-3-270m-it-bf16",
}

# Qwen3.5-only template kwarg (adaptive/opt-in "thinking" reasoning mode).
# Gemma has no such concept — passing it is harmless (Jinja templates
# ignore unrecognized kwargs) but we skip it for clarity.
THINKING_MODELS = {k for k in MODELS if k.startswith(("0.8b", "2b"))}

# gemma-3-270m is a text-only "*_text" architecture that mlx_vlm cannot
# load correctly (wrong weight shapes) — it needs the mlx_lm sibling library.
LM_BACKEND_MODELS = {"gemma3-270m-4bit", "gemma3-270m-8bit", "gemma3-270m-bf16"}

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def run_model(key):
    hf_id = MODELS[key]
    is_lm = key in LM_BACKEND_MODELS
    print(f"\n=== {key} ({hf_id}) [{'mlx_lm' if is_lm else 'mlx_vlm'}] ===")

    if is_lm:
        model, tokenizer = lm_load(hf_id)
    else:
        model, processor = vlm_load(hf_id)
        template_kwargs = {"enable_thinking": False} if key in THINKING_MODELS else {}

    records = []
    passed = 0
    for case in TESTS:
        t0 = time.time()
        text = ""
        if is_lm:
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": case["prompt"]}],
                add_generation_prompt=True,
                tokenize=False,
            )
            for r in lm_stream_generate(
                model, tokenizer, prompt, max_tokens=case["max_tokens"],
            ):
                text += r.text
        else:
            prompt = vlm_apply_chat_template(
                processor,
                model.config,
                case["prompt"],
                add_generation_prompt=True,
                **template_kwargs,
            )
            for r in vlm_stream_generate(
                model, processor, prompt, image=None,
                max_tokens=case["max_tokens"], temperature=0.0,
            ):
                text += r.text
        elapsed = time.time() - t0

        ok, detail = case["check"](text)
        passed += int(ok)
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {case['id']:24s} {detail}")
        records.append(
            {
                "id": case["id"],
                "category": case["category"],
                "prompt": case["prompt"],
                "output": text,
                "passed": ok,
                "detail": detail,
                "elapsed_sec": round(elapsed, 2),
            }
        )

    score = passed / len(TESTS)
    print(f"  -> {passed}/{len(TESTS)} passed ({score:.0%})")

    del model
    gc.collect()
    try:
        import mlx.core as mx
        mx.clear_cache()
    except Exception:
        pass

    return {"model": key, "hf_id": hf_id, "score": score, "passed": passed, "total": len(TESTS), "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=list(MODELS.keys()), choices=list(MODELS.keys()))
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary = []
    for key in args.models:
        result = run_model(key)
        out_path = os.path.join(RESULTS_DIR, f"{key}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
        summary.append(result)

    print("\n=== Summary ===")
    print(f"{'model':12s} {'passed':>8s} {'score':>8s}")
    for r in summary:
        print(f"{r['model']:12s} {r['passed']:>5d}/{r['total']:<2d} {r['score']:>7.0%}")


if __name__ == "__main__":
    main()
