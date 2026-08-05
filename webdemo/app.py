"""
Minimal MLX-VLM web demo: pick a Qwen3.5 size + quantization, generate text
(optionally from an image), and watch live tokens-per-second stats.

Deliberately tiny: Flask + stdlib only, one model resident in memory at a
time (swapped on demand), NDJSON streaming so the frontend needs no
libraries either.
"""
import gc
import json
import os
import threading

# Keep model downloads/cache inside this workspace instead of the system
# ~/.cache/huggingface. Must be set before huggingface_hub is imported
# (directly or via mlx_vlm), since it reads this env var at import time.
os.environ.setdefault(
    "HF_HOME", os.path.join(os.path.dirname(__file__), "..", ".hf_cache")
)

from flask import Flask, Response, request, send_from_directory

from mlx_vlm import stream_generate as vlm_stream_generate
from mlx_vlm.prompt_utils import apply_chat_template as vlm_apply_chat_template
from mlx_vlm.utils import load as vlm_load
from mlx_lm import load as lm_load, stream_generate as lm_stream_generate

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

# Qwen3.5-only template kwarg (opt-in "thinking" reasoning mode). Gemma has
# no such concept — passing it is harmless (unrecognized template kwargs
# are ignored) but we skip it for clarity.
THINKING_MODELS = {k for k in MODELS if k.startswith(("0.8b", "2b"))}

# gemma-3-270m is a text-only "*_text" architecture that mlx_vlm cannot load
# correctly (wrong weight shapes) — it needs the mlx_lm sibling library.
# No image support for these.
LM_BACKEND_MODELS = {"gemma3-270m-4bit", "gemma3-270m-8bit", "gemma3-270m-bf16"}

app = Flask(__name__, static_folder="static", static_url_path="")

_lock = threading.Lock()
_loaded = {"key": None, "model": None, "processor": None}


def get_model(key):
    """Load the requested variant, evicting whatever was loaded before it.

    For LM_BACKEND_MODELS, "processor" actually holds the mlx_lm tokenizer —
    same slot, different object, distinguished by key at call sites.
    """
    if key not in MODELS:
        raise ValueError(f"Unknown model key: {key}")
    if _loaded["key"] != key:
        _loaded["model"] = None
        _loaded["processor"] = None
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
        if key in LM_BACKEND_MODELS:
            model, processor = lm_load(MODELS[key])
        else:
            model, processor = vlm_load(MODELS[key])
        _loaded.update(key=key, model=model, processor=processor)
    return _loaded["model"], _loaded["processor"]


@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/models")
def list_models():
    return {"models": list(MODELS.keys()), "loaded": _loaded["key"]}


@app.post("/api/generate")
def generate():
    body = request.get_json(force=True)
    prompt = (body.get("prompt") or "").strip()
    model_key = body.get("model", "0.8b-4bit")
    max_tokens = int(body.get("max_tokens", 300))
    image = body.get("image") or None  # data URI or None
    enable_thinking = bool(body.get("enable_thinking", False))

    if not prompt:
        return {"error": "prompt is required"}, 400

    is_lm = model_key in LM_BACKEND_MODELS
    if is_lm and image:
        return {"error": f"{model_key} is text-only and does not support images"}, 400

    def stream():
        with _lock:
            try:
                model, processor = get_model(model_key)
            except Exception as e:
                yield json.dumps({"error": str(e)}) + "\n"
                return

            try:
                if is_lm:
                    # mlx_lm.stream_generate() also does NOT apply a chat
                    # template for a plain string — same fix as the vlm path.
                    templated_prompt = processor.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    gen = lm_stream_generate(
                        model, processor, templated_prompt, max_tokens=max_tokens,
                    )
                else:
                    # stream_generate() does NOT apply a chat template for
                    # text-only input (it tokenizes the raw string as-is), so
                    # enable_thinking would silently have no effect. Render
                    # the template ourselves, exactly like the mlx_vlm CLI does.
                    template_kwargs = (
                        {"enable_thinking": enable_thinking}
                        if model_key in THINKING_MODELS
                        else {}
                    )
                    templated_prompt = vlm_apply_chat_template(
                        processor,
                        model.config,
                        prompt,
                        add_generation_prompt=True,
                        num_images=1 if image else 0,
                        **template_kwargs,
                    )
                    gen = vlm_stream_generate(
                        model,
                        processor,
                        templated_prompt,
                        image=image,
                        max_tokens=max_tokens,
                        temperature=0.0,
                    )

                for result in gen:
                    yield json.dumps(
                        {
                            "text": result.text,
                            "prompt_tokens": result.prompt_tokens,
                            "generation_tokens": result.generation_tokens,
                            "prompt_tps": round(result.prompt_tps, 1),
                            "generation_tps": round(result.generation_tps, 1),
                            "peak_memory": round(result.peak_memory, 3),
                            "finish_reason": result.finish_reason,
                        }
                    ) + "\n"
            except Exception as e:
                yield json.dumps({"error": str(e)}) + "\n"

    return Response(stream(), mimetype="application/x-ndjson")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, threaded=True)
