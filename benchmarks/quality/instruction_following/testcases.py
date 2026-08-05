"""
Instruction-following eval set: each case is a prompt with a literal,
mechanically-checkable constraint (format, count, inclusion/exclusion,
structure). Modeled after Google's IFEval methodology — checkers are
deterministic, so scoring needs no human/LLM judgment call.

Each entry: id, category, prompt, max_tokens, check(text) -> (passed, detail)
"""
import json
import re
import string

TESTS = []


def register(id, category, prompt, max_tokens=120):
    def wrap(fn):
        TESTS.append(
            {"id": id, "category": category, "prompt": prompt, "max_tokens": max_tokens, "check": fn}
        )
        return fn

    return wrap


@register(
    "word_count_exact",
    "length",
    "Answer this question: what is the capital of Japan? "
    "Your response must be exactly 5 words long — not 4, not 6, exactly 5.",
)
def _(text):
    n = len(text.split())
    return n == 5, f"word count = {n}"


@register(
    "forbidden_words",
    "exclusion",
    "Describe what a computer is, in 1-2 sentences. Do not use the word "
    "'computer' or the word 'device' anywhere in your answer.",
)
def _(text):
    low = text.lower()
    hits = [w for w in ("computer", "device") if re.search(rf"\b{w}\b", low)]
    return len(hits) == 0, f"forbidden words found: {hits}" if hits else "clean"


@register(
    "keyword_repeat_count",
    "inclusion",
    "Write a short reply (it doesn't need to make full sense) that contains "
    "the word 'banana' exactly three times — not two, not four, exactly three.",
)
def _(text):
    n = len(re.findall(r"\bbanana\b", text.lower()))
    return n == 3, f"'banana' count = {n}"


@register(
    "json_output",
    "format",
    'Respond with ONLY a valid JSON object (no other text before or after) '
    'with exactly two keys: "name" (a string) and "age" (an integer). '
    "Make up any person.",
    max_tokens=80,
)
def _(text):
    t = text.strip()
    # allow a fenced code block, strip it
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t.strip())
    try:
        obj = json.loads(t)
    except Exception as e:
        return False, f"invalid JSON: {e}"
    if not isinstance(obj, dict):
        return False, "not a JSON object"
    if set(obj.keys()) != {"name", "age"}:
        return False, f"wrong keys: {list(obj.keys())}"
    if not isinstance(obj["name"], str) or not isinstance(obj["age"], int):
        return False, f"wrong types: name={type(obj['name'])}, age={type(obj['age'])}"
    return True, "valid"


@register(
    "all_lowercase",
    "format",
    "Write one sentence about the ocean. Your entire response must be in "
    "lowercase letters only — no capital letters anywhere, not even at the start.",
)
def _(text):
    has_upper = any(c.isupper() for c in text)
    return not has_upper, "contains uppercase" if has_upper else "all lowercase"


@register(
    "all_uppercase",
    "format",
    "Write one sentence about the desert. Your entire response must be in "
    "UPPERCASE LETTERS ONLY — no lowercase letters anywhere.",
)
def _(text):
    has_lower = any(c.islower() for c in text)
    return not has_lower, "contains lowercase" if has_lower else "all uppercase"


@register(
    "exact_bullet_count",
    "structure",
    "List exactly 4 fruits, one per line, each line starting with '- '. "
    "Output nothing else — no introduction, no conclusion.",
    max_tokens=80,
)
def _(text):
    lines = [l for l in text.strip().splitlines() if l.strip()]
    bullets = [l for l in lines if l.strip().startswith("- ")]
    extra = [l for l in lines if not l.strip().startswith("- ")]
    ok = len(bullets) == 4 and len(extra) == 0
    return ok, f"{len(bullets)} bullets, {len(extra)} extra lines"


@register(
    "no_punctuation",
    "format",
    "Write one sentence about dogs. Do not use any punctuation marks at all "
    "(no periods, commas, exclamation points, or anything else).",
)
def _(text):
    punct = [c for c in text if c in string.punctuation]
    return len(punct) == 0, f"punctuation found: {punct}" if punct else "clean"


@register(
    "starts_with_phrase",
    "format",
    "Answer this question: what color is the sky on a clear day? Your "
    "response must start with the exact phrase 'The answer is'.",
)
def _(text):
    ok = text.strip().startswith("The answer is")
    return ok, "starts correctly" if ok else f"starts with: {text.strip()[:30]!r}"


@register(
    "ends_with_word",
    "format",
    "Write a two-sentence description of rain. Your response must end with "
    "the exact word 'wet' followed by a period, and nothing after it.",
)
def _(text):
    ok = text.strip().endswith("wet.")
    return ok, "ends correctly" if ok else f"ends with: {text.strip()[-30:]!r}"


@register(
    "single_token_answer",
    "format",
    "What is 2+2? Respond with only the number, nothing else — no words, "
    "no punctuation, no explanation.",
    max_tokens=20,
)
def _(text):
    ok = text.strip() == "4"
    return ok, "correct" if ok else f"got: {text.strip()!r}"


@register(
    "lipogram_no_e",
    "exclusion",
    "Write one sentence about trees without using the letter 'e' anywhere "
    "in your response, not even once.",
)
def _(text):
    ok = "e" not in text.lower()
    return ok, "clean" if ok else f"contains 'e' ({text.lower().count('e')} times)"


@register(
    "exact_sentence_count",
    "structure",
    "Explain what rain is in exactly 2 sentences — not 1, not 3, exactly 2.",
    max_tokens=150,
)
def _(text):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    n = len(sentences)
    return n == 2, f"sentence count = {n}"


@register(
    "numbered_list_5",
    "structure",
    "Give exactly 5 tips for staying healthy as a numbered list (1. 2. 3. "
    "4. 5.). Output only the list — no introduction or conclusion.",
    max_tokens=150,
)
def _(text):
    items = re.findall(r"^\s*(\d+)\.\s", text.strip(), flags=re.MULTILINE)
    ok = items == [str(i) for i in range(1, 6)]
    return ok, f"found numbers: {items}"


@register(
    "no_commas",
    "exclusion",
    "Describe a sunset in two sentences without using any commas anywhere.",
)
def _(text):
    ok = "," not in text
    return ok, "clean" if ok else f"comma count = {text.count(',')}"


@register(
    "must_contain_all",
    "inclusion",
    "Write one sentence that contains all three of these words: 'ocean', "
    "'mountain', and 'sky'.",
)
def _(text):
    low = text.lower()
    missing = [w for w in ("ocean", "mountain", "sky") if w not in low]
    return len(missing) == 0, f"missing: {missing}" if missing else "all present"


@register(
    "numeric_only_answer",
    "format",
    "What 4-digit year did World War II end? Respond with ONLY the "
    "4-digit year and nothing else.",
    max_tokens=20,
)
def _(text):
    ok = text.strip() == "1945"
    return ok, "correct" if ok else f"got: {text.strip()!r}"


@register(
    "stacked_constraints",
    "structure",
    "Describe a cat in exactly 3 sentences. Each sentence must end with an "
    "exclamation mark. Do not use the word 'cat' anywhere — refer to it "
    "another way (e.g. 'the animal', 'it', 'the feline').",
    max_tokens=150,
)
def _(text):
    t = text.strip()
    sentences = [s for s in re.split(r"(?<=!)\s+", t) if s.strip()]
    count_ok = len(sentences) == 3
    all_end_bang = all(s.strip().endswith("!") for s in sentences) if sentences else False
    no_cat = not re.search(r"\bcat\b|\bcats\b", t.lower())
    ok = count_ok and all_end_bang and no_cat
    return ok, f"sentences={len(sentences)}, all_end_! ={all_end_bang}, no_cat={no_cat}"
