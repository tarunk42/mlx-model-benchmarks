#!/usr/bin/env python3
"""Render the README charts (light + dark SVG) from the raw benchmark results.

Standard library only. Usage: python benchmarks/make_charts.py
"""
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERF = HERE / "performance" / "results"
EVAL = HERE / "quality" / "instruction_following" / "results"
OUT = HERE.parent / "docs" / "images"

# (display name, family, performance file prefix, eval file prefix, precisions)
MODELS = [
    ("Gemma-3-270M", "Gemma 3", "gemma-3-270m", "gemma3-270m", ["4bit", "8bit", "bf16"]),
    ("Qwen3.5-0.8B", "Qwen3.5", "qwen3.5-0.8b", "0.8b", ["4bit", "8bit", "bf16"]),
    ("Qwen3.5-2B", "Qwen3.5", "qwen3.5-2b", "2b", ["4bit", "8bit", "bf16"]),
    ("Gemma-4-E4B", "Gemma 4", "gemma-4-e4b", "gemma4-e4b", ["4bit", "8bit"]),
]
PRECISION = {"4bit": "4-bit", "8bit": "8-bit", "bf16": "bf16"}

THEMES = {
    "light": {
        "bg": "#ffffff", "ink": "#191919", "muted": "#666666", "grid": "#e6e6e6",
        "Qwen3.5": "#257de0", "Gemma 4": "#f47230", "Gemma 3": "#00b894",
        "pass": "#257de0", "pass_ink": "#ffffff", "fail": "#efefef",
    },
    "dark": {
        "bg": "#0d1117", "ink": "#efefef", "muted": "#9c9c9c", "grid": "#2a2f37",
        "Qwen3.5": "#338ced", "Gemma 4": "#e76624", "Gemma 3": "#00a888",
        "pass": "#2370cd", "pass_ink": "#ffffff", "fail": "#21262d",
    },
}
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


def load():
    rows = []
    for name, family, perf, ev, precisions in MODELS:
        for p in precisions:
            with open(PERF / f"{perf}-{p}.csv") as f:
                runs = [r for r in csv.DictReader(f) if r["prompt_type"] == "long"]
            result = json.loads((EVAL / f"{ev}-{p}.json").read_text())
            rows.append({
                "name": name, "family": family, "precision": PRECISION[p],
                "tps": sum(float(r["gen_tps"]) for r in runs) / len(runs),
                "mem": sum(float(r["peak_mem_gb"]) for r in runs) / len(runs),
                "passed": result["passed"], "total": result["total"],
                "checks": {r["id"]: r["passed"] for r in result["records"]},
            })
    return rows


class Svg:
    def __init__(self, width, height, theme, title):
        self.w, self.h, self.t = width, height, theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" font-family="{FONT}">',
            f"<title>{title}</title>",
            f'<rect width="{width}" height="{height}" fill="{theme["bg"]}"/>',
        ]

    def add(self, markup):
        self.parts.append(markup)

    def text(self, x, y, s, size=13, color="ink", anchor="start", weight=400, halo=False):
        outline = f' stroke="{self.t["bg"]}" stroke-width="5" paint-order="stroke"' if halo else ""
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.t[color]}" '
                 f'text-anchor="{anchor}" font-weight="{weight}"{outline}>{s}</text>')

    def line(self, x1, y1, x2, y2):
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                 f'stroke="{self.t["grid"]}" stroke-width="1"/>')

    def heading(self, title, subtitle):
        self.text(24, 34, title, 19, weight=600)
        self.text(24, 57, subtitle, 13.5, "muted")

    def save(self, path):
        path.write_text("\n".join(self.parts + ["</svg>"]) + "\n")


def legend(svg, x, y):
    for family, width in (("Qwen3.5", 86), ("Gemma 4", 88), ("Gemma 3", 88)):
        svg.add(f'<circle cx="{x + 5}" cy="{y - 4.5}" r="5" fill="{svg.t[family]}"/>')
        svg.text(x + 16, y, family, 13, "muted")
        x += width


def speed_vs_quality(rows, theme):
    svg = Svg(880, 560, theme, "Generation speed against instruction-following score")
    svg.heading("Faster models follow instructions less reliably",
                "Share of 18 instruction checks passed vs. generation speed. "
                "Lines join precisions of the same model.")
    legend(svg, 24, 86)
    left, right, top, bottom = 70, 850, 112, 500
    lo, hi = math.log10(10), math.log10(250)

    def px(v):
        return left + (math.log10(v) - lo) / (hi - lo) * (right - left)

    def py(v):
        return bottom - v / 105 * (bottom - top)

    for v in (0, 25, 50, 75, 100):
        svg.line(left, py(v), right, py(v))
        svg.text(left - 10, py(v) + 4.5, f"{v}%", 13, "muted", "end")
    for v in (10, 20, 50, 100, 200):
        svg.text(px(v), bottom + 22, v, 13, "muted", "middle")
    svg.text((left + right) / 2, bottom + 46,
             "Generation speed, tokens per second (log scale)", 13, "muted", "middle")

    for name, family, *_ in MODELS:
        pts = [(px(r["tps"]), py(100 * r["passed"] / r["total"]), r["precision"])
               for r in rows if r["name"] == name]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        svg.add(f'<polyline points="{path}" fill="none" stroke="{theme[family]}" '
                'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        lowest = name == "Gemma-3-270M"  # labels go below: Qwen3.5-0.8B sits just above it
        for x, y, precision in pts:
            svg.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{theme[family]}" '
                    f'stroke="{theme["bg"]}" stroke-width="2"/>')
            if lowest and precision == "8-bit":
                svg.text(x + 13, y + 4.5, precision, 12.5, "muted", halo=True)
            else:
                svg.text(x, y + (24 if lowest else -13), precision, 12.5, "muted", "middle",
                         halo=True)
        x, y, _ = pts[0]
        svg.text(x + (-14 if lowest else 14), y + 5, name, 14,
                 anchor="end" if lowest else "start", weight=600, halo=True)
    return svg


def speed_and_memory(rows, theme):
    svg = Svg(880, 500, theme, "Generation speed and peak memory by model and precision")
    svg.heading("Speed and memory cost of every variant",
                "Average of three runs on the long prompt, up to 800 tokens each.")
    legend(svg, 24, 86)
    panels = [
        ("Generation speed (tokens/s)", "tps", 215, 280, "{:.0f}"),
        ("Peak memory (GB)", "mem", 560, 260, "{:.1f}"),
    ]
    for title, _, x, _, _ in panels:
        svg.text(x, 122, title, 13.5, weight=600)
    y, previous, start = 136, None, 136
    for r in rows:
        if r["name"] != previous:
            if previous:
                y += 14
            svg.text(24, y + 15, r["name"], 14, weight=600)
            previous = r["name"]
        svg.text(203, y + 15, r["precision"], 13, "muted", "end")
        for _, key, x, span, fmt in panels:
            width = max(r[key] / max(q[key] for q in rows) * span, 3)
            rad = min(4, width)
            svg.add(f'<path d="M{x},{y} h{width - rad:.1f} q{rad},0 {rad},{rad} v{20 - 2 * rad} '
                    f'q0,{rad} -{rad},{rad} h-{width - rad:.1f} z" fill="{theme[r["family"]]}"/>')
            svg.text(x + width + 8, y + 15, fmt.format(r[key]), 13)
        y += 27
    for _, _, x, _, _ in panels:
        svg.line(x - 0.5, start - 4, x - 0.5, y)
    return svg


def instruction_grid(rows, theme):
    # Easiest checks first, so the pass/fail boundary reads as a shape.
    ids = list(rows[0]["checks"])
    ids.sort(key=lambda i: -sum(r["checks"][i] for r in rows))
    svg = Svg(880, 666, theme, "Pass or fail for each of 18 instruction checks, by model variant")
    svg.heading("Which instructions each model follows",
                "18 checks scored by script, easiest at the top. One greedy run per check.")
    x0, y0, cell_h, cell_w, gap = 196, 136, 26, 56, 2
    x, previous, xs = x0, None, []
    for r in rows:
        if previous and r["name"] != previous:
            x += 12
        xs.append(x)
        previous = r["name"]
        x += cell_w + gap
    for name, *_ in MODELS:
        own = [xs[i] for i, r in enumerate(rows) if r["name"] == name]
        svg.text((own[0] + own[-1] + cell_w) / 2, 94, name, 14, anchor="middle", weight=600)
    for x, r in zip(xs, rows):
        svg.text(x + cell_w / 2, 120, r["precision"], 13, "muted", "middle")
    for j, check in enumerate(ids):
        y = y0 + j * (cell_h + gap)
        svg.text(x0 - 12, y + 18, check.replace("_", " "), 13, anchor="end")
        for x, r in zip(xs, rows):
            ok = r["checks"][check]
            svg.add(f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" rx="3" '
                    f'fill="{theme["pass" if ok else "fail"]}"/>')
            svg.text(x + cell_w / 2, y + 18, "✓" if ok else "✗", 13,
                     "pass_ink" if ok else "muted", "middle")
    y = y0 + len(ids) * (cell_h + gap) + 18
    svg.text(x0 - 12, y, "passed, of 18", 13, "muted", "end")
    for x, r in zip(xs, rows):
        svg.text(x + cell_w / 2, y, r["passed"], 15, anchor="middle", weight=600)
    return svg


def main():
    rows = load()
    OUT.mkdir(parents=True, exist_ok=True)
    charts = {"speed-vs-quality": speed_vs_quality, "speed-and-memory": speed_and_memory,
              "instruction-grid": instruction_grid}
    for name, draw in charts.items():
        for mode, theme in THEMES.items():
            path = OUT / f"{name}-{mode}.svg"
            draw(rows, theme).save(path)
            print(path.relative_to(HERE.parent))


if __name__ == "__main__":
    main()
