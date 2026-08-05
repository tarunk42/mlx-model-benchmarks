#!/usr/bin/env python3
"""Print an averaged tok/s + memory summary table across all result CSVs."""
import csv
import glob
import os

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def avg(rows, prompt_type, col):
    vals = [float(r[col]) for r in rows if r["prompt_type"] == prompt_type]
    return sum(vals) / len(vals) if vals else float("nan")


def main():
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.csv")))
    print(f"{'model':28s} {'gen tps (short)':>16s} {'gen tps (long)':>15s} {'prompt tps (long)':>18s} {'peak mem GB':>12s}")
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        with open(path) as f:
            rows = list(csv.DictReader(f))
        print(
            f"{name:28s} "
            f"{avg(rows, 'short', 'gen_tps'):16.1f} "
            f"{avg(rows, 'long', 'gen_tps'):15.1f} "
            f"{avg(rows, 'long', 'prompt_tps'):18.1f} "
            f"{avg(rows, 'long', 'peak_mem_gb'):12.2f}"
        )


if __name__ == "__main__":
    main()
