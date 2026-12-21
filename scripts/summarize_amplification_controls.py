"""Markdown table of concept vs. control effects from amplification_pipeline runs.

Usage:
    python scripts/summarize_amplification_controls.py runs/<experiment>/ [more dirs...]

Reads every *_results.json that has a "control_summary" (written when the
pipeline runs with --random_control k and/or --rescale_control) and prints,
per concept and alpha, move-change rate and accuracy for the concept, the
random-direction mean, and the rescale-only control (beta = 0).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt(x, signed=False):
    if x is None:
        return "–"
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def main(paths: list[str]) -> None:
    files = []
    for p in paths:
        path = Path(p)
        files += [path] if path.is_file() else sorted(path.rglob("*_results.json"))
    rows = []
    for f in files:
        data = json.loads(f.read_text())
        if "control_summary" not in data:
            continue
        n_pos = next(iter(data["results"].values()))["n_positions"]
        n_eval = (data.get("eval") or {}).get("n_positions")
        for alpha, row in sorted(data["control_summary"].items(), key=lambda kv: float(kv[0])):
            mc, acc = row.get("move_change", {}), row.get("accuracy", {})
            rows.append((data["name"], alpha, n_pos, n_eval, mc, acc))
    if not rows:
        print("No results with control_summary found.")
        return
    print("| concept | α | move Δ concept | random mean (n) | rescale only | concept − random | "
          "acc concept | random mean | rescale only | concept − random |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, alpha, _n_pos, _n_eval, mc, acc in rows:
        print(
            f"| {name} | {alpha} | {fmt(mc.get('concept'))} | "
            f"{fmt(mc.get('random_mean'))} ({mc.get('random_n', 0)}) | {fmt(mc.get('rescale_only'))} | "
            f"{fmt(mc.get('concept_minus_random'), True)} | {fmt(acc.get('concept'))} | "
            f"{fmt(acc.get('random_mean'))} | {fmt(acc.get('rescale_only'))} | "
            f"{fmt(acc.get('concept_minus_random'), True)} |"
        )
    n_pos, n_eval = rows[0][2], rows[0][3]
    print(f"\nMove change over {n_pos} positions; accuracy over {n_eval} evaluation positions.")


if __name__ == "__main__":
    main(sys.argv[1:] or ["runs"])
