"""Markdown table of concept vs. control effects from amplification_pipeline runs.

Usage:
    python scripts/summarize_amplification_controls.py runs/<experiment>/ [more dirs...]
    python scripts/summarize_amplification_controls.py --aggregate runs/<experiment>/

--aggregate pools seeds: per concept and alpha, the concept's mean over seeds,
the mean/std over every random direction of every seed, and how many random
runs the concept beats (move change and accuracy). One row per concept/alpha.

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


def _controls(paths: list[str]):
    files = []
    for p in paths:
        path = Path(p)
        files += [path] if path.is_file() else sorted(path.rglob("*_results.json"))
    for f in files:
        data = json.loads(f.read_text())
        if "controls" in data:
            yield data


def aggregate(paths: list[str]) -> list[dict]:
    """Pool seeds per (concept, alpha). Returns rows (also printed as markdown)."""
    import numpy as np

    pooled: dict[tuple, dict] = {}
    for data in _controls(paths):
        randoms = data["controls"]["random"]
        for alpha in data["results"]:
            key = (data["name"], alpha)
            row = pooled.setdefault(key, {"seeds": [], "move": [], "acc": [], "rmove": [], "racc": []})
            row["seeds"].append(data["controls"]["seed"])
            row["move"].append(data["results"][alpha]["move_change_rate"])
            row["rmove"] += [r["results"][alpha]["move_change_rate"] for r in randoms]
            if data.get("eval"):
                row["acc"].append(data["eval"]["alpha_results"][alpha]["accuracy"])
                row["racc"] += [r["eval"]["alpha_results"][alpha]["accuracy"] for r in randoms]
    out = []
    print("| concept | α | seeds | move Δ concept | random mean ± std (n) | concept > random | "
          "acc concept | random mean ± std | concept > random |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for (name, alpha), r in sorted(pooled.items(), key=lambda kv: (kv[0][0], float(kv[0][1]))):
        rec = {"concept": name, "alpha": float(alpha), "seeds": sorted(r["seeds"])}
        cells = []
        for metric, c, rand in (("move_change", r["move"], r["rmove"]), ("accuracy", r["acc"], r["racc"])):
            if not c:
                rec[metric] = None
                cells += ["–", "–", "–"]
                continue
            cm, rm, rs = float(np.mean(c)), float(np.mean(rand)), float(np.std(rand))
            # Concept mean vs each random run's value: fraction of random runs it exceeds.
            beats = sum(cm > x for x in rand) / len(rand)
            rec[metric] = {"concept_mean": cm, "random_mean": rm, "random_std": rs,
                           "random_n": len(rand), "frac_random_below_concept": beats}
            cells += [f"{cm:.2f}", f"{rm:.2f} ± {rs:.2f} ({len(rand)})", f"{beats:.0%}"]
        out.append(rec)
        print(f"| {name} | {alpha} | {len(r['seeds'])} | " + " | ".join(cells) + " |")
    return out


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "--aggregate":
        aggregate(argv[1:] or ["runs"])
    else:
        main(argv or ["runs"])
