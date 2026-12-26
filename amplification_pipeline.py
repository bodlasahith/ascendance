import json
import zlib
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
import yaml

from src.registries import DATASETS, MODELS
import src.datasets.datasets
import src.models.models

from src.amplification.amplify import (
    run_amplification_experiment,
    load_amplification_eval_dataset,
    evaluate_concept_on_dataset,
    random_directions_like,
    summarize_controls,
    INTERVENTIONS,
)


def load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_run_dir(experiment_name: str, root: str = "runs") -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(root) / experiment_name / ts
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def save_json(obj: Dict[str, Any], path: Path) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_concept_vectors(concepts_cfg: list[dict]) -> list[dict]:
    vectors = []
    for item in concepts_cfg:
        vec = np.load(item["path"])
        vectors.append({
            "name": item.get("name", Path(item["path"]).stem),
            "path": item["path"],
            "layer": item["layer"],
            "vector": vec,
        })
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--random_control", type=int, default=None,
        help="k random directions per concept at the same layer and norm (overrides config random_control)",
    )
    parser.add_argument(
        "--rescale_control", action="store_true",
        help="also run each concept with beta=0, i.e. z' = (1 - alpha) z (overrides config rescale_control)",
    )
    parser.add_argument("--seed", type=int, default=None, help="overrides config seed")
    parser.add_argument("--concept", action="append", default=None,
                        help="only run this concept_vectors name (repeatable); for running concepts in parallel")
    parser.add_argument("--experiment_name", default=None, help="overrides config experiment_name (run dir)")
    parser.add_argument(
        "--intervention", choices=INTERVENTIONS, default=None,
        help="additive: z + alpha*||z||*v/||v|| (default); convex: the original "
             "(1 - alpha) z + alpha*beta*||z||/||v||*v (overrides config intervention)",
    )
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.random_control is not None:
        cfg["random_control"] = args.random_control
    if args.rescale_control:
        cfg["rescale_control"] = True
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.concept:
        names = {c["name"] for c in cfg["concept_vectors"]}
        unknown = set(args.concept) - names
        if unknown:
            raise SystemExit(f"Unknown --concept {sorted(unknown)}; config has {sorted(names)}")
        cfg["concept_vectors"] = [c for c in cfg["concept_vectors"] if c["name"] in args.concept]
    if args.experiment_name is not None:
        cfg["experiment_name"] = args.experiment_name
    if args.intervention is not None:
        cfg["intervention"] = args.intervention
    # Configs written before 2026-12-26 used the convex formula without naming it;
    # they say `intervention: convex` now. Anything else defaults to additive.
    cfg.setdefault("intervention", "additive")
    seed = int(cfg.get("seed", 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    run_dir = make_run_dir(cfg["experiment_name"])

    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    print(f"Experiment: {cfg['experiment_name']}")
    print(f"Run dir: {run_dir}")

    print("Loading model...")
    net = MODELS.get(cfg["model"]["source"])(cfg["model"])

    print("Loading positions...")
    ds_cfg = cfg["positions"].copy()
    ds_cfg["net"] = net
    positions = DATASETS.get(ds_cfg["source"])(ds_cfg)
    print("Loading evaluation dataset...")
    eval_dataset = None
    if "evaluation_dataset" in cfg:
        eval_cfg = cfg["evaluation_dataset"].copy()
        eval_dataset = load_amplification_eval_dataset(
            eval_cfg["path"],
            max_positions=eval_cfg.get("max_positions"),
        )

    if len(positions) == 0:
        raise ValueError("No positions loaded")

    max_positions = cfg.get("max_positions")
    if max_positions is not None:
        positions = positions[: int(max_positions)]

    print(f"Positions: {len(positions)}")

    print("Loading concept vectors...")
    concepts = load_concept_vectors(cfg["concept_vectors"])

    alpha_range = cfg["alpha_range"]
    n_sims = int(cfg.get("n_sims", 100))
    beta = float(cfg.get("beta", 0.01))

    n_random = int(cfg.get("random_control", 0))
    rescale_control = bool(cfg.get("rescale_control", False))
    intervention = cfg["intervention"]
    if intervention == "additive":
        beta = 1.0  # unused by the additive formula; recorded as 1 for clarity
        if rescale_control:
            print("Note: rescale_control skipped (the additive intervention never rescales z).")
            rescale_control = False
    print(f"Intervention: {intervention}")

    def run_one(name: str, vector: np.ndarray, layer: str, beta_i: float) -> dict:
        results = run_amplification_experiment(
            net=net,
            concept_vector=vector,
            layer=layer,
            positions=positions,
            alpha_range=alpha_range,
            n_sims=n_sims,
            beta=beta_i,
            intervention=intervention,
        )
        if eval_dataset is not None:
            eval_summary = evaluate_concept_on_dataset(
                net,
                concept_vector=vector,
                layer=layer,
                eval_dataset=eval_dataset,
                alpha_range=alpha_range,
                n_sims=n_sims,
                beta=beta_i,
                intervention=intervention,
            )
        else:
            eval_summary = None
        return {
            "name": name,
            "layer": layer,
            "beta": beta_i,
            "intervention": intervention,
            "results": {
                str(alpha): {
                    "move_change_rate": r.move_change_rate,
                    "value_shift_mean": r.value_shift_mean,
                    "value_shift_std": r.value_shift_std,
                    "n_positions": r.n_positions,
                }
                for alpha, r in results.items()
            },
            "eval": eval_summary,
        }

    all_results = {}

    for concept in concepts:
        print(f"Running concept: {concept['name']} (layer {concept['layer']})")
        concept_out = run_one(concept["name"], concept["vector"], concept["layer"], beta)
        concept_out["path"] = concept["path"]

        if n_random > 0 or rescale_control:
            random_runs = []
            # Seed per concept name (stable across processes), so concepts don't share directions.
            dir_seed = seed * 1_000_003 + zlib.crc32(concept["name"].encode())
            directions = random_directions_like(concept["vector"], n_random, seed=dir_seed)
            for k, direction in enumerate(directions):
                print(f"  control: random direction {k + 1}/{n_random}")
                random_runs.append(run_one(f"{concept['name']}__random{k}", direction, concept["layer"], beta))
            rescale_run = None
            if rescale_control:
                print("  control: rescale only (beta = 0)")
                rescale_run = run_one(f"{concept['name']}__rescale_only", concept["vector"], concept["layer"], 0.0)
            concept_out["controls"] = {
                "seed": seed,
                "direction_seed": dir_seed,
                "random": random_runs,
                "rescale_only": rescale_run,
            }
            concept_out["control_summary"] = summarize_controls(concept_out, random_runs, rescale_run)

        all_results[concept["name"]] = concept_out
        save_json(concept_out, run_dir / f"{concept['name']}_results.json")

    save_json(all_results, run_dir / "results.json")
    print("Done.")


if __name__ == "__main__":
    main()
