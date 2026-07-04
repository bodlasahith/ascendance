#!/usr/bin/env python3
"""
Build an STS-style evaluation JSONL from vetted spine concept positions.

Each output line has:
  - grid: 8x8 board array
  - player: side to move (1 or -1)
  - solutions: list of accepted moves, each [row, col]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from alphazero.games.othello import OthelloBoard, OthelloNet
from alphazero.players import AlphaZeroPlayer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create STS-style eval JSONL from spine positions.")
    parser.add_argument(
        "--spine-run",
        default="runs/spine_concept_vectors_evals/20260204_220337",
        help="Path to a spine concept run directory containing pos_*/position.json",
    )
    parser.add_argument(
        "--out",
        default="data/STS_concept_eval.jsonl",
        help="Output JSONL path.",
    )
    parser.add_argument(
        "--layer",
        default="bn2",
        help="Layer key to read test constraint satisfaction from results.json.",
    )
    parser.add_argument(
        "--min-test-cs",
        type=float,
        default=1.0,
        help="Keep positions with test_constraint_satisfaction >= this threshold.",
    )
    parser.add_argument(
        "--solution-sims",
        type=int,
        default=400,
        help="MCTS simulations used to compute the reference solution move.",
    )
    parser.add_argument(
        "--max-positions",
        type=int,
        default=None,
        help="Optional cap on number of vetted positions to export.",
    )
    parser.add_argument(
        "--model-name",
        default="alphazero-othello-8",
        help="Pretrained model name.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="models/",
        help="Directory containing pretrained model files.",
    )
    return parser.parse_args()


def load_test_cs(results_path: Path, layer: str) -> float | None:
    if not results_path.exists():
        return None
    data = json.loads(results_path.read_text())
    return data.get(layer, {}).get("spine_pair_separation", {}).get("test_constraint_satisfaction")


def main() -> None:
    args = parse_args()

    run_dir = Path(args.spine_run)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not run_dir.exists():
        raise FileNotFoundError(f"Spine run directory not found: {run_dir}")

    net = OthelloNet.from_pretrained(args.model_name, args.checkpoint_path)
    player = AlphaZeroPlayer(n_sim=args.solution_sims, nn=net)

    pos_dirs = sorted(run_dir.glob("pos_*"))
    kept = 0
    skipped = 0
    exported = 0

    with out_path.open("w", encoding="utf-8") as f:
        for pos_dir in pos_dirs:
            if args.max_positions is not None and exported >= args.max_positions:
                break
            position_path = pos_dir / "position.json"
            results_path = pos_dir / "results.json"
            if not position_path.exists():
                skipped += 1
                continue

            test_cs = load_test_cs(results_path, args.layer)
            if test_cs is None or test_cs < args.min_test_cs:
                skipped += 1
                continue

            position = json.loads(position_path.read_text())
            grid = np.asarray(position["grid"], dtype=int)
            board = OthelloBoard(n=grid.shape[0], grid=grid.copy(), player=int(position["player"]))

            player.reset()
            move, _, _, _ = player.get_move(board, temp=0)
            print(f"[{exported + 1}] {pos_dir.name} -> solution {move}", flush=True)

            record = {
                "grid": grid.tolist(),
                "player": int(position["player"]),
                "solutions": [[int(move[0]), int(move[1])]],
                "source_pos": pos_dir.name,
                "move_number": position.get("move_number"),
                "layer": args.layer,
                "test_constraint_satisfaction": float(test_cs),
            }
            f.write(json.dumps(record))
            f.write("\n")
            kept += 1
            exported += 1

    print(f"Wrote {kept} records to {out_path}")
    print(f"Skipped {skipped} positions (below threshold or missing files)")


if __name__ == "__main__":
    main()
