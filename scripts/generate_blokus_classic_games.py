#!/usr/bin/env python3
"""
Generate training datasets for 4-player Classic Blokus (random or heuristic policy).

Generates two types of datasets:
1. Random policy: Each player chooses uniformly at random from legal moves
2. Heuristic policy: Moves weighted by BlokusClassicHeuristics (hand-written priors)

Usage:
    python generate_blokus_classic_games.py --output dataset_classic.npy --num-games 5000 --policy heuristic

Output:
    - Pickled list of Sample objects (alphazero.trainer.Sample)
    - Ready for training with alphazero/trainer.py
"""

import argparse
import pickle
from pathlib import Path
from typing import Callable

import numpy as np
import sys

# Add alphazero to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from alphazero.games.registers import BOARDS_REGISTER, CONFIGS_REGISTER
from alphazero.trainer import Sample
from alphazero.games.blokus import BlokusClassicBoard, BlokusClassicHeuristics


class BlokusClassicDatasetGenerator:
    """Generate training games for 4-player Classic Blokus."""

    def __init__(self, board_size: int = 20, pieces_path: Path = None):
        self.board_size = board_size
        self.pieces_path = pieces_path or Path(__file__).parent.parent / "pieces.json"
        self.board = BlokusClassicBoard(n=board_size, pieces_path=self.pieces_path)
        self.heuristics = BlokusClassicHeuristics

    def generate_random_policy_game(self) -> list[Sample]:
        """
        Play one game with random move selection (uniform).
        Returns list of Sample objects (one per move).
        """
        board = self.board.clone()
        samples = []

        while not board.is_over():
            legal_moves = board.get_moves(player=board.player, include_pass=False)
            legal_moves.append(board.pass_move)

            if not legal_moves:
                break

            # Uniform random move selection
            move_probs = {move: 1.0 / len(legal_moves) for move in legal_moves}

            # Get board state before move
            state = board.clone()

            # Play move
            # np.random.choice can't sample from a list of tuples; sample an index
            keys = list(move_probs.keys())
            move = keys[np.random.choice(len(keys), p=list(move_probs.values()))]
            board.play(move)

            # Record sample
            samples.append(Sample(
                board=state,
                move_probs=move_probs,
                value=0.0,  # Will be filled by trainer
            ))

        return samples

    def generate_heuristic_policy_game(self) -> list[Sample]:
        """
        Play one game with moves sampled from BlokusClassicHeuristics priors.
        Returns list of Sample objects (one per move).
        """
        board = self.board.clone()
        samples = []

        while not board.is_over():
            legal_moves = board.get_moves(player=board.player, include_pass=False)

            if not legal_moves:
                # Must pass
                move_probs = {board.pass_move: 1.0}
                state = board.clone()
                board.play(board.pass_move)
                samples.append(Sample(board=state, move_probs=move_probs, value=0.0))
                continue

            # Compute prior weights for all legal moves
            weights = []
            for move in legal_moves:
                piece_id, orientation_id, row, col = move
                prior = self.heuristics.compute_move_prior(
                    board, piece_id, orientation_id, row, col, board.player
                )
                weights.append(prior)

            # Include pass move with lower weight
            weights_arr = np.array(weights, dtype=float)
            pass_weight = np.mean(weights_arr) * 0.1 if len(weights_arr) > 0 else 0.1
            legal_moves.append(board.pass_move)
            weights.append(pass_weight)

            # Normalize to probabilities
            weights = np.array(weights, dtype=float)
            weights = np.maximum(weights, 1e-6)  # Avoid division by zero
            weights /= np.sum(weights)

            move_probs = {move: float(w) for move, w in zip(legal_moves, weights)}

            # Get board state before move
            state = board.clone()

            # Sample move weighted by prior
            move = legal_moves[np.random.choice(len(legal_moves), p=weights)]
            board.play(move)

            # Record sample
            samples.append(Sample(
                board=state,
                move_probs=move_probs,
                value=0.0,  # Will be filled by trainer
            ))

        return samples

    def generate_dataset(
        self,
        num_games: int,
        policy: str = "random",
        verbose: bool = True,
    ) -> list[Sample]:
        """
        Generate training dataset with specified policy.

        Args:
            num_games: Number of games to generate
            policy: "random" or "heuristic" for move selection strategy
            verbose: Print progress

        Returns:
            List of Sample objects
        """
        if policy == "pentobi":  # old name, kept so existing commands still run
            policy = "heuristic"
        if policy not in ["random", "heuristic"]:
            raise ValueError(f"Unknown policy: {policy}")

        policy_fn = (
            self.generate_random_policy_game
            if policy == "random"
            else self.generate_heuristic_policy_game
        )

        all_samples = []
        for game_idx in range(num_games):
            samples = policy_fn()
            all_samples.extend(samples)

            if verbose and (game_idx + 1) % 100 == 0:
                print(f"[{policy.upper()}] Generated {game_idx + 1}/{num_games} games "
                      f"({len(all_samples)} samples)")

        return all_samples


def main():
    parser = argparse.ArgumentParser(
        description="Generate 4-player Classic Blokus training datasets"
    )
    parser.add_argument("--output", type=str, required=True,
                        help="Output file path (pickle format)")
    parser.add_argument("--num-games", type=int, default=1000,
                        help="Number of games to generate")
    parser.add_argument("--policy", type=str, default="random",
                        choices=["random", "heuristic", "pentobi"],
                        help="Move selection policy ('pentobi' is a deprecated alias for 'heuristic')")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--board-size", type=int, default=20,
                        help="Board size for Classic Blokus")

    args = parser.parse_args()

    np.random.seed(args.seed)

    print(f"Generating {args.num_games} games with {args.policy} policy...")
    print(f"Board size: {args.board_size}x{args.board_size}")
    print(f"Output: {args.output}")

    generator = BlokusClassicDatasetGenerator(board_size=args.board_size)
    samples = generator.generate_dataset(
        num_games=args.num_games,
        policy=args.policy,
        verbose=True,
    )

    print(f"\nTotal samples: {len(samples)}")

    # Save to pickle
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(samples, f)

    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
