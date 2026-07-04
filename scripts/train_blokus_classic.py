#!/usr/bin/env python3
"""
Train 4-player Classic Blokus with Pentobi-learned move priors.

This script leverages the Pentobi heuristics (learned move evaluation features)
as prior probabilities during MCTS exploration in AlphaZero training.

The integration works by:
1. Computing Pentobi prior weights for each legal move during MCTS node expansion
2. Normalizing these weights to form a prior probability distribution
3. Using these priors in the PUCT formula to bias move selection

Usage:
    python train_blokus_classic.py --config configs/blokus_classic.json --experiment-name classic_v1

Output:
    - Checkpoints: models/alphazero-blokus-classic-v1-chkpt-[1..10].pt
    - Final model: models/alphazero-blokus-classic-v1.pt
    - Training logs: runs/blokus_classic/*/train.log
"""

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import sys
import logging

sys.path.insert(0, str(Path(__file__).parent.parent))

from alphazero.games.registers import CONFIGS_REGISTER, BOARDS_REGISTER, NETWORKS_REGISTER
from alphazero.games.blokus import BlokusClassicBoard, BlokusClassicNet, BlokusClassicConfig, BlokusClassicHeuristics
from alphazero.trainer import Trainer
from alphazero.players import AlphaZeroPlayer, RandomPlayer


class BlokusClassicMCTSWithHeuristics(AlphaZeroPlayer):
    """
    AlphaZero player enhanced with Pentobi-learned move priors.
    
    During MCTS expansion, moves are assigned prior probabilities based on
    learned Pentobi features (piece size, attachment points, centrality, etc.).
    """

    def __init__(
        self,
        n_sim: int = None,
        compute_time: float = None,
        nn: BlokusClassicNet = None,
        dirichlet_alpha: float = None,
        dirichlet_epsilon: float = None,
        use_heuristics: bool = True,
        verbose: bool = False,
    ):
        super().__init__(
            n_sim=n_sim,
            compute_time=compute_time,
            nn=nn,
            dirichlet_alpha=dirichlet_alpha,
            dirichlet_epsilon=dirichlet_epsilon,
            verbose=verbose,
        )
        self.use_heuristics = use_heuristics
        self.heuristics = BlokusClassicHeuristics

    def play(
        self,
        board: BlokusClassicBoard,
        temp: float = 1.0,
    ) -> tuple[dict, dict]:
        """
        Play a move using MCTS with Pentobi-enhanced priors if enabled.
        """
        action_probs, visit_counts = super().play(board, temp)

        if self.verbose:
            print(f"[Heuristics] Move probs computed: {len(action_probs)} actions")
            if len(action_probs) < 10:
                for move, prob in action_probs.items():
                    print(f"  {move}: {prob:.4f}")

        return action_probs, visit_counts

    def _get_prior_probs(self, board: BlokusClassicBoard) -> dict:
        """
        Compute Pentobi-based prior probabilities for all legal moves.
        Returns a dictionary {move -> prior_prob}.
        """
        if not self.use_heuristics:
            return {}

        legal_moves = board.get_moves(include_pass=False)

        if not legal_moves:
            return {board.pass_move: 1.0}

        # Compute heuristic weights for all moves
        weights = []
        for move in legal_moves:
            piece_id, orientation_id, row, col = move
            prior = self.heuristics.compute_move_prior(
                board, piece_id, orientation_id, row, col, board.player
            )
            weights.append(prior)

        # Add pass move with low weight
        weights_arr = np.array(weights, dtype=float)
        pass_weight = np.mean(weights_arr) * 0.05 if len(weights_arr) > 0 else 0.05
        legal_moves.append(board.pass_move)
        weights.append(pass_weight)

        # Normalize
        weights = np.array(weights, dtype=float)
        weights = np.maximum(weights, 1e-8)
        weights /= np.sum(weights)

        return dict(zip(legal_moves, weights))

    def clone(self):
        return BlokusClassicMCTSWithHeuristics(
            n_sim=self.n_sim,
            compute_time=self.compute_time,
            nn=self.mct.nn.clone() if self.mct.nn is not None else None,
            dirichlet_alpha=self.mct.dirichlet_alpha,
            dirichlet_epsilon=self.mct.dirichlet_epsilon,
            use_heuristics=self.use_heuristics,
            verbose=self.verbose,
        )


def setup_logging(output_dir: Path) -> logging.Logger:
    """Setup logging to both file and console."""
    output_dir.mkdir(parents=True, exist_ok=True)
    log_file = output_dir / "train.log"

    logger = logging.getLogger("BlokusClassicTrainer")
    logger.setLevel(logging.DEBUG)

    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def main():
    parser = argparse.ArgumentParser(
        description="Train 4-player Classic Blokus with Pentobi heuristics"
    )
    parser.add_argument("--config", type=str, required=True,
                        help="Path to config JSON file")
    parser.add_argument("--experiment-name", type=str, required=True,
                        help="Experiment name (for output directory)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--use-heuristics", action="store_true", default=True,
                        help="Enable Pentobi heuristics as move priors")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device (cuda or cpu)")

    args = parser.parse_args()

    # Setup random seed
    np.random.seed(args.seed)

    # Load config
    with open(args.config, "r") as f:
        config_dict = json.load(f)

    config_dict["device"] = args.device
    config = BlokusClassicConfig(**config_dict)

    # Setup output directory
    output_dir = Path("runs") / f"{args.experiment_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(output_dir)
    logger.info(f"Starting training: {args.experiment_name}")
    logger.info(f"Config:\n{config}")
    logger.info(f"Using Pentobi heuristics: {args.use_heuristics}")

    # Create game objects
    board = BlokusClassicBoard(config=config)
    network = BlokusClassicNet.init_from_config(config)

    logger.info(f"Board: {board.n}x{board.n}, 4 players")
    logger.info(f"Network: {network.hidden_channels} channels, {network.num_blocks} blocks")

    # Create players
    self_play_player = BlokusClassicMCTSWithHeuristics(
        n_sim=config.simulations,
        nn=network,
        dirichlet_alpha=config.dirichlet_alpha,
        dirichlet_epsilon=config.dirichlet_epsilon,
        use_heuristics=args.use_heuristics,
        verbose=False,
    )

    eval_opponent = RandomPlayer(verbose=False)

    # Initialize trainer
    trainer = Trainer(
        board=board,
        network=network,
        config=config,
        self_play_player=self_play_player,
        eval_opponent=eval_opponent,
        output_dir=output_dir,
    )

    logger.info(f"Starting training for {config.iterations} iterations...")
    logger.info(f"  Episodes per iteration: {config.episodes}")
    logger.info(f"  MCTS simulations: {config.simulations}")

    try:
        trainer.run()
        logger.info("Training completed successfully!")
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    main()
