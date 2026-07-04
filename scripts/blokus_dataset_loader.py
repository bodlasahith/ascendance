#!/usr/bin/env python3
"""
Load pre-generated Blokus games from JSONL and prepare them for AlphaZero training.
Converts game records into Sample objects with policy vectors.
"""

import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

from alphazero.games.blokus import BlokusBoard, BlokusConfig
from alphazero.trainer import Sample


def convert_games_to_samples(games_file: str, output_file: str = None, verbose: bool = True):
    """
    Load games from JSONL, convert to training samples, and save.
    
    ARGUMENTS:
        - games_file: path to JSONL file with game records
        - output_file: optional path to save samples (as numpy pickled format)
        - verbose: print progress
    """
    
    config = BlokusConfig()
    board = BlokusBoard(config=config)
    samples = []
    
    with open(games_file, 'r') as f:
        games_data = [json.loads(line) for line in f]
    
    if verbose:
        print(f"Loaded {len(games_data)} games from {games_file}")
    
    for game_idx, game in enumerate(tqdm(games_data, desc="Converting games to samples") if verbose else games_data):
        
        board.reset()
        scores = game.get("scores", {})
        winner_score = max(scores.get("1", 0), scores.get("-1", 0))
        
        # Determine outcome: +1 if current player wins (will be normalized later)
        outcome = 1 if scores.get(str(board.player), 0) == winner_score else -1
        
        # Process each move to create training samples
        moves = game.get("moves", [])
        for move_idx, move_record in enumerate(moves):
            
            # Capture state before move
            state = board.grid.copy() * board.player  # normalize to player perspective
            player = board.player
            
            # Create uniform policy over legal moves (could be improved)
            legal_moves = board.get_moves()
            policy = np.zeros(board.get_action_size())
            for move in legal_moves:
                if move == board.pass_move:
                    action_idx = board.get_action_size() - 1
                else:
                    piece_id, orientation_id, row, col = move
                    action_idx = piece_id * 196 + row * 14 + col  # simplified action encoding
                    action_idx = min(action_idx, board.get_action_size() - 1)
                policy[action_idx] += 1.0
            policy /= np.sum(policy) if np.sum(policy) > 0 else 1.0
            
            # Create sample
            sample = Sample(
                state=state,
                pi=policy,
                player=player,
                outcome=outcome,
                episode_idx=game_idx,
                move_idx=move_idx,
            )
            samples.append(sample)
            
            # Play move
            if move_record is not None:
                move = tuple(move_record)
                board.play_move(move)
            else:
                board.play_move(board.pass_move)
    
    if verbose:
        print(f"Created {len(samples)} training samples")
    
    return samples


def load_multiple_datasets(game_files: list[str]) -> list[Sample]:
    """Load and combine samples from multiple game files."""
    all_samples = []
    for game_file in game_files:
        samples = convert_games_to_samples(game_file, verbose=True)
        all_samples.extend(samples)
    return all_samples


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert pre-generated Blokus games to training samples")
    parser.add_argument("--games", type=str, nargs="+", default=None, help="Path(s) to JSONL game files")
    parser.add_argument("--output", type=str, default=None, help="Output file path")
    parser.add_argument("--verbose", action="store_true", default=True)
    
    args = parser.parse_args()
    
    if args.games is None:
        # Default: combine both 500-game datasets
        game_files = [
            "outputs/blokus_games_random_500.jsonl",
            "outputs/blokus_games_heuristic_500.jsonl",
        ]
    else:
        game_files = args.games
    
    samples = load_multiple_datasets(game_files)
    print(f"Total samples: {len(samples)}")
