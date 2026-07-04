#!/usr/bin/env python3
"""
Merge multiple JSONL game files into a single dataset for training.
"""

import argparse
import json
from pathlib import Path


def merge_game_files(input_files: list[str], output_file: str):
    """
    Merge multiple JSONL game files into one.
    
    ARGUMENTS:
        - input_files: list of JSONL file paths
        - output_file: output JSONL file path
    """
    
    total_games = 0
    
    with open(output_file, 'w') as out_f:
        for input_file in input_files:
            print(f"Reading {input_file}...")
            with open(input_file, 'r') as in_f:
                for line in in_f:
                    out_f.write(line)
                    total_games += 1
    
    print(f"Merged {total_games} games into {output_file}")
    return total_games


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge Blokus game JSONL files")
    parser.add_argument("--input", type=str, nargs="+", required=True, help="Input JSONL files")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL file")
    
    args = parser.parse_args()
    merge_game_files(args.input, args.output)
