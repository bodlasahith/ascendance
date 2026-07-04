#!/bin/bash

# Blokus AlphaZero Training Launcher
# Generates large dataset, merges games, and trains the network

set -e  # exit on error

PYTHONPATH=. 
export PYTHONPATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

# Activate virtual environment
source .venv/bin/activate

echo "=========================================="
echo "Blokus AlphaZero Training Pipeline"
echo "=========================================="

# Step 1: Check if large datasets exist
echo -e "\n[1/5] Checking dataset status..."

RANDOM_5K="outputs/blokus_games_random_5k.jsonl"
HEURISTIC_5K="outputs/blokus_games_heuristic_5k.jsonl"
MERGED_DATASET="outputs/blokus_games_10k_merged.jsonl"

if [ ! -f "$RANDOM_5K" ] || [ ! -f "$HEURISTIC_5K" ]; then
    echo "    WARNING: 5k datasets not yet complete. Generating..."
    python scripts/generate_blokus_games.py --games 5000 --policy random --out "$RANDOM_5K"
    python scripts/generate_blokus_games.py --games 5000 --policy heuristic --epsilon 0.05 --out "$HEURISTIC_5K"
else
    RANDOM_SIZE=$(wc -l < "$RANDOM_5K")
    HEURISTIC_SIZE=$(wc -l < "$HEURISTIC_5K")
    echo "    ✓ Found random dataset: $RANDOM_SIZE games"
    echo "    ✓ Found heuristic dataset: $HEURISTIC_SIZE games"
fi

# Step 2: Merge datasets
echo -e "\n[2/5] Merging datasets..."
if [ ! -f "$MERGED_DATASET" ]; then
    python scripts/merge_games.py --input "$RANDOM_5K" "$HEURISTIC_5K" --output "$MERGED_DATASET"
    TOTAL_GAMES=$(wc -l < "$MERGED_DATASET")
    echo "    ✓ Merged dataset: $TOTAL_GAMES games"
else
    TOTAL_GAMES=$(wc -l < "$MERGED_DATASET")
    echo "    ✓ Merged dataset already exists: $TOTAL_GAMES games"
fi

# # Step 3: Estimate training time
# echo -e "\n[3/5] Estimating training duration..."
# python alphazero/trainer.py \
#     --game "blokus" \
#     --config "configs/blokus.json" \
#     -x 2>&1 | tail -20 || echo "    (Time estimation skipped)"

# Step 4: Confirm before training
echo -e "\n[4/5] Ready to train!"
echo "    Dataset: $MERGED_DATASET ($TOTAL_GAMES games)"
echo "    Config: configs/blokus.json"
echo "    Model will be saved to: models/alphazero-blokus.pt"

read -p "    Continue with training? (y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "    Training cancelled."
    exit 0
fi

# Step 5: Run training
echo -e "\n[5/5] Starting training..."
python alphazero/trainer.py \
    --game "blokus" \
    --experiment-name "alphazero-blokus-v1" \
    --config "configs/blokus.json" 2>&1 | tee "runs/blokus_training_$(date +%Y%m%d_%H%M%S).log"

echo -e "\n=========================================="
echo "Training complete!"
echo "=========================================="
