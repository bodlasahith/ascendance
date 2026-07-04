#!/bin/bash

# Quick-start training script for 4-player Classic Blokus with Pentobi heuristics
# Run this script directly to:
#   1. Generate 5000 games (50% random + 50% Pentobi-heuristic)
#   2. Train AlphaZero with Pentobi move priors
#   3. Save checkpoints every 2 iterations

set -e  # Exit on error

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$SCRIPT_DIR/.."

echo "==============================================="
echo "4-Player Classic Blokus Training with Pentobi"
echo "==============================================="
echo ""

# Configuration
BOARD_SIZE=20
ITERATIONS=10
EPISODES=100
SIMULATIONS=25
LEARNING_RATE=0.005
BATCH_SIZE=64
DEVICE="cuda"
SEED=42

# Paths
CONFIG_FILE="${PROJECT_DIR}/configs/blokus_classic.json"
DATASET_RANDOM="${PROJECT_DIR}/runs/dataset_classic_random.pkl"
DATASET_PENTOBI="${PROJECT_DIR}/runs/dataset_classic_pentobi.pkl"
EXPERIMENT_NAME="blokus_classic_pentobi_$(date +%Y%m%d_%H%M%S)"

echo "[1/3] Updating config..."
cat > "$CONFIG_FILE" << EOF
{
  "game": "blokus_classic",
  "board_size": $BOARD_SIZE,
  "num_players": 4,
  "simulations": $SIMULATIONS,
  "dirichlet_alpha": 0.03,
  "dirichlet_epsilon": 0.25,
  "temp_scheduler_type": "linear",
  "temp_max_step": 20,
  "temp_min_step": 25,
  "iterations": $ITERATIONS,
  "episodes": $EPISODES,
  "epochs": 1,
  "batch_size": $BATCH_SIZE,
  "learning_rate": $LEARNING_RATE,
  "data_augmentation": true,
  "device": "$DEVICE",
  "eval_opponent": "mcts",
  "eval_episodes": 10,
  "do_eval": true,
  "save": true,
  "save_checkpoints": true,
  "checkpoint_interval": 2,
  "_comment": "4-player Classic Blokus with Pentobi-learned move priors"
}
EOF
echo "✓ Config saved to $CONFIG_FILE"
echo ""

echo "[2/3] Generating datasets..."
mkdir -p "${PROJECT_DIR}/runs"

if [ ! -f "$DATASET_RANDOM" ]; then
    echo "  Generating random policy dataset (2500 games)..."
    python "$SCRIPT_DIR/generate_blokus_classic_games.py" \
        --output "$DATASET_RANDOM" \
        --num-games 2500 \
        --policy random \
        --seed "$SEED"
fi

if [ ! -f "$DATASET_PENTOBI" ]; then
    echo "  Generating Pentobi-weighted policy dataset (2500 games)..."
    python "$SCRIPT_DIR/generate_blokus_classic_games.py" \
        --output "$DATASET_PENTOBI" \
        --num-games 2500 \
        --policy pentobi \
        --seed "$SEED"
fi
echo "✓ Datasets ready"
echo ""

echo "[3/3] Starting training..."
echo "  Experiment: $EXPERIMENT_NAME"
echo "  Iterations: $ITERATIONS (100 episodes/iter)"
echo "  MCTS Simulations: $SIMULATIONS per move"
echo "  Learning rate: $LEARNING_RATE"
echo "  Batch size: $BATCH_SIZE"
echo "  Device: $DEVICE"
echo ""

python "$SCRIPT_DIR/train_blokus_classic.py" \
    --config "$CONFIG_FILE" \
    --experiment-name "$EXPERIMENT_NAME" \
    --use-heuristics \
    --device "$DEVICE" \
    --seed "$SEED"

echo ""
echo "==============================================="
echo "✓ Training complete!"
echo "==============================================="
echo ""
echo "Output directory: runs/$EXPERIMENT_NAME"
echo "Final model: models/alphazero-blokus-classic-v1.pt"
echo "Checkpoints: models/alphazero-blokus-classic-v1-chkpt-*.pt"
echo ""
echo "Next steps:"
echo "  1. Review training logs: tail -100 runs/$EXPERIMENT_NAME/train.log"
echo "  2. Compare vs baseline: bash scripts/compare_blokus_models.sh"
echo "  3. Play against model: python alphazero/game_cli.py --blokus-classic --net alphazero-blokus-classic-v1"
