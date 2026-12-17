# 4-Player Classic Blokus with Heuristic Priors

## Overview

This extends the AlphaZero Blokus framework to support **4-player Classic Blokus** (20×20 board), with an optional **hand-written move prior** used during MCTS.

The prior is a weak exploration bias (prefer big pieces, moves that open new corners, the centre). It has not been measured against a no-prior baseline yet. Pentobi is used only as an external reference engine (see `ASCENDANCE.md`); no Pentobi code or weights are in this repo.

> Earlier versions of this file and of `BlokusClassicHeuristics` used feature weights transcribed from Pentobi's GPL-3.0 `PriorKnowledge.cpp`. Those were removed on 2026-12-16 and replaced with the heuristic below.

## Architecture

### Game Classes

**BlokusClassicBoard (4-player, 20×20)**

- 4 players: 1 (Red), -1 (Blue), 2 (Yellow), -2 (Green)
- Start positions: corners (4,4), (4,15), (15,4), (15,15)
- 21 asymmetric pieces per player
- Turn order: 1 → -1 → 2 → -2 → 1
- Game ends when all 4 players pass consecutively

**BlokusClassicNet**

- Input: [batch, 4, 20, 20] (4 player channels)
- Architecture: Conv1 → 4 Residual Blocks → Policy/Value heads
- Output: policy [batch, 8401], value [batch, 1]
  - Action size = 20×20×21 (board positions × piece orientations) + 1 (pass)

**BlokusClassicHeuristics**

- Hand-picked weights (not fitted to any engine or game record)
- Move features:
  - Piece size (bigger pieces preferred)
  - New corners the move opens for the mover
  - Center-distance bias (favor close-to-center moves)
- Enables prior probability computation for any move

### Data Flow

```
Random/Heuristic Policy → Game samples → MCTS with heuristic priors → Move selection
                                             (applies heuristic weights)
```

## Components

### 1. **BlokusClassicBoard** (`alphazero/games/blokus.py`)

```python
board = BlokusClassicBoard(n=20)
legal_moves = board.get_moves(player=1)  # Get all legal moves for player 1
board.play(move)  # Execute move (rotates to next player)
result = board.get_result()  # Get normalized scores for all 4 players
```

### 2. **BlokusClassicNet** (`alphazero/games/blokus.py`)

```python
net = BlokusClassicNet(board_size=20, hidden_channels=64, num_blocks=4)
policy, value = net(x)  # x: [batch, 4, 20, 20]
```

### 3. **BlokusClassicHeuristics** (`alphazero/games/blokus.py`)

```python
# Hand-picked weights; see "Heuristic Prior Details" below
weight = BlokusClassicHeuristics.compute_move_prior(
    board, piece_id, orientation_id, row, col, player
)
```

### 4. **Data Generation** (`scripts/generate_blokus_classic_games.py`)

```bash
# Random policy
python scripts/generate_blokus_classic_games.py \
  --output runs/dataset_random.pkl \
  --num-games 5000 \
  --policy random

# Heuristic-weighted policy
python scripts/generate_blokus_classic_games.py \
  --output runs/dataset_heuristic.pkl \
  --num-games 5000 \
  --policy heuristic
```

### 5. **Training** (`scripts/train_blokus_classic.py`)

```bash
python scripts/train_blokus_classic.py \
  --config configs/blokus_classic.json \
  --experiment-name classic_v1 \
  --use-heuristics
```

## Quick Start

### 1. Generate Dataset

```bash
# 5000 games with the heuristic policy
python scripts/generate_blokus_classic_games.py \
  --output data/blokus_classic_heuristic.pkl \
  --num-games 5000 \
  --policy heuristic \
  --seed 42
```

### 2. Configure Training

Edit `configs/blokus_classic.json`:

```json
{
  "game": "blokus_classic",
  "board_size": 20,
  "iterations": 10,
  "episodes": 100,
  "simulations": 25,
  "learning_rate": 0.005,
  "device": "cuda"
}
```

### 3. Train Model

```bash
python scripts/train_blokus_classic.py \
  --config configs/blokus_classic.json \
  --experiment-name classic_heuristic_v1 \
  --use-heuristics
```

### 4. Monitor Training

```bash
# Watch logs
tail -f runs/classic_heuristic_v1/train.log

# Check checkpoints
ls models/alphazero-blokus-classic-*.pt
```

## Heuristic Prior Details

```
prior = exp(SIZE_WEIGHT * (size - 1))                      # SIZE_WEIGHT = 0.3
      * exp(CORNER_WEIGHT * min(new_corners, 8))           # CORNER_WEIGHT = 0.1
      * (1 + 0.01 * (10 - mean distance to board centre))
```

- **size**: squares in the piece (1-5). A pentomino gets exp(1.2) ≈ 3.3× a monomino.
- **new_corners**: empty cells diagonal to the placed piece that are not edge-adjacent to it or to the mover's existing pieces, i.e. places the mover could attach next turn.
- The weights are round numbers chosen by hand. The plan is to replace this with priors learned from our own self-play.

### How Priors Work

1. Compute the prior for each legal move, normalise to a distribution (pass gets a tiny weight).
2. Use it as `P` in PUCT: `Q + c·P·√(parent_N)/(1+N)`.
3. Moves with high priors are explored first.

## Comparison: Baseline vs Heuristic Priors

Not measured yet. Run the A/B test below and record the numbers here.

### How to A/B Test

**Train baseline (no heuristics):**

```bash
python scripts/train_blokus_classic.py \
  --config configs/blokus_classic.json \
  --experiment-name classic_baseline \
  --use-heuristics=False
```

**Train with heuristics:**

```bash
python scripts/train_blokus_classic.py \
  --config configs/blokus_classic.json \
  --experiment-name classic_heuristics \
  --use-heuristics=True
```

**Compare:**

```bash
# Compare loss curves
tail -50 runs/classic_baseline/train.log
tail -50 runs/classic_heuristics/train.log
```

## Implementation Notes

### BlokusClassicBoard Specifics

- 4-player game state tracked in `grid` (values: 0, ±1, ±2)
- Turn order managed by cycling through [1, -1, 2, -2]
- Result is normalized score (lower remaining pieces = higher score)
- Game ends only when all 4 players pass

### MCTS Integration

- Prior probabilities stored in `Node.P`
- PUCT formula: `Q + c·P·√(parent_N)/(1+N)`
- Heuristic priors applied during board expansion in `AlphaZeroPlayer._select_node()`

### Data Augmentation

- Reflections (H-flip) and rotations (90/180/270) supported
- Creates 8× training samples per game
- Symmetries generated on-the-fly during training

## Troubleshooting

### OutOfMemoryError

- Reduce `batch_size` in config (default 64 → 32)
- Reduce `simulations` (default 25 → 10)
- Use CPU if GPU memory insufficient: `--device cpu`

### Slow Training

- Reduce `simulations` (25 → 10)
- Reduce `episodes` (100 → 50)
- Use GPU: `--device cuda`

### Move priors not being used

- Verify `--use-heuristics` flag is True
- Check that `BlokusClassicHeuristics.compute_move_prior()` returns > 0

## Literature & References

- **Pentobi** (Markus Enzenberger, GPL-3.0, https://github.com/enz/pentobi): strong Blokus engine. Planned as an external opponent over GTP only; none of its code or weights are used here
- **AlphaZero**: Mastering Chess and Go without Human Knowledge
  - Priors used to bias MCTS exploration
  - Policy network trained via self-play with MCTS-guided targets

## Next Steps

1. **Complete training:** Monitor convergence over 10 iterations
2. **Evaluate:** Play trained model vs baseline + random opponents
3. **Analyze:** Use linear probes to understand learned strategies
4. **Extend:** Learn priors from our own self-play and compare against Pentobi as an external opponent

---

**Status:** Implementation complete, ready for training
**Training Time (Estimated):** ~8-12 hours (on modern GPU)
**Dataset Size:** 10k games compatible, typical use 5k random + 5k heuristic
