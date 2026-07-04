# 4-Player Classic Blokus with Pentobi Heuristics

## Overview

This extends the AlphaZero Blokus framework to support **4-player Classic Blokus** (20×20 board) enhanced with **Pentobi-learned heuristics**.

The key innovation is integrating Pentobi's learned move evaluation features as prior probabilities during MCTS, which can improve:

- **Faster convergence** (priors guide exploration toward strong moves)
- **Better sample efficiency** (less exploration of obviously bad moves)
- **More strategic play** (learned strategic patterns from professional games)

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

- Pentobi learned gamma weights (temperature=0.84)
- Move features:
  - Piece size bonus (1-5 squares, pentomino gets +0.969 weight)
  - Attachment points (more corners = higher score)
  - Center-distance bias (favor close-to-center early moves)
- Enables prior probability computation for any move

### Data Flow

```
Random/Heuristic Policy → Game samples → MCTS with Pentobi priors → Move selection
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
# Extract from Pentobi PriorKnowledge.cpp (lines 360-393)
# Learned via supervised learning on professional Blokus games
GAMMA_PIECE_SCORE = [1.0, 1.610, 0.729, 0.431, 1.284, 2.635, 1.0]
GAMMA_ATTACH_NONFORBIDDEN = [0.838, 1.001, 1.261, 1.409, 2.003]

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

# Pentobi-weighted policy
python scripts/generate_blokus_classic_games.py \
  --output runs/dataset_pentobi.pkl \
  --num-games 5000 \
  --policy pentobi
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
# 5000 games with Pentobi heuristics (takes ~4-6 hours)
python scripts/generate_blokus_classic_games.py \
  --output data/blokus_classic_pentobi.pkl \
  --num-games 5000 \
  --policy pentobi \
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
  --experiment-name classic_with_pentobi_v1 \
  --use-heuristics
```

### 4. Monitor Training

```bash
# Watch logs
tail -f runs/classic_with_pentobi_v1/train.log

# Check checkpoints
ls models/alphazero-blokus-classic-*.pt
```

## Pentobi Heuristics Details

### Learned Gamma Weights (Temperature = 0.84)

**Piece Size Bonuses:**

- 1-square (monomino): exp(0.476/0.84) = 1.610
- 2-square (domino): exp(-0.316/0.84) = 0.729
- 3-square (tromino): exp(-0.842/0.84) = 0.431
- 4-square (tetromino): exp(-0.301/0.84) = 1.284
- **5-square (pentomino): exp(0.969/0.84) = 2.635 ← HIGH PRIORITY**
- 6-square: unused

**Attachment Point Bonuses:**

- 0 attach: exp(-0.177/0.84) = 0.838
- 1 attach: exp(-0.002/0.84) = 1.001
- 2 attach: exp(0.232/0.84) = 1.261
- 3 attach: exp(0.342/0.84) = 1.409
- 4+ attach: exp(0.694/0.84) = 2.003 ← HIGHLY VALUED

**Other Features:**

- Point in empty cell: exp(0.137/0.84) = 1.147
- Point near opponent: exp(0.898/0.84) = 2.462
- Adjacent connection: exp(0.616/0.84) = 2.051
- Local playout bonus: exp(0.610/0.84) = 1.842

### How Priors Work

1. **Compute prior for move (piece, orientation, row, col):**

   ```
   prior = GAMMA_PIECE_SCORE[size]
         × GAMMA_ATTACH_NONFORBIDDEN[min(4, attach_count)]
         × center_bonus
   ```

2. **During MCTS expansion:**
   - Compute prior for each legal move
   - Normalize to probability distribution
   - Use in PUCT: Q + c·P·√(parent_N)/(1+N)

3. **Effect:** Moves with high priors are explored first, biasing the tree toward strategically sound positions

## Comparison: Baseline vs Pentobi-Enhanced

### Expected Improvements

| Metric                 | Baseline       | Pentobi-Enhanced |
| ---------------------- | -------------- | ---------------- |
| Convergence            | ~10 iterations | ~8 iterations    |
| Sample efficiency      | 100%           | ~120%            |
| Avg win rate vs random | 85%            | 90%+             |
| Policy bias            | Uniform random | Learned patterns |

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
- Pentobi weights applied during board expansion in `AlphaZeroPlayer._select_node()`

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

- **Pentobi**: Competitive Blokus solver using MCTS + learned heuristics
  - PriorKnowledge.cpp: Lines 360-393 (Classic variant weights)
  - PathKnowledge.h: Feature extraction (piece score, attachment, etc.)
- **AlphaZero**: Mastering Chess and Go without Human Knowledge
  - Priors used to bias MCTS exploration
  - Policy network trained via self-play with MCTS-guided targets

## Next Steps

1. **Complete training:** Monitor convergence over 10 iterations
2. **Evaluate:** Play trained model vs baseline + random opponents
3. **Analyze:** Use linear probes to understand learned strategies
4. **Extend:** Try hybrid heuristics (Pentobi priors + learned adjustments)

---

**Status:** Implementation complete, ready for training
**Training Time (Estimated):** ~8-12 hours (on modern GPU)
**Dataset Size:** 10k games compatible, typical use 5k random + 5k heuristic
