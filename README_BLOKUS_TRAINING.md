# Blokus AlphaZero Training Strategy & Guide

## Overview

We've set up a full AlphaZero training pipeline for 2-player Blokus (14×14 board, 21 asymmetric pieces). The training follows these phases:

1. **Dataset Generation** (10,000 games via self-play heuristic)
2. **Network Architecture** (BlokusNet: simple feed-forward baseline)
3. **Training Loop** (10 iterations of self-play → optimize → evaluate)
4. **Model Evaluation** (vs random player baseline)

---

## Dataset Strategy

### Size Justification

| Game       | Board     | Complexity   | Typical Dataset      |
| ---------- | --------- | ------------ | -------------------- |
| Chess      | 8×8 var   | ~10^120      | 5M-20M pre-generated |
| AlphaGo    | 19×19     | ~10^170      | 30M during self-play |
| Othello    | 8×8       | ~10^28       | 10k-100k             |
| **Blokus** | **14×14** | **10^60-80** | **10,000-50,000**    |
| Connect4   | 7×6       | ~10^13       | 1k-10k               |

**Decision: 10,000 games** = 5,000 random + 5,000 heuristic

**Rationale:**

- Random games provide stochastic diversity (exploration)
- Heuristic games (piece-size + corner-aware) provide quality signal (exploitation)
- 10k strikes balance between compute time and signal strength
- Scalable: can extend to 50k mid-training if needed

### Generation Progress

```
✓ Completed: 1,000 preview games (500 random + 500 heuristic)
⏳ In Progress: 10,000 games total (5k each policy)
  - Random 5k: Started 20:13 EST, ~2-3 hrs ETA
  - Heuristic 5k: Started 20:13 EST, ~2-3 hrs ETA
```

**Expected Output:**

- File size: ~37 MB (merged)
- Format: JSONL (one game per line)
- Each game: scores, winner, move sequence
- Sample: ~30-35 moves per game

---

## Training Configuration

**File:** `configs/blokus.json`

```json
{
    "game": "blokus",
    "board_size": 14,
    "simulations": 25,          # MCTS depth during training
    "dirichlet_alpha": 0.15,    # Exploration noise
    "dirichlet_epsilon": 0.25,  # Noise mixing
    "temp_scheduler_type": "linear",
    "temp_max_step": 20,        # Exploration (early moves)
    "temp_min_step": 10,        # Exploitation (late moves)
    "iterations": 10,           # Training rounds
    "episodes": 100,            # Self-play games per iteration
    "epochs": 5,                # Network optimization passes
    "batch_size": 64,           # Gradient batch size
    "learning_rate": 0.005,     # SGD learning rate
    "data_augmentation": true,  # Reflections + rotations
    "device": "cpu",            # Use CPU (no CUDA)
    "eval_opponent": "random",  # Evaluation baseline
    "eval_episodes": 10,        # Eval games per iter
    "do_eval": true,
    "save": true,
    "save_checkpoints": true
}
```

### Config Rationale

- **Simulations (25):** CPU-friendly. Reduces self-play depth; compensated by pre-generated dataset.
- **Iterations (10):** Common cycle = reasonable checkpoint interval.
- **Episodes (100):** ~10k samples total per iteration (100 games × ~30-35 moves × 8 augmentation variants).
- **Learning rate (0.005):** Conservative; can decrease if loss diverges.
- **Data augmentation:** Reflections + rotations critical for 14×14 board symmetries.

---

## Network Architecture

**File:** `alphazero/games/blokus.py` → `BlokusNet` class

```python
class BlokusNet(PolicyValueNetwork):
    # Simple baseline layers:
    # - Input: 14×14 flattened board state (196 features)
    # - Policy head: linear layer → softmax
    # - Value head: linear layer → tanh
    # - Action space: 14×14×orientations + 1 (pass)

    # Placeholder design—can extend to:
    # - Conv layers (piece/fragment detection)
    # - Residual blocks (deeper learning)
    # - Attention mechanisms (game-tree planning)
```

**Why simple?**

- Fast iteration on architecture improvements
- Baseline to measure gains from more complex models
- CPU training compatible

---

## Training Timeline

### Estimated Duration (CPU, macOS arm64)

| Phase                     | Estimate        | Notes                      |
| ------------------------- | --------------- | -------------------------- |
| **Dataset Gen (5k+5k)**   | 4-5 hours       | Parallel heuristic scoring |
| **10 Iterations**         |                 |                            |
| - Per iteration self-play | 1-2 hrs         | 100 games × 25 MCTS sims   |
| - Per iteration optim     | 15-30 min       | 5 epochs, 64 batch size    |
| - Per iteration eval      | 5-10 min        | 10 eval games              |
| **Total per iteration**   | 2-3 hours       |                            |
| **Total training**        | **20-30 hours** |                            |
| **Full pipeline**         | **24-36 hours** | Including dataset gen      |

**Recommendation:** Run overnight or in multiple sessions.

---

## Launch Instructions

### Quick Start (All-in-One)

```bash
cd /Users/sahithbodla/Documents/alphazero
bash scripts/train_blokus.sh
```

**This script:**

1. Checks dataset completion
2. Merges 5k+5k games if needed
3. Estimates time
4. Prompts user before training
5. Runs full training loop

### Manual Multi-Step

```bash
# Step 1: Generate large datasets (if not done)
source .venv/bin/activate
PYTHONPATH=. python scripts/generate_blokus_games.py \
    --games 5000 --policy random --out outputs/blokus_games_random_5k.jsonl &
PYTHONPATH=. python scripts/generate_blokus_games.py \
    --games 5000 --policy heuristic --epsilon 0.05 --out outputs/blokus_games_heuristic_5k.jsonl &

# Step 2: Merge datasets
PYTHONPATH=. python scripts/merge_games.py \
    --input outputs/blokus_games_random_5k.jsonl outputs/blokus_games_heuristic_5k.jsonl \
    --output outputs/blokus_games_10k_merged.jsonl

# Step 3: Start training
PYTHONPATH=. python alphazero/trainer.py \
    --game "blokus" \
    --experiment-name "alphazero-blokus-v1" \
    --config "configs/blokus.json"
```

### Time Estimation Only

```bash
source .venv/bin/activate
PYTHONPATH=. python -B alphazero/trainer.py --game blokus --config configs/blokus.json -x
```

---

## Dataset Files

| File                                       | Size   | Games  | Status             |
| ------------------------------------------ | ------ | ------ | ------------------ |
| `outputs/blokus_games_random_500.jsonl`    | 3.7 MB | 500    | ✓ Complete         |
| `outputs/blokus_games_heuristic_500.jsonl` | 3.6 MB | 500    | ✓ Complete         |
| `outputs/blokus_games_random_5k.jsonl`     | ~37 MB | 5,000  | ⏳ In progress     |
| `outputs/blokus_games_heuristic_5k.jsonl`  | ~36 MB | 5,000  | ⏳ In progress     |
| `outputs/blokus_games_10k_merged.jsonl`    | ~73 MB | 10,000 | ⏳ Ready after gen |

---

## Expected Outputs

After training completes, you'll find:

```
models/
├── alphazero-blokus-v1.pt          # Final trained model
├── alphazero-blokus-v1/
│   ├── config.json                 # Training configuration
│   ├── loss.json                   # Epoch losses (pi + v)
│   ├── eval.json                   # Evaluation results
│   └── checkpoints/
│       ├── alphazero-blokus-v1-chkpt-1.pt
│       ├── alphazero-blokus-v1-chkpt-2.pt
│       └── ... (up to 10 checkpoints)

runs/
├── blokus_training_YYYYMMDD_HHMMSS.log  # Training log
```

### Pretrained v1 checkpoints

The trained `alphazero-blokus-v1` weights (final model + 10 checkpoints,
~140 MB) aren't in git. Download them from the
[`blokus-v1-checkpoints` release](https://github.com/bodlasahith/ascendance/releases/tag/blokus-v1-checkpoints)
and unzip from the repo root:

```bash
gh release download blokus-v1-checkpoints -R bodlasahith/ascendance && unzip alphazero-blokus-v1.zip
```

---

## Next Steps After Training

1. **Testing:**

   ```bash
   python alphazero/game_cli.py --blokus --net alphazero-blokus-v1 --mcts 20
   ```

   Play vs trained agent with 20 MCTS simulations.

2. **Evaluation:**

   ```bash
   python alphazero/contests.py --player1 alphazero-blokus-v1 --player2 random --games 50
   ```

   Tournament against random baseline.

3. **Iteration Improvement:**
   - If loss diverges: reduce learning_rate → 0.002
   - If convergence too slow: increase simulations → 50 (slower but better quality)
   - If overfitting: increase data_augmentation or episodes

4. **Dataset Scaling:**
   - For stronger models: extend to 50k games
   - Add human game database (if available) for transfer learning

---

## Troubleshooting

### Issue: Training hangs after "Starting epoch..."

**Solution:** Check CPU usage; Blokus MCTS is computationally intensive. Reduce `simulations` to 15 or `batch_size` to 32.

### Issue: Loss grows or diverges

**Solution:** Reduce `learning_rate` from 0.005 → 0.002. Increase `epochs` from 5 → 10 for more optimization.

### Issue: Out of memory

**Solution:** Reduce `batch_size` from 64 → 32. Reduce `episodes` from 100 → 50.

### Issue: CUDA/device errors

**Solution:** Ensure `device: "cpu"` in config (already set). Mac GPU support isn't stable; CPU is faster for this workload anyway.

---

## Research Extensions

Once baseline training works:

1. **Concept Probing:** Extract Blokus strategic concepts (e.g., "corner_control", "piece_diversity") using linear probes on learned representations.

2. **Opponent Styles:** Train separate models with different heuristic policies; compare learned strategies.

3. **Curriculum Learning:** Start with 8×8 board, then scale to 14×14 for transfer.

4. **Multi-agent:** Extend to 3-4 player Blokus variant.

---

## Status Summary

✅ **Complete:**

- Board logic (rules, legality, scoring)
- Piece orientations (rotation + reflection + deduplication)
- Dataset generator (random + heuristic policies, epsilon-greedy)
- Preview datasets (1,000 games)
- Training config
- Network architecture

⏳ **In Progress:**

- Large dataset generation (10,000 games, ~4-5 hrs)

🚀 **Ready to Launch:**

- Training pipeline (awaiting dataset completion)

---

## Commands Reference

```bash
# Activate environment
source .venv/bin/activate

# Generate datasets
PYTHONPATH=. python scripts/generate_blokus_games.py --games 5000 --policy heuristic --epsilon 0.05 --out outputs/blokus_games_heuristic_5k.jsonl

# Merge datasets
PYTHONPATH=. python scripts/merge_games.py --input outputs/blokus_games_random_5k.jsonl outputs/blokus_games_heuristic_5k.jsonl --output outputs/blokus_games_10k_merged.jsonl

# Train
PYTHONPATH=. python alphazero/trainer.py --game blokus --experiment-name alphazero-blokus-v1 --config configs/blokus.json

# One-liner: Full pipeline
bash scripts/train_blokus.sh
```

---

## Questions / Contact

For issues:

1. Check `runs/blokus_training_*.log` for detailed error messages
2. Verify `configs/blokus.json` is valid JSON
3. Ensure `.venv/bin/activate` is sourced before any commands

Good luck training! 🎮🤖
