# AlphaZero Concept Amplification - Research Progress Summary

## Project Overview

This project extends the AlphaZero implementation with concept amplification experiments designed to:

1. Extract novel human-interpretable concept vectors from trained AI models
2. Test whether these concepts causally influence model decisions via inference-time activation patching
3. Discover new strategic concepts that AlphaZero learns but are alien to traditional chess thinking

## Recent Work & Changes

### Core Implementation Changes

1. **Visualization Module** (`alphazero/visualization.py`)
   - Added matplotlib non-interactive backend (Agg) to fix macOS GUI issues in headless runs
   - Ensures plotting works reliably without display server

2. **Game Registry Updates** (`alphazero/games/registers.py`)
   - Added support for Blokus and Blokus Classic games
   - Integrated new game boards, networks, and configurations
   - Extended data augmentation strategies for Blokus games

3. **MCTS Prior Integration** (`alphazero/mcts.py`)
   - Added support for game-specific prior probabilities
   - Blends learned policy with domain priors during tree expansion
   - Enables evaluation of prior importance vs. learned heuristics

4. **HuggingFace Hub Integration** (`alphazero/utils.py`)
   - Deferred loading of HF Hub imports to avoid circular dependencies
   - Enables more flexible model distribution and management

5. **Amplification Pipeline** (`amplification_pipeline.py`)
   - Enhanced with evaluation dataset support
   - Added concept evaluation on standard test suites (STS dataset)
   - Now computes both activation-level impacts and strategic effectiveness

6. **Amplification Core** (`src/amplification/amplify.py`)
   - Extended evaluation framework for concept vector validation
   - Supports accuracy measurement on strategic test suites
   - Computes normalized improvement metrics across alpha values

### New Untracked Components

- **Blokus Game Implementation** (`alphazero/games/blokus.py`)
  - Full implementation of Blokus game rules
  - Integration with AlphaZero training pipeline
  - Support for both standard and classic Blokus variants

- **Blokus Training Infrastructure**
  - Heuristic-based game generation for bootstrapping
  - Pre-trained Blokus models (`models/alphazero-blokus-v1/`)
  - Dataset generation scripts in `scripts/`

- **Research Data & Analysis**
  - STS concept evaluation dataset (`data/STS_concept_eval.jsonl`)
  - Blokus game collections for training and evaluation
  - Pentobi as an external reference engine (planned; not vendored)

## Concept Vector Discovery & Amplification

### Discovered Concepts for pos_2812

Position 2812 is an Othello endgame position with two key concept types:

**BasicVector (layer=bn2)**

- Path: `runs/novel/BasicVector/pos_2812/layer=bn2/concept_vector.npy`
- Represents fundamental strategic concept learned by AlphaZero
- Shows measurable influence on move selection

**Teachable (layer=bn2)**

- Path: `runs/novel/Teachable/pos_2812/layer=bn2/concept_vector.npy`
- Represents human-teachable/interpretable concept
- Potential pedagogical value for understanding AI strategy

### Amplification Framework

The amplification experiment tests whether concept vectors causally influence decisions via:

- **Activation Patching**: Modifies layer activations at inference time
- **Formula**: z' = (1-α)z + α·β·(||z||/||v||)·v
  - α: amplification strength (controlled variable)
  - β: scaling factor (0.01 default)
  - z: original activations
  - v: concept vector

- **Metrics Tracked**:
  - Move change rate: % of positions where best move changes
  - Value shift: Change in position value estimates
  - Decision causality: Evidence that concept actually drives moves

## Configuration for pos_2812 Experiment

Created `configs/amplify_pos2812.yaml` with:

- Model: AlphaZero Othello-8 (trained model)
- Positions: 100 sampled from self-play games
- Concepts: pos_2812_basic_vector, pos_2812_teachable
- Alpha range: [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.5]
- Evaluation: STS strategic test suite (100 positions)
- Simulations per position: 200 Monte Carlo simulations

## File Organization

### Concept Vectors

```
runs/novel/
├── BasicVector/pos_2812/layer=bn2/concept_vector.npy
└── Teachable/pos_2812/layer=bn2/concept_vector.npy
```

### Position Data

```
runs/novel/BasicVector/pos_2812/
├── position.json         (Othello board state)
├── results.json          (Analysis metadata)
└── spine_tree.png        (Visualization of decision tree)
```

### Evaluation Dataset

```
data/STS_concept_eval.jsonl - Strategic Test Suite
- ~100 carefully curated Othello positions
- Known correct move sequences
- Covers diverse strategic themes
```

## Next Steps

1. **Run Amplification Experiment** (IN PROGRESS)
   - Execute: `python amplification_pipeline.py --config configs/amplify_pos2812.yaml`
   - Expected runtime: ~2-4 hours (200 sims × 100 positions × 2 concepts × 8 alpha values)
   - Output: Results with move change rates, value shifts, strategic accuracy improvements

2. **Plotting & Visualization**
   - Generate alpha-sweep curves for both concepts
   - Create comparative analysis between BasicVector and Teachable concepts
   - Visualize impact on strategic decision-making

3. **Results Logging**
   - Save detailed results to `runs/{experiment_name}/{timestamp}/`
   - Generate analysis report with statistical significance tests
   - Create comparison tables

4. **Git Commit**
   - Track all experiment configurations
   - Document reproducible research methodology
   - Archive results for future reference

## Technical Notes

### Environment

- Python 3.10
- PyTorch with CUDA support (for GPU acceleration if available)
- Virtual environment: `.venv/`

### Model Architecture

- ResNet-based policy-value network
- 20 ResNet blocks + 256 hidden channels
- Batch normalization at bn2 layer (chosen for concept extraction)

### MCTS Configuration

- 200 simulations per position (tuned for speedaccuracy tradeoff)
- Temperature=0 (greedy move selection)
- Evaluates positions from trained model without amplification for baseline

## Known Issues & Workarounds

1. **PyTorch Loading Slower on macOS**: Use unbuffered Python output (`python -u`)
2. **Matplotlib GUI Issues**: Using Agg backend (non-interactive)
3. **File I/O Performance**: Concept experiments are I/O bound; batch processing recommended

## References

- **Concept Discovery Paper**: "Bridging the Human–AI Knowledge Gap: Concept Discovery and Transfer in AlphaZero"
- **Strategic Test Suite**: STS dataset developed from spine concept evaluation
- **Blokus Integration**: Support for extending concept discovery to combinatorial game theory
