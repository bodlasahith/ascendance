## Plan: Blokus Self-Play Dataset (Draft)

You want a 2-player 14x14 Blokus variant with rotation and reflection piece orientations, using dynamic legal-move enumeration and a first milestone that adds the game logic plus a self-play dataset generator (no training yet). The existing AlphaZero framework expects a `Board` subclass plus registration in [alphazero/games/registers.py](alphazero/games/registers.py), and MCTS/self-play relies on `Board.get_moves()` and `Board.play_move()` as shown in [alphazero/base.py](alphazero/base.py), [alphazero/mcts.py](alphazero/mcts.py), and [alphazero/trainer.py](alphazero/trainer.py). The plan below adds a Blokus board implementation, integrates it into the registries, and introduces a script to generate complete games and store them for later concept discovery. It also defines a clear move encoding and scoring consistent with your rules.

**Steps**
1. Define a new `BlokusConfig` and `BlokusBoard` in a new file [alphazero/games/blokus.py](alphazero/games/blokus.py), implementing the required `Board` interface from [alphazero/base.py](alphazero/base.py) and codifying rules: 14x14 grid, two start squares (1-indexed inputs mapped to 0-indexed internal coordinates), corner-only adjacency to same-color pieces, no edge contact, no overlap, and pass only when no legal moves. Use your [pieces.json](pieces.json) as the source of piece shapes and generate all rotation and reflection variants.
2. Establish a move representation for internal logic: `move = (piece_id, rotation_id, row, col)` plus a `pass_move` sentinel. Add helper methods in `BlokusBoard` to generate legal placements and to place/remove pieces. This keeps dynamic legal move lists while still allowing a stable action space via `get_action_size()` if you later attach a policy network.
3. Register the new game in [alphazero/games/registers.py](alphazero/games/registers.py) by adding `blokus` entries in `GAMES_SET`, `CONFIGS_REGISTER`, `BOARDS_REGISTER`, and `MOVE_FORMATS_REGISTER`. For now, use a placeholder move format (for example, `MoveFormat.ROW_COL`) unless you want to extend `MoveFormat` and `HumanPlayer` to parse the full placement tuple.
4. Implement scoring and end-game logic inside `BlokusBoard.get_score()`, `BlokusBoard.is_game_over()`, and `BlokusBoard.get_winner()` based on remaining pieces, plus the +15 and +5 bonuses for full depletion and final single-square usage. Track each player’s remaining pieces and last move to compute the bonus consistently.
5. Add a self-play dataset generator script (for example, [scripts/generate_blokus_games.py](scripts/generate_blokus_games.py)) that runs many games using `RandomPlayer` and/or a simple greedy heuristic (optional) to get complete trajectories. Persist each game as a JSONL or NPZ file with per-move state, move tuple, current player, and final scores so it can later feed concept discovery pipelines.
6. Add lightweight tests to validate placement legality, adjacency rules, scoring, and end-game termination (for example, [tests/test_blokus_rules.py](tests/test_blokus_rules.py)), mirroring the patterns in existing tests. Focus on corner-touch enforcement, edge-touch rejection, and the pass/game-over conditions.

**Verification**
- Run the dataset generator for a small number of games and confirm it completes without illegal placements or infinite loops.
- Run unit tests for rules and scoring once added (or `alphazero --test` if you wire them into the existing test suite).
- Manually validate a couple of boards by printing or rendering to confirm placements and start squares.

**Decisions**
- Variant: 2-player 14x14 with rotation and reflection piece orientations.
- Action encoding: dynamic legal moves returned as `(piece_id, rotation_id, row, col)` tuples, with a pass sentinel used only when no legal moves exist.
- Scope: implement Blokus game + self-play dataset generator only; training and concept discovery are deferred.
