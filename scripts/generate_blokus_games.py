import argparse
import json
from pathlib import Path
import numpy as np

from alphazero.games.blokus import BlokusBoard, BlokusConfig
from alphazero.players import RandomPlayer


def _score_move(board: BlokusBoard, move: tuple[int, int, int, int], player: int) -> float:
    piece_id, orientation_id, _, _ = move
    size = board.piece_sizes[piece_id]
    corners = board.orientation_corner_counts[piece_id][orientation_id]
    remaining = len(board.remaining_pieces[player])

    if remaining > 10:
        return size * 2.0 + corners
    score = size + corners * 2.0
    if size == 1:
        score += 1.5
    return score


def _select_move(board: BlokusBoard, rng: np.random.Generator, policy: str, epsilon: float) -> tuple:
    moves = board.get_moves()
    if policy == "random" or len(moves) == 1:
        return moves[rng.integers(len(moves))]

    if rng.random() < epsilon:
        return moves[rng.integers(len(moves))]

    player = board.player
    best_move = moves[0]
    best_score = float("-inf")
    for move in moves:
        if move == board.pass_move:
            continue
        score = _score_move(board, move, player)
        if score > best_score:
            best_score = score
            best_move = move
    return best_move


def play_game(board: BlokusBoard, rng: np.random.Generator, policy: str, epsilon: float) -> dict:
    players = {1: RandomPlayer(), -1: RandomPlayer()}
    moves = []

    while not board.is_game_over():
        player = board.player
        if policy == "random":
            move, _, _, _ = players[player].get_move(board)
        else:
            move = _select_move(board, rng, policy, epsilon)
        if move == board.pass_move:
            move_record = None
        else:
            move_record = list(move)

        moves.append({
            "player": player,
            "move": move_record,
            "grid": board.grid.tolist(),
            "remaining_pieces": {
                "1": sorted(board.remaining_pieces[1]),
                "-1": sorted(board.remaining_pieces[-1]),
            },
        })

        board.play_move(move)

    scores = board.get_final_scores()
    return {
        "moves": moves,
        "scores": {"1": scores[1], "-1": scores[-1]},
        "winner": board.get_winner(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Blokus self-play games.")
    parser.add_argument("--games", type=int, default=10, help="Number of games to generate.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--out", type=str, default="outputs/blokus_games.jsonl", help="Output JSONL path.")
    parser.add_argument("--board-size", type=int, default=14, help="Board size (default 14).")
    parser.add_argument(
        "--policy",
        type=str,
        choices=["random", "heuristic"],
        default="random",
        help="Move selection policy to use.",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.05,
        help="Exploration rate for heuristic policy.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    np.random.seed(args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    config = BlokusConfig(board_size=args.board_size)

    with out_path.open("w") as f:
        for _ in range(args.games):
            board = BlokusBoard(config=config)
            game = play_game(board, rng, args.policy, args.epsilon)
            f.write(json.dumps(game))
            f.write("\n")


if __name__ == "__main__":
    main()
