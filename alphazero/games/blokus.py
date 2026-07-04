from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from alphazero.base import Action, Board, PolicyValueNetwork, Config


PIECES_PATH_DEFAULT = Path(__file__).resolve().parents[2] / "pieces.json"


def _load_piece_arrays(pieces_path: Path) -> dict[int, np.ndarray]:
    with open(pieces_path, "r") as f:
        raw = json.load(f)
    pieces = {}
    for key, grid in raw.items():
        piece_id = int(key.split("_")[-1])
        pieces[piece_id] = np.array(grid, dtype=int)
    return pieces


def _normalize_cells(cells: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    return tuple(sorted((r - min_r, c - min_c) for r, c in cells))


def _array_to_cells(arr: np.ndarray) -> list[tuple[int, int]]:
    rows, cols = np.where(arr == 1)
    return list(zip(rows.tolist(), cols.tolist()))


def _count_shape_corners(cells: list[tuple[int, int]]) -> int:
    cell_set = set(cells)
    corners = 0
    for r, c in cell_set:
        if (r + 1, c) not in cell_set and (r, c + 1) not in cell_set:
            corners += 1
        if (r + 1, c) not in cell_set and (r, c - 1) not in cell_set:
            corners += 1
        if (r - 1, c) not in cell_set and (r, c + 1) not in cell_set:
            corners += 1
        if (r - 1, c) not in cell_set and (r, c - 1) not in cell_set:
            corners += 1
    return corners


def _orientations_for_piece(arr: np.ndarray) -> list[dict]:
    orientations = []
    seen = set()

    for base in (arr, np.fliplr(arr)):
        for k in range(4):
            rotated = np.rot90(base, k=k)
            cells = _array_to_cells(rotated)
            if not cells:
                continue
            normalized = _normalize_cells(cells)
            if normalized in seen:
                continue
            seen.add(normalized)
            height = max(r for r, _ in normalized) + 1
            width = max(c for _, c in normalized) + 1
            corners = _count_shape_corners(list(normalized))
            orientations.append({
                "cells": list(normalized),
                "height": height,
                "width": width,
                "corners": corners,
            })

    return orientations


def _load_piece_orientations(pieces_path: Path) -> tuple[dict[int, list[dict]], dict[int, int]]:
    pieces = _load_piece_arrays(pieces_path)
    orientations = {}
    sizes = {}
    for piece_id, arr in pieces.items():
        orientations[piece_id] = _orientations_for_piece(arr)
        sizes[piece_id] = int(np.sum(arr))
    return orientations, sizes


def _build_orientation_offsets(orientations: dict[int, list[dict]]) -> tuple[dict[int, int], int]:
    offsets = {}
    total = 0
    for piece_id in sorted(orientations.keys()):
        offsets[piece_id] = total
        total += len(orientations[piece_id])
    return offsets, total


@dataclass
class BlokusConfig(Config):
    """Configuration for Blokus self-play data generation."""
    game: str = "blokus"
    board_size: int = 14
    simulations: int = 100
    compute_time: float = None
    dirichlet_alpha: float = 0.03
    dirichlet_epsilon: float = 0.25
    temp_scheduler_type: str = "linear"
    temp_max_step: int = 20
    temp_min_step: int = 25
    iterations: int = 1
    episodes: int = 10
    epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.01
    data_augmentation: bool = False
    device: str = "cpu"
    eval_opponent: str = "mcts"
    eval_episodes: int = 10
    do_eval: bool = False
    save: bool = True
    push: bool = False
    save_checkpoints: bool = False
    push_checkpoints: bool = False


class BlokusBoard(Board):
    """
    Class representing a 2-player Blokus board.
    The board is represented by a 2D numpy array of size n x n stored in self.grid.
    The cells of the grid are filled with:
        * 1 if there is a player 1 piece
        * -1 if there is a player -1 piece
        * 0 if the cell is empty
    """

    CONFIG = BlokusConfig
    COLORS = {-1: "cornflowerblue", 0: "whitesmoke", 1: "orange"}
    TEXT_COLOR = "black"

    def __init__(
            self,
            n: int = None,
            grid: np.ndarray = None,
            player: int = 1,
            display_dir: str = None,
            display_mode: str = None,
            config: Config = None,
            pieces_path: Path = None,
        ):
        super().__init__(display_dir=display_dir, display_mode=display_mode)

        self.game = "blokus"
        self.pieces_path = Path(pieces_path) if pieces_path is not None else PIECES_PATH_DEFAULT
        self.orientations, self.piece_sizes = _load_piece_orientations(self.pieces_path)
        self.orientation_offsets, self.total_orientations = _build_orientation_offsets(self.orientations)
        self.orientation_corner_counts = {
            piece_id: [o["corners"] for o in orientation_list]
            for piece_id, orientation_list in self.orientations.items()
        }

        if config is not None:
            self.__init_from_config(config)
        else:
            self.n = n if n is not None else 14
            self.grid = grid if grid is not None else np.zeros((self.n, self.n))
            self.player = player
            self.pass_move = ("pass",)
            self.max_moves = 2 * len(self.orientations)
            self.prior_blend = 0.5
            self._init_player_state()

        self.start_positions = {
            1: (9, 4),
            -1: (4, 9),
        }

    def __init_from_config(self, config: Config) -> None:
        self.n = config.board_size
        self.prior_blend = getattr(config, "prior_blend", 0.5)
        self.reset()

    def _init_player_state(self) -> None:
        piece_ids = sorted(self.orientations.keys())
        self.remaining_pieces = {1: set(piece_ids), -1: set(piece_ids)}
        self.last_move_piece_size = {1: None, -1: None}

    def reset(self) -> None:
        self.grid = np.zeros((self.n, self.n))
        self.player = 1
        self.pass_move = ("pass",)
        self.max_moves = 2 * len(self.orientations)
        self._init_player_state()

    def clone(self) -> "BlokusBoard":
        board = BlokusBoard(
            n=self.n,
            grid=self.grid.copy(),
            player=self.player,
            display_dir=self.display_dir,
            pieces_path=self.pieces_path,
        )
        board.remaining_pieces = {
            1: set(self.remaining_pieces[1]),
            -1: set(self.remaining_pieces[-1]),
        }
        board.last_move_piece_size = dict(self.last_move_piece_size)
        board.start_positions = dict(self.start_positions)
        board.orientation_corner_counts = {
            piece_id: list(corners)
            for piece_id, corners in self.orientation_corner_counts.items()
        }
        return board

    def get_board_shape(self) -> tuple[int, int]:
        return self.grid.shape

    def get_n_cells(self) -> int:
        return int(np.prod(self.get_board_shape()))

    def get_action_size(self) -> int:
        return self.n * self.n * self.total_orientations + 1

    def _is_first_move(self, player: int) -> bool:
        return len(self.remaining_pieces[player]) == len(self.orientations)

    def _in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.n and 0 <= col < self.n

    def _placement_cells(self, orientation: dict, row: int, col: int) -> list[tuple[int, int]]:
        return [(row + dr, col + dc) for dr, dc in orientation["cells"]]

    def _covers_start(self, cells: list[tuple[int, int]], player: int) -> bool:
        return self.start_positions[player] in cells

    def _has_edge_contact(self, cells: set[tuple[int, int]], player: int) -> bool:
        for r, c in cells:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not self._in_bounds(nr, nc):
                    continue
                if (nr, nc) in cells:
                    continue
                if self.grid[nr][nc] == player:
                    return True
        return False

    def _has_corner_contact(self, cells: set[tuple[int, int]], player: int) -> bool:
        for r, c in cells:
            for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                nr, nc = r + dr, c + dc
                if not self._in_bounds(nr, nc):
                    continue
                if (nr, nc) in cells:
                    continue
                if self.grid[nr][nc] == player:
                    return True
        return False

    def _is_placement_legal(self, piece_id: int, orientation_id: int, row: int, col: int, player: int) -> bool:
        if piece_id not in self.remaining_pieces[player]:
            return False

        orientation = self.orientations[piece_id][orientation_id]
        if row + orientation["height"] > self.n or col + orientation["width"] > self.n:
            return False

        cells = self._placement_cells(orientation, row, col)
        for r, c in cells:
            if not self._in_bounds(r, c) or self.grid[r][c] != 0:
                return False

        cells_set = set(cells)
        if self._has_edge_contact(cells_set, player):
            return False

        if self._is_first_move(player):
            return self._covers_start(cells, player)

        return self._has_corner_contact(cells_set, player)

    def is_legal_move(self, move: Action, player: int = None) -> bool:
        player = self.player if player is None else player
        if move == self.pass_move:
            return len(self.get_moves(player=player, include_pass=False)) == 0
        if not isinstance(move, tuple) or len(move) != 4:
            return False
        piece_id, orientation_id, row, col = move
        if piece_id not in self.orientations:
            return False
        if not 0 <= orientation_id < len(self.orientations[piece_id]):
            return False
        if not 0 <= row < self.n or not 0 <= col < self.n:
            return False
        return self._is_placement_legal(piece_id, orientation_id, row, col, player)

    def get_moves(self, player: int = None, include_pass: bool = True) -> list[Action]:
        player = self.player if player is None else player
        moves = []
        for piece_id in sorted(self.remaining_pieces[player]):
            for orientation_id, orientation in enumerate(self.orientations[piece_id]):
                max_row = self.n - orientation["height"]
                max_col = self.n - orientation["width"]
                for row in range(max_row + 1):
                    for col in range(max_col + 1):
                        if self._is_placement_legal(piece_id, orientation_id, row, col, player):
                            moves.append((piece_id, orientation_id, row, col))

        if include_pass and len(moves) == 0:
            moves.append(self.pass_move)
        return moves

    def get_random_move(self, player: int = None) -> Action:
        moves = self.get_moves(player=player)
        return moves[np.random.choice(len(moves))]

    def play_move(self, move: Action) -> None:
        if not self.is_legal_move(move):
            raise ValueError(f"Illegal move {move} for player {self.player}")

        if move == self.pass_move:
            self.player = -self.player
            return

        piece_id, orientation_id, row, col = move
        orientation = self.orientations[piece_id][orientation_id]
        cells = self._placement_cells(orientation, row, col)
        for r, c in cells:
            self.grid[r][c] = self.player

        self.remaining_pieces[self.player].remove(piece_id)
        self.last_move_piece_size[self.player] = self.piece_sizes[piece_id]
        self.player = -self.player

    def _compute_player_score(self, player: int) -> int:
        remaining_cells = sum(self.piece_sizes[piece_id] for piece_id in self.remaining_pieces[player])
        score = -remaining_cells
        if remaining_cells == 0:
            score += 15
            if self.last_move_piece_size[player] == 1:
                score += 5
        return score

    def get_score(self) -> int:
        return self._compute_player_score(self.player)

    def get_final_scores(self) -> dict[int, int]:
        return {1: self._compute_player_score(1), -1: self._compute_player_score(-1)}

    def is_game_over(self) -> bool:
        p1_moves = self.get_moves(player=1, include_pass=False)
        p2_moves = self.get_moves(player=-1, include_pass=False)
        return len(p1_moves) == 0 and len(p2_moves) == 0

    def get_winner(self) -> int:
        if not self.is_game_over():
            raise ValueError("Game is not over yet...")
        scores = self.get_final_scores()
        if scores[1] > scores[-1]:
            return 1
        if scores[1] < scores[-1]:
            return -1
        return 0

    def human_display(self, show_indexes: bool = True, infos: dict[dict] = None, filename: str = None) -> None:
        fig, ax = plt.subplots(1, figsize=(7, 7))
        fig.set_size_inches(7, 7)
        ax.set_xlim(0, self.n)
        ax.set_ylim(0, self.n)
        ax.add_patch(patches.Rectangle((0, 0), self.n, self.n, color=BlokusBoard.COLORS[0]))

        for row in range(self.n):
            for col in range(self.n):
                val = self.grid[row][col]
                if val != 0:
                    ax.add_patch(patches.Rectangle(
                        (col, self.n - row - 1),
                        1,
                        1,
                        color=BlokusBoard.COLORS[val],
                        zorder=1,
                    ))

        if show_indexes:
            for row in range(self.n):
                ax.text(0.2, self.n - row - 0.2, s=f"{row}", fontsize=6, color=BlokusBoard.TEXT_COLOR)
            for col in range(self.n):
                ax.text(col + 0.2, 0.2, s=f"{col}", fontsize=6, color=BlokusBoard.TEXT_COLOR)

        plt.grid(True, color="gray", linewidth=0.5)
        plt.axis("off")
        if filename:
            fig.savefig(filename, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)

    def pixel_display(self, show_indexes: bool = True, filename: str = None) -> None:
        self.human_display(show_indexes=show_indexes, filename=filename)


class BlokusNet(PolicyValueNetwork):
    """Simple baseline network for Blokus. Intended as a placeholder."""

    CONFIG = BlokusConfig

    def __init__(self, config: Config = None, device: str = None):
        super().__init__()
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        self._torch = torch
        self._nn = nn
        self._F = F
        if config is not None:
            self.__init_from_config(config, device=device)
        else:
            self.n = 14
            self.device = self.get_torch_device(device if device is not None else "cpu")
            self.orientations, _ = _load_piece_orientations(PIECES_PATH_DEFAULT)
            self.orientation_offsets, self.total_orientations = _build_orientation_offsets(self.orientations)
            self.action_size = self.n * self.n * self.total_orientations + 1
            self._init_layers()

    def _init_layers(self) -> None:
        in_features = self.n * self.n
        self.policy_head = self._nn.Linear(in_features, self.action_size)
        self.value_head = self._nn.Linear(in_features, 1)

    def __init_from_config(self, config: Config, device: str = None) -> None:
        self.n = config.board_size
        device_str = device if device is not None else config.device
        self.device = self.get_torch_device(device_str)
        self.orientations, _ = _load_piece_orientations(PIECES_PATH_DEFAULT)
        self.orientation_offsets, self.total_orientations = _build_orientation_offsets(self.orientations)
        self.action_size = self.n * self.n * self.total_orientations + 1
        self._init_layers()
        self.to(self.device)

    def forward(self, input):
        torch = self._torch
        F = self._F
        if input.dim() == 2:
            input = input.unsqueeze(0)
        x = input.view(input.size(0), -1)
        logits = self.policy_head(x)
        value = torch.tanh(self.value_head(x))
        log_probs = F.log_softmax(logits, dim=1)
        return log_probs, value.squeeze(-1)

    def clone(self) -> "BlokusNet":
        """Return a copy without deep-copying module references."""
        config = BlokusConfig(board_size=self.n, device=str(self.device))
        cloned = BlokusNet(config=config, device=str(self.device))
        cloned.load_state_dict(self.state_dict())
        return cloned

    def _move_to_index(self, move: Action) -> int:
        if move == ("pass",):
            return self.action_size - 1
        piece_id, orientation_id, row, col = move
        orientation_global = self.orientation_offsets[piece_id] + orientation_id
        return ((orientation_global * self.n) + row) * self.n + col

    def get_normalized_probs(self, probs: np.ndarray, legal_moves: list[Action]) -> dict[Action, float]:
        if legal_moves == [("pass",)]:
            return {("pass",): 1.0}
        raw = np.array([probs[self._move_to_index(move)] for move in legal_moves], dtype=float)
        raw = np.maximum(raw, 0)
        total = np.sum(raw)
        if total <= 0:
            return {move: 1.0 / len(legal_moves) for move in legal_moves}
        return {move: float(val / total) for move, val in zip(legal_moves, raw)}

    def to_neural_output(self, move_probs: dict[Action, float]) -> np.ndarray:
        out = np.zeros(self.action_size, dtype=float)
        for move, prob in move_probs.items():
            out[self._move_to_index(move)] = prob
        return out

    def reflect_neural_output(self, neural_output: np.ndarray, axis: int) -> np.ndarray:
        """
        Reflect the policy output (action probabilities) along the given axis.
        axis=0: vertical reflection (flip rows)
        axis=1: horizontal reflection (flip columns)
        """
        reflected = np.zeros_like(neural_output)
        
        # Iterate through all possible moves and map to reflected positions
        for piece_id in range(len(self.orientations)):
            for orientation_id in range(len(self.orientations[piece_id])):
                for row in range(self.n):
                    for col in range(self.n):
                        src_idx = self._move_to_index((piece_id, orientation_id, row, col))
                        
                        # Reflect coordinates
                        if axis == 0:  # vertical reflection
                            new_row = self.n - 1 - row
                            new_col = col
                        else:  # axis == 1, horizontal reflection
                            new_row = row
                            new_col = self.n - 1 - col
                        
                        dst_idx = self._move_to_index((piece_id, orientation_id, new_row, new_col))
                        reflected[dst_idx] = neural_output[src_idx]
        
        # Pass move stays at the end
        reflected[-1] = neural_output[-1]
        return reflected

    def rotate_neural_output(self, neural_output: np.ndarray, angle: int) -> np.ndarray:
        """
        Rotate the policy output (action probabilities) by the given angle (90, 180, or 270 degrees).
        """
        rotated = np.zeros_like(neural_output)
        
        # Number of 90-degree rotations
        num_rotations = angle // 90
        
        # Iterate through all possible moves and map to rotated positions
        for piece_id in range(len(self.orientations)):
            for orientation_id in range(len(self.orientations[piece_id])):
                for row in range(self.n):
                    for col in range(self.n):
                        src_idx = self._move_to_index((piece_id, orientation_id, row, col))
                        
                        # Apply rotation num_rotations times
                        new_row, new_col = row, col
                        for _ in range(num_rotations):
                            # 90-degree clockwise rotation: (r, c) -> (c, n-1-r)
                            new_row, new_col = new_col, self.n - 1 - new_row
                        
                        dst_idx = self._move_to_index((piece_id, orientation_id, new_row, new_col))
                        rotated[dst_idx] = neural_output[src_idx]
        
        # Pass move stays at the end
        rotated[-1] = neural_output[-1]
        return rotated


@dataclass
class BlokusClassicConfig(Config):
    """Configuration for 4-player Classic Blokus with Pentobi heuristics."""
    game: str = "blokus_classic"
    board_size: int = 20
    num_players: int = 4
    prior_blend: float = 0.5
    simulations: int = 100
    compute_time: float = None
    dirichlet_alpha: float = 0.03
    dirichlet_epsilon: float = 0.25
    temp_scheduler_type: str = "linear"
    temp_max_step: int = 20
    temp_min_step: int = 25
    iterations: int = 1
    episodes: int = 10
    epochs: int = 1
    batch_size: int = 64
    learning_rate: float = 0.005
    data_augmentation: bool = False
    device: str = "cpu"
    eval_opponent: str = "mcts"
    eval_episodes: int = 10
    do_eval: bool = False
    save: bool = True
    push: bool = False
    save_checkpoints: bool = False
    push_checkpoints: bool = False


class BlokusClassicBoard(BlokusBoard):
    """
    4-player Classic Blokus on 20x20 board.
    Players: 1 (Red), -1 (Blue), 2 (Yellow), -2 (Green)
    Start positions: 1:(4,4)  -1:(4,15)  2:(15,4)  -2:(15,15)
    """

    CONFIG = BlokusClassicConfig
    COLORS = {
        1: "red",        # Player 1: Red
        -1: "dodgerblue", # Player -1: Blue
        2: "gold",       # Player 2: Yellow
        -2: "limegreen", # Player -2: Green
        0: "whitesmoke"  # Empty
    }

    def __init__(
            self,
            n: int = None,
            grid: np.ndarray = None,
            player: int = 1,
            display_dir: str = None,
            display_mode: str = None,
            config: Config = None,
            pieces_path: Path = None,
        ):
        # Initialize parent board without calling parent __init__ yet
        Board.__init__(self, display_dir=display_dir, display_mode=display_mode)

        self.game = "blokus_classic"
        self.pieces_path = Path(pieces_path) if pieces_path is not None else PIECES_PATH_DEFAULT
        self.orientations, self.piece_sizes = _load_piece_orientations(self.pieces_path)
        self.orientation_offsets, self.total_orientations = _build_orientation_offsets(self.orientations)
        self.orientation_corner_counts = {
            piece_id: [o["corners"] for o in orientation_list]
            for piece_id, orientation_list in self.orientations.items()
        }

        if config is not None:
            self.__init_from_config(config)
        else:
            self.n = n if n is not None else 20
            self.grid = grid if grid is not None else np.zeros((self.n, self.n))
            self.player = player
            self.pass_move = ("pass",)
            self.max_moves = 2 * len(self.orientations)
            self._init_player_state()

        # 4-player start positions (corners)
        self.start_positions = {
            1: (4, 4),      # Red: top-left
            -1: (4, 15),    # Blue: top-right
            2: (15, 4),     # Yellow: bottom-left
            -2: (15, 15),   # Green: bottom-right
        }

    def __init_from_config(self, config: Config) -> None:
        self.n = config.board_size
        self.reset()

    def _init_player_state(self) -> None:
        piece_ids = sorted(self.orientations.keys())
        self.remaining_pieces = {
            1: set(piece_ids), -1: set(piece_ids),
            2: set(piece_ids), -2: set(piece_ids),
        }
        self.last_move_piece_size = {
            1: None, -1: None, 2: None, -2: None
        }

    def reset(self) -> None:
        self.grid = np.zeros((self.n, self.n))
        self.player = 1
        self.pass_move = ("pass",)
        self.max_moves = 2 * len(self.orientations)
        self._init_player_state()

    def clone(self) -> "BlokusClassicBoard":
        board = BlokusClassicBoard(
            n=self.n,
            grid=self.grid.copy(),
            player=self.player,
            display_dir=self.display_dir,
            pieces_path=self.pieces_path,
        )
        board.remaining_pieces = {
            p: set(self.remaining_pieces[p]) for p in [1, -1, 2, -2]
        }
        board.last_move_piece_size = {
            p: self.last_move_piece_size[p] for p in [1, -1, 2, -2]
        }
        board.start_positions = dict(self.start_positions)
        board.prior_blend = self.prior_blend
        board.orientation_corner_counts = {
            piece_id: list(corners)
            for piece_id, corners in self.orientation_corner_counts.items()
        }
        return board

    def get_prior_probs(self, legal_moves: list[Action]) -> dict[Action, float]:
        if not legal_moves:
            return {}

        weights = []
        for move in legal_moves:
            if move == self.pass_move:
                weights.append(1e-3)
                continue
            piece_id, orientation_id, row, col = move
            weights.append(
                BlokusClassicHeuristics.compute_move_prior(
                    self, piece_id, orientation_id, row, col, self.player
                )
            )

        weights = np.array(weights, dtype=float)
        weights = np.maximum(weights, 1e-8)
        weights /= np.sum(weights)
        return {move: float(weight) for move, weight in zip(legal_moves, weights)}

    def play(self, move: Action) -> bool:
        """Play move and advance to next player (1 -> -1 -> 2 -> -2 -> 1)."""
        if not self.is_legal_move(move, player=self.player):
            return False

        if move == self.pass_move:
            self.last_move_piece_size[self.player] = None
        else:
            piece_id, orientation_id, row, col = move
            orientation = self.orientations[piece_id][orientation_id]
            cells = self._placement_cells(orientation, row, col)
            for r, c in cells:
                self.grid[r][c] = self.player
            self.remaining_pieces[self.player].remove(piece_id)
            self.last_move_piece_size[self.player] = self.piece_sizes[piece_id]

        # Cycle: 1 -> -1 -> 2 -> -2 -> 1
        cycle = [1, -1, 2, -2]
        current_idx = cycle.index(self.player)
        self.player = cycle[(current_idx + 1) % 4]
        return True

    def is_over(self) -> bool:
        """Game ends when all 4 players pass consecutively."""
        consecutive_passes = 0
        for p in [1, -1, 2, -2]:
            legal_moves = self.get_moves(player=p, include_pass=False)
            if len(legal_moves) == 0:
                consecutive_passes += 1

        return consecutive_passes == 4

    def get_result(self) -> dict[int, float]:
        """
        Return results for all 4 players.
        Score = points_remaining for each player (higher is better).
        Returns normalized scores (win=1, draw=0.5, loss=0).
        """
        if not self.is_over():
            return {1: 0.5, -1: 0.5, 2: 0.5, -2: 0.5}

        scores = {}
        for player in [1, -1, 2, -2]:
            remaining_points = sum(
                self.piece_sizes[piece_id]
                for piece_id in self.remaining_pieces[player]
            )
            scores[player] = remaining_points

        min_score = min(scores.values())
        max_score = max(scores.values())

        if min_score == max_score:
            return {p: 0.5 for p in [1, -1, 2, -2]}

        results = {}
        for player in [1, -1, 2, -2]:
            # Lower score is better (fewer pieces remaining)
            results[player] = 1.0 - (scores[player] - min_score) / (max_score - min_score)

        return results


class BlokusClassicNet(PolicyValueNetwork):
    """Neural network for 4-player Classic Blokus."""

    def __init__(
            self,
            board_size: int = 20,
            hidden_channels: int = 64,
            num_blocks: int = 4,
            device: str = "cpu",
        ):
        super().__init__(device=device)
        self.board_size = board_size
        self.hidden_channels = hidden_channels
        self.num_blocks = num_blocks

        # Feature extraction: input is 4 player channels + gravity/distance features
        self.conv1 = torch.nn.Conv2d(4, hidden_channels, kernel_size=3, padding=1)
        self.bn1 = torch.nn.BatchNorm2d(hidden_channels)

        # Residual blocks
        self.blocks = torch.nn.ModuleList([
            self._make_residual_block(hidden_channels)
            for _ in range(num_blocks)
        ])

        # Policy head: output logits for all piece placements
        board_area = board_size * board_size
        total_actions = board_area * 21 + 1  # 21 pieces × 8 orientations (avg) + pass
        self.policy_fc = torch.nn.Linear(hidden_channels * board_area, total_actions)

        # Value head: single scalar for expected game outcome
        self.value_fc = torch.nn.Linear(hidden_channels * board_area, 1)

        self.to(device)

    def _make_residual_block(self, channels: int) -> torch.nn.Module:
        return torch.nn.Sequential(
            torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(channels),
            torch.nn.ReLU(),
            torch.nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            torch.nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Input: x [batch, 4, board_size, board_size]
          - x[:, 0, :, :] = player 1 pieces
          - x[:, 1, :, :] = player -1 pieces
          - x[:, 2, :, :] = player 2 pieces
          - x[:, 3, :, :] = player -2 pieces

        Output:
          - policy: [batch, total_actions]
          - value: [batch, 1]
        """
        x = torch.nn.functional.relu(self.bn1(self.conv1(x)))

        for block in self.blocks:
            residual = x
            x = torch.nn.functional.relu(block(x) + residual)

        # Flatten
        batch_size = x.size(0)
        x_flat = x.view(batch_size, -1)

        policy = self.policy_fc(x_flat)
        value = torch.tanh(self.value_fc(x_flat))

        return policy, value

    def clone(self) -> "BlokusClassicNet":
        """Create a deep copy of the network."""
        cloned = BlokusClassicNet(
            board_size=self.board_size,
            hidden_channels=self.hidden_channels,
            num_blocks=self.num_blocks,
            device=str(self.device),
        )
        cloned.load_state_dict(self.state_dict())
        return cloned

    @staticmethod
    def init_from_config(config: BlokusClassicConfig) -> "BlokusClassicNet":
        return BlokusClassicNet(
            board_size=config.board_size,
            hidden_channels=64,
            num_blocks=4,
            device=config.device,
        )


# Pentobi heuristics for 4-player Classic Blokus (from PriorKnowledge.cpp)
class BlokusClassicHeuristics:
    """
    Move evaluation heuristics learned by Pentobi's prior knowledge module.
    Temperature = 0.84, learned via prior knowledge extraction on professional games.
    """

    TEMPERATURE = 0.84

    # Learned gamma weights for different move features
    GAMMA_POINT_OTHER = np.exp(0.137 / TEMPERATURE)  # Points in empty cells
    GAMMA_POINT_OPP_ATTACH_OR_NB = np.exp(0.898 / TEMPERATURE)  # Points adjacent to opponent
    GAMMA_POINT_SECOND_COLOR_ATTACH = np.exp(-0.248 / TEMPERATURE)  # Points adjacent to non-main opponent
    GAMMA_ADJ_CONNECT = np.exp(0.616 / TEMPERATURE)  # Adjacent cells connecting pieces
    GAMMA_ADJ_OCCUPIED_OTHER = np.exp(0.568 / TEMPERATURE)  # Adjacent occupied cells (opponent)
    GAMMA_ADJ_FORBIDDEN_OTHER = np.exp(0.544 / TEMPERATURE)  # Adjacent forbidden cells
    GAMMA_ADJ_OWN_ATTACH = np.exp(-0.849 / TEMPERATURE)  # Own attachment points
    GAMMA_ADJ_NONFORBIDDEN = np.exp(-0.115 / TEMPERATURE)  # Non-forbidden adjacent cells
    GAMMA_ATTACH_TO_PLAY = np.exp(0.007 / TEMPERATURE)  # Attach to current player
    GAMMA_ATTACH_FORBIDDEN_OTHER = np.exp(-0.439 / TEMPERATURE)  # Forbidden for opponent
    GAMMA_ATTACH_NONFORBIDDEN = np.array([
        np.exp(-0.177 / TEMPERATURE),  # 0 attach points
        np.exp(-0.002 / TEMPERATURE),  # 1 attach point
        np.exp(0.232 / TEMPERATURE),   # 2 attach points
        np.exp(0.342 / TEMPERATURE),   # 3 attach points
        np.exp(0.694 / TEMPERATURE),   # 4+ attach points
    ])
    GAMMA_ATTACH_SECOND_COLOR = np.exp(-0.011 / TEMPERATURE)  # Attach to second opponent
    GAMMA_LOCAL = np.exp(0.610 / TEMPERATURE)  # Local playout bonus

    # Piece size bonuses (learned via feature extraction)
    GAMMA_PIECE_SCORE = np.array([
        1.0,  # Piece 0 (unused)
        np.exp(0.476 / TEMPERATURE),   # 1-square (monomino)
        np.exp(-0.316 / TEMPERATURE),  # 2-square (domino)
        np.exp(-0.842 / TEMPERATURE),  # 3-square (tromino)
        np.exp(-0.301 / TEMPERATURE),  # 4-square (tetromino)
        np.exp(0.969 / TEMPERATURE),   # 5-square (pentomino) - high bonus!
        1.0,  # Piece 6 (unused)
    ])

    @staticmethod
    def compute_move_prior(
        board: "BlokusClassicBoard",
        piece_id: int,
        orientation_id: int,
        row: int,
        col: int,
        player: int,
    ) -> float:
        """
        Compute exponential prior weight for a move based on learned features.
        Uses Pentobi's move evaluation heuristics.
        """
        if not board.is_legal_move((piece_id, orientation_id, row, col), player=player):
            return 0.0

        orientation = board.orientations[piece_id][orientation_id]
        cells = board._placement_cells(orientation, row, col)
        cells_set = set(cells)

        weight = 1.0

        # Piece size bonus: pentomin (5-square) pieces get high boost
        piece_size = board.piece_sizes[piece_id]
        if piece_size <= 6:
            weight *= BlokusClassicHeuristics.GAMMA_PIECE_SCORE[piece_size]

        # Count attachment points (corners adjacent to own pieces)
        attachment_count = 0
        for r, c in cells:
            for dr, dc in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                nr, nc = r + dr, c + dc
                if board._in_bounds(nr, nc):
                    if board.grid[nr][nc] == player:
                        attachment_count += 1

        attach_idx = min(4, attachment_count)
        weight *= BlokusClassicHeuristics.GAMMA_ATTACH_NONFORBIDDEN[attach_idx]

        # Bonus for capturing center area (distance-to-center)
        center_r, center_c = board.n / 2, board.n / 2
        avg_dist = np.mean([
            np.sqrt((r - center_r)**2 + (c - center_c)**2)
            for r, c in cells
        ])
        center_bonus = 1.0 + 0.01 * (10.0 - avg_dist)  # Favor close-to-center
        weight *= center_bonus

        return weight


def main():
    _ = BlokusConfig()
    _ = BlokusBoard()
    _ = BlokusNet()
    _ = BlokusClassicConfig()
    _ = BlokusClassicBoard()
    _ = BlokusClassicNet()
    print("Blokus objects created successfully!")


if __name__ == "__main__":
    main()
