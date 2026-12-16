import unittest

from alphazero.games.blokus import BlokusClassicBoard, BlokusClassicHeuristics


class TestBlokusClassicHeuristics(unittest.TestCase):
    def setUp(self):
        self.board = BlokusClassicBoard()
        self.player = self.board.player
        self.start = self.board.start_positions[self.player]

    def _legal_first_moves(self, piece_id):
        return [
            m for m in self.board.get_moves(player=self.player, include_pass=False)
            if m[0] == piece_id
        ]

    def test_illegal_move_gets_zero(self):
        r, c = self.start
        self.assertEqual(
            BlokusClassicHeuristics.compute_move_prior(self.board, 0, 0, r + 3, c + 3, self.player),
            0.0,
        )

    def test_bigger_piece_preferred(self):
        sizes = self.board.piece_sizes
        mono = min(sizes, key=lambda p: sizes[p])
        pento = max(sizes, key=lambda p: sizes[p])
        best_mono = max(
            BlokusClassicHeuristics.compute_move_prior(self.board, *m, self.player)
            for m in self._legal_first_moves(mono)
        )
        best_pento = max(
            BlokusClassicHeuristics.compute_move_prior(self.board, *m, self.player)
            for m in self._legal_first_moves(pento)
        )
        self.assertGreater(best_pento, best_mono)

    def test_monomino_on_empty_board_opens_four_corners(self):
        sizes = self.board.piece_sizes
        mono = min(sizes, key=lambda p: sizes[p])
        self.assertEqual(sizes[mono], 1)
        r, c = self.start
        self.assertEqual(
            BlokusClassicHeuristics.count_new_corners(self.board, [(r, c)], self.player), 4
        )

    def test_priors_are_a_distribution(self):
        moves = self.board.get_moves(player=self.player, include_pass=True)
        probs = self.board.get_prior_probs(moves)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)
        self.assertTrue(all(p > 0 for p in probs.values()))

    def test_clone_keeps_prior_blend(self):
        # clone() used to raise AttributeError: prior_blend was never set
        self.assertEqual(self.board.clone().prior_blend, self.board.prior_blend)


if __name__ == "__main__":
    unittest.main()
