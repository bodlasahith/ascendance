import unittest

from alphazero.games.blokus import BlokusBoard


class TestBlokusRules(unittest.TestCase):
    def setUp(self):
        self.board = BlokusBoard()

    def test_first_move_must_cover_start(self):
        start_row, start_col = self.board.start_positions[1]
        legal_move = (0, 0, start_row, start_col)
        illegal_move = (0, 0, start_row, start_col + 1)

        self.assertTrue(self.board.is_legal_move(legal_move, player=1))
        self.assertFalse(self.board.is_legal_move(illegal_move, player=1))

    def test_edge_contact_illegal_corner_contact_legal(self):
        start_row, start_col = self.board.start_positions[1]
        self.board.play_move((0, 0, start_row, start_col))

        edge_touch = (1, 0, start_row, start_col + 1)
        corner_touch = (1, 0, start_row + 1, start_col + 1)

        self.assertFalse(self.board.is_legal_move(edge_touch, player=1))
        self.assertTrue(self.board.is_legal_move(corner_touch, player=1))

    def test_pass_only_when_no_moves(self):
        self.board.remaining_pieces[1] = set()
        moves = self.board.get_moves(player=1)
        self.assertEqual(moves, [self.board.pass_move])
        self.assertTrue(self.board.is_legal_move(self.board.pass_move, player=1))


if __name__ == "__main__":
    unittest.main()
