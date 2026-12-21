import chess
import numpy as np
import pytest

from chessblunder.encoding import N_PLANES, encode_fen
from chessblunder.features import board_features
from chessblunder.inference import board_from_moves, build_inputs, ply_from_board


def test_start_position_planes():
    planes = encode_fen(chess.STARTING_FEN)
    assert planes.shape == (N_PLANES, 8, 8)
    assert planes[0, 1].sum() == 8 and planes[0].sum() == 8  # mover's pawns on rank 2
    assert planes[6, 6].sum() == 8                            # opponent's pawns on rank 7
    assert planes[12:16].min() == 1                           # all castling rights
    assert planes[16].sum() == 0                              # no en passant


def test_board_is_mirrored_for_black():
    # The same position with colours swapped should encode identically
    white_to_move = chess.Board("4k3/8/8/8/8/8/4P3/R3K3 w Q - 0 1")
    black_to_move = white_to_move.mirror()
    assert black_to_move.turn == chess.BLACK
    assert np.array_equal(encode_fen(white_to_move.fen()), encode_fen(black_to_move.fen()))


def test_en_passant_square_is_encoded_from_movers_view():
    board = board_from_moves("1. e4 a6 2. e5 d5")  # White can capture on d6
    planes = encode_fen(board.fen())
    assert planes[16, 5, 3] == 1 and planes[16].sum() == 1


def test_features_are_from_the_movers_point_of_view():
    board = chess.Board("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1")  # White is a queen up
    assert board_features(board.fen())["material_diff"] == 9
    board.turn = chess.BLACK
    assert board_features(board.fen())["material_diff"] == -9


def test_hanging_piece_is_detected():
    # Black's undefended knight on d5 is attacked by White's rook on d1
    f = board_features("4k3/8/8/3n4/8/8/8/3RK3 w - - 0 1")
    assert f["opp_hanging"] == 1 and f["opp_max_hanging"] == 3
    assert f["my_hanging"] == 0


@pytest.mark.parametrize("moves, ply", [("", 1), ("1. e4", 2), ("1. e4 e5", 3), ("1. e4 e5 2. Nf3", 4)])
def test_ply_from_board(moves, ply):
    board = board_from_moves(moves) if moves else chess.Board()
    assert ply_from_board(board) == ply


@pytest.mark.parametrize("text", ["", "1. e4 e5 2. Ke3", "not chess"])
def test_board_from_moves_rejects_bad_input(text):
    with pytest.raises(ValueError):
        board_from_moves(text)


def test_build_inputs_shapes():
    n_scalars = 10 + len(board_features(chess.STARTING_FEN))
    mu, sd = np.zeros(n_scalars, dtype=np.float32), np.ones(n_scalars, dtype=np.float32)
    planes, x = build_inputs(chess.STARTING_FEN, 1500, 1400, 300, 200, mu, sd)
    assert planes.shape == (1, N_PLANES, 8, 8)
    assert x.shape == (1, n_scalars) and x.dtype == np.float32
    assert x[0, 2] == 100  # elo_diff
