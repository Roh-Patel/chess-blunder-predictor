import io
import math

import chess.pgn

from chessblunder.extract import game_to_rows
from chessblunder.labelling import win_prob
from chessblunder.pgn_stream import iter_games, keep_game

HEADERS = """[Event "Rated Rapid game"]
[Site "https://lichess.org/abcd1234"]
[WhiteElo "1500"]
[BlackElo "1600"]
[TimeControl "600+0"]
[Termination "Normal"]
"""

# Evals are made up: after 3. Bc4 the eval swings from +0.3 to -3.0, as if White blundered.
# Black's second move has no eval, so the row for it and the one after it are dropped.
MOVES = (
    "1. e4 { [%eval 0.3] [%clk 0:10:00] } 1... e5 { [%eval 0.3] [%clk 0:09:58] } "
    "2. Nf3 { [%eval 0.3] [%clk 0:09:50] } 2... Nc6 { [%clk 0:09:40] } "
    "3. Bc4 { [%eval -3.0] [%clk 0:09:30] } 3... Nf6 { [%eval -3.1] [%clk 0:09:35] } 1-0"
)
PGN = HEADERS + "\n" + MOVES + "\n"


def _game():
    return chess.pgn.read_game(io.StringIO(PGN))


def test_rows_skip_moves_without_an_eval_either_side():
    plies = [r["ply"] for r in game_to_rows(_game())]
    # ply 4 has no eval after it, ply 5 has no eval before it
    assert plies == [1, 2, 3, 6]


def test_clocks_are_tracked_per_side():
    rows = {r["ply"]: r for r in game_to_rows(_game())}
    assert rows[1]["clock_before"] == 600 and rows[1]["opp_clock"] == 600
    assert rows[3]["clock_before"] == 600 and rows[3]["opp_clock"] == 598  # White's clock before Nf3
    assert rows[3]["time_spent"] == 10
    assert rows[6]["clock_before"] == 580 and rows[6]["opp_clock"] == 570  # Black to move after Bc4


def test_values_are_from_the_movers_point_of_view():
    rows = {r["ply"]: r for r in game_to_rows(_game())}
    black = rows[6]
    assert not black["mover_is_white"]
    assert black["mover_elo"] == 1600 and black["opp_elo"] == 1500
    assert black["cp_before"] == 300 and black["cp_after"] == 310  # Black is better, so positive
    assert math.isclose(black["wp_drop"], win_prob(300) - win_prob(310))
    assert rows[1]["game_id"] == "abcd1234"


def test_fen_is_the_position_before_the_move():
    rows = game_to_rows(_game())
    assert rows[0]["fen"] == chess.STARTING_FEN
    assert rows[0]["move_uci"] == "e2e4"


def test_iter_games_splits_a_stream_into_games():
    stream = io.StringIO(PGN + "\n" + PGN.replace("abcd1234", "efgh5678"))
    games = list(iter_games(stream))
    assert len(games) == 2
    assert games[1][0]["Site"].endswith("efgh5678")
    assert games[0][1].startswith("1. e4")
    assert chess.pgn.read_game(io.StringIO(games[0][2])).headers["Site"].endswith("abcd1234")


def test_keep_game_filters():
    headers, movetext, _ = next(iter_games(io.StringIO(PGN)))
    assert keep_game(headers, movetext)
    assert not keep_game({**headers, "TimeControl": "300+0"}, movetext)
    assert not keep_game({**headers, "Event": "Casual Rapid game"}, movetext)
    assert not keep_game({**headers, "Termination": "Abandoned"}, movetext)
    assert not keep_game({**headers, "WhiteElo": "?"}, movetext)
    assert not keep_game(headers, movetext.replace("[%eval", "[%x"))
