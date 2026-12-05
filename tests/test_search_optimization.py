from dataclasses import replace
from itertools import count
import random
import unittest
from unittest.mock import patch

import chess

from fiveaichess.agents.capri import capri
from fiveaichess.agents.move_ordering import MoveOrdering
from fiveaichess.agents.transpositions import (
    Entry, PositionKeys, TranspositionTable, search_score, stored_score, usable_bound, zobrist,
)
from fiveaichess.config import InferenceConfig
from fiveaichess.utilities.material_utility import MaterialUtility


OPTIMIZATIONS = InferenceConfig(transposition_table=True, tt_move_ordering=True,
                                mvv_lva=True, killer_moves=True, history_heuristic=True)


def search(board, config, **limits):
    events = []
    agent = capri(MaterialUtility(), 10, search_config=config, telemetry=events.append)
    move = agent.calculate_move(board, limits)
    return move, events[-1]


class SearchOptimizationTests(unittest.TestCase):
    def test_hash_matches_recomputation_through_moves_and_undo(self):
        cases = [
            (chess.STARTING_FEN, "e2e4 d7d5 e4e5 f7f5 e5f6"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1 e8c8"),
            ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
            ("k3r3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5"),
        ]
        for fen, moves in cases:
            board = chess.Board(fen)
            keys = PositionKeys(board)
            for move in moves.split():
                board.push_uci(move)
                keys.advance(board)
                expected = PositionKeys(board)
                self.assertEqual((keys.key, keys.context), (expected.key, expected.context))
            while board.move_stack:
                board.pop()
                keys.restore()
                self.assertEqual(keys.key, zobrist(board))
        rng = random.Random(13)
        board = chess.Board()
        keys = PositionKeys(board)
        for _ in range(120):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
            keys.advance(board)
            self.assertEqual(keys.key, zobrist(board))

    def test_history_clock_and_mate_normalization(self):
        board = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8"):
            board.push_uci(uci)
        fresh = chess.Board(board.fen())
        history = PositionKeys(board)
        self.assertEqual(history.key, zobrist(fresh))
        self.assertNotEqual(history.context, PositionKeys(fresh).context)
        table = TranspositionTable(1)
        table.store(Entry(history.key, history.context, 4, 3, 10, "exact", chess.Move.null()))
        self.assertIsNone(table.get(history.key ^ 1))
        self.assertEqual(table.get(history.key).halfmove, 4)
        self.assertEqual(search_score(stored_score(99_995, 4), 2), 99_997)
        self.assertEqual(search_score(stored_score(-99_995, 4), 2), -99_997)

    def test_tt_bounds_collisions_aging_and_memory(self):
        table = TranspositionTable(2048, memory_mib=1)
        self.assertEqual(len(table.entries), 1024)
        entry = Entry(1, 2, 4, 3, 25, "lower", chess.Move.null(), (1,), 1)
        table.store(entry)
        self.assertIsNone(table.get(1, (2,)))
        self.assertEqual(usable_bound(entry, 2, 4, 3, 0, -100, 25), 25)
        self.assertIsNone(usable_bound(entry, 2, 4, 3, 0, -100, 26))
        self.assertIsNone(usable_bound(entry, 3, 4, 3, 0, -100, 25))
        self.assertIsNone(usable_bound(entry, 2, 5, 3, 0, -100, 25))
        collision = replace(entry, key=1025, depth=2)
        table.store(collision)
        self.assertEqual(table.get(1), entry)
        table.store(replace(collision, generation=2))
        self.assertIsNone(table.get(1))
        self.assertEqual(table.diagnostics()["tt_replacements"], 1)

    def test_transposition_reuse_preserves_score_and_reduces_nodes(self):
        board = chess.Board()
        _, baseline = search(board, InferenceConfig(), depth=4)
        _, cached = search(board, InferenceConfig(transposition_table=True), depth=4)
        self.assertEqual(cached["score_cp_white"], baseline["score_cp_white"])
        self.assertGreater(cached["tt_hits"], 0)
        self.assertLess(cached["nodes"], baseline["nodes"])

    def test_claim_is_optional_and_pv_is_legal(self):
        losing = chess.Board("4k3/8/8/8/8/8/8/R3K3 b - - 100 80")
        _, before = search(losing, InferenceConfig(), depth=1)
        _, after = search(losing, InferenceConfig(claim_draws=True), depth=1)
        self.assertGreater(before["score_cp_white"], 0)
        self.assertEqual(after["score_cp_white"], 0)
        winning = losing.copy()
        winning.turn = chess.WHITE
        winning.set_piece_at(chess.A2, chess.Piece(chess.PAWN, chess.WHITE))
        self.assertGreater(search(winning, InferenceConfig(claim_draws=True), depth=1)[1]
                           ["score_cp_white"], 0)
        repetition = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
            repetition.push_uci(uci)
        self.assertTrue(repetition.can_claim_threefold_repetition())
        events = []
        agent = capri(MaterialUtility(), 5, search_config=InferenceConfig(claim_draws=True),
                      telemetry=events.append)
        with patch.object(agent.utility, "board_value", return_value=-100):
            self.assertIn(agent.calculate_move(repetition, {"depth": 1}), repetition.legal_moves)
        self.assertEqual(events[-1]["score_cp_white"], 0)

        board = chess.Board()
        config = replace(OPTIMIZATIONS, pv_ordering=True, search_instrumentation=True)
        _, result = search(board, config, depth=3)
        self.assertTrue(result["pv"])
        self.assertGreater(result["evaluations"], 0)
        self.assertGreater(result["first_move_cutoffs"], 0)
        for uci in result["pv"]:
            board.push_uci(uci)

    def test_announced_threefold_uses_the_claim_enabling_move(self):
        board = chess.Board()
        for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"):
            board.push_uci(uci)
        self.assertTrue(board.can_claim_threefold_repetition())
        self.assertFalse(board.is_repetition(3))
        agent = capri(MaterialUtility(), 5, search_config=InferenceConfig(claim_draws=True))
        before = board.fen()
        with patch.object(agent.utility, "board_value", return_value=250):
            self.assertEqual(agent.calculate_move(board, {"depth": 2}).uci(), "f6g8")
        self.assertEqual(board.fen(), before)

    def test_tactical_recapture_changes_horizon_move(self):
        board = chess.Board("4k3/8/8/3p4/4p3/8/4Q3/4K3 w - - 0 1")
        baseline, _ = search(board, InferenceConfig(), depth=1)
        self.assertEqual(baseline.uci(), "e2e4")
        quiet, event = search(board, replace(OPTIMIZATIONS, quiescence=True), depth=1)
        self.assertNotEqual(quiet, baseline)
        self.assertGreater(event["qnodes"], 0)

    def test_quiescence_checks_mate_and_respects_budget(self):
        for board, expected in ((chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"), 99_999),
                                (chess.Board("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1").mirror(), -99_999)):
            move, event = search(board, replace(OPTIMIZATIONS, quiescence=True), mate=1)
            self.assertEqual(event["score_cp_white"], expected)
            child = board.copy()
            child.push(move)
            self.assertTrue(child.is_checkmate())
        board = chess.Board()
        config = replace(OPTIMIZATIONS, quiescence=True)
        for _ in range(4):
            for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
                board.push_uci(move)
        self.assertTrue(board.is_fivefold_repetition())
        self.assertEqual(search(board, config, depth=2)[0], chess.Move.null())
        clock_draw = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 150 100")
        self.assertEqual(search(clock_draw, config, depth=2)[0], chess.Move.null())
        board.reset()
        _, result = search(board, config, nodes=30)
        self.assertEqual((result["reason"], result["nodes"]), ("node_limit", 30))
        with patch("fiveaichess.agents.capri.monotonic", side_effect=count(0.0, 0.0001)):
            _, result = search(board, config, movetime=1)
        self.assertEqual(result["reason"], "time_limit")
        self.assertEqual(board.fen(), chess.STARTING_FEN)
        self.assertFalse(board.move_stack)

    def test_quiescence_budget_and_checked_leaves(self):
        board = chess.Board("4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1")
        events = []

        class GuardedMaterial(MaterialUtility):
            def board_value(self, position):
                if position.is_check():
                    raise AssertionError("stand pat in check")
                return super().board_value(position)

        config = InferenceConfig(quiescence=True, quiescence_depth=0)
        agent = capri(GuardedMaterial(), 5, search_config=config, telemetry=events.append)
        position = board.fen()
        self.assertIn(agent.calculate_move(board, {"depth": 1}), board.legal_moves)
        self.assertGreater(events[-1]["qnodes"], board.legal_moves.count())
        self.assertEqual(board.fen(), position)
        _, event = search(board, replace(config, quiescence_nodes=1), depth=2)
        self.assertEqual((event["qnodes"], event["reason"]), (1, "quiescence_nodes"))
        self.assertEqual(board.fen(), position)

    def test_ordering_changes_priority_and_preserves_fixed_depth_score(self):
        board = chess.Board()
        ordering = MoveOrdering(OPTIMIZATIONS)
        move = chess.Move.from_uci("e2e4")
        ordering.cutoff(board, move, 2, 3)
        self.assertEqual(ordering.history[(board.turn, move)], 9)
        self.assertEqual(ordering.order(board, board.legal_moves, 2, None, None)[0], move)
        self.assertEqual(search(board, OPTIMIZATIONS, depth=3)[1]["score_cp_white"],
                         search(board, InferenceConfig(), depth=3)[1]["score_cp_white"])
