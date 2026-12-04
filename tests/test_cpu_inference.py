from itertools import count
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess
import numpy as np
import torch

from fiveaichess.agents.capri import capri
from fiveaichess.neural.cpu_inference import active_features
from fiveaichess.utilities.neural_model import build_model
from fiveaichess.utilities.neural_utility import NeuralUtility


class CPUInferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def checkpoint(self, widths):
        path = self.directory / "versioned.pt"
        torch.save({
            "checkpoint_version": 1, "encoding_version": 1, "score_perspective": "white",
            "activation": "relu", "target_scale_cp": 100.0, "hidden_widths": widths,
            "state_dict": build_model(widths).state_dict(),
        }, path)
        return path

    def test_all_architectures_and_backends_against_torch(self):
        library = os.environ.get("CAPRI_TEST_NATIVE_LIBRARY")
        backends = ("numpy", "sparse", "incremental", "int8", "int16")
        if library:
            backends += ("native-scalar", "native", "native-bitboards")
        boards = [chess.Board(), chess.Board("r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1")]
        for widths in ((64, 32), (128, 32), (256, 128, 64), (512, 128, 64)):
            path = self.checkpoint(widths)
            reference = NeuralUtility(path)
            for backend in backends:
                utility = NeuralUtility(path, "bitboards", backend, Path(library) if library else None)
                tolerance = {"int8": 0.02, "int16": 0.0002}.get(backend, 0.00001)
                for board in boards:
                    with self.subTest(widths=widths, backend=backend):
                        self.assertAlmostEqual(utility.predict(board), reference.predict(board),
                                               delta=tolerance)

    def test_incremental_special_moves_and_random_backtracking(self):
        model = NeuralUtility(self.checkpoint((128, 32)), backend="incremental")
        lines = [
            (chess.STARTING_FEN, "e2e4 d7d5 e4e5 f7f5 e5f6"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1 e8c8"),
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "a1a8"),
            ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8n"),
            ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
            ("k3r3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5"),
        ]

        def verify(session):
            np.testing.assert_allclose(session.accumulator,
                                       model.cpu.first_layer(active_features(session.board)),
                                       atol=3e-6, rtol=0)
            self.assertAlmostEqual(session.predict(), model.predict(session.board), delta=2e-6)

        for fen, moves in lines:
            board = chess.Board(fen)
            session = model.start_search(board)
            snapshots = []
            for move in moves.split():
                snapshots.append(session.accumulator.copy())
                session.push(board.parse_uci(move))
                verify(session)
            for expected in reversed(snapshots):
                session.pop()
                np.testing.assert_array_equal(session.accumulator, expected)
            self.assertEqual(board.fen(), fen)

        rng = random.Random(37)
        for _ in range(8):
            session = model.start_search(chess.Board())
            for _ in range(180):
                if session.stack and (session.board.is_game_over() or rng.random() < 0.28):
                    session.pop()
                elif not session.board.is_game_over():
                    session.push(rng.choice(list(session.board.legal_moves)))
                verify(session)
            while session.stack:
                session.pop()
            self.assertEqual(session.board.fen(), chess.STARTING_FEN)

    def test_search_unwinds_on_time_node_and_evaluator_interruptions(self):
        model = NeuralUtility(self.checkpoint((64, 32)), backend="incremental")
        board = chess.Board()
        session = model.start_search(board)
        initial = session.accumulator.copy()
        events = []
        agent = capri(model, 1, telemetry=events.append)
        with patch.object(model, "start_search", return_value=session):
            with patch("fiveaichess.agents.capri.monotonic", side_effect=count(0.0, 0.0001)):
                agent.calculate_move(board, {"movetime": 1})
            self.assertEqual(events[-1]["reason"], "time_limit")
            agent.calculate_move(board, {"nodes": 25})
            self.assertEqual(events[-1]["reason"], "node_limit")
            with patch.object(session, "evaluate", side_effect=RuntimeError("test interruption")):
                with self.assertRaisesRegex(RuntimeError, "test interruption"):
                    agent.calculate_move(board, {"depth": 2})
        self.assertFalse(session.stack)
        self.assertEqual(board.fen(), chess.STARTING_FEN)
        np.testing.assert_array_equal(session.accumulator, initial)
