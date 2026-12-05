from itertools import count
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess
import torch

from fiveaichess.agents.capri import capri
from fiveaichess.config import InferenceConfig
from fiveaichess.utilities.neural_model import build_model
from fiveaichess.utilities.neural_utility import NeuralUtility


@unittest.skipUnless(os.environ.get("CAPRI_TEST_NATIVE_LIBRARY"), "native library not selected")
class NativeAccumulatorTests(unittest.TestCase):
    def test_native_accumulator_random_walk_and_unwind(self):
        library = Path(os.environ["CAPRI_TEST_NATIVE_LIBRARY"])
        torch.set_num_threads(1)
        torch.manual_seed(13)
        rng = random.Random(37)
        with TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "model.pt"
            for widths in ((128, 32), (65, 17, 7), (512, 128, 64)):
                torch.save({
                    "checkpoint_version": 1, "encoding_version": 1, "score_perspective": "white",
                    "activation": "relu", "target_scale_cp": 100.0, "hidden_widths": widths,
                    "state_dict": build_model(widths).state_dict(),
                }, checkpoint)
                backends = ("native-incremental", "native-incremental-scalar")
                for backend in backends:
                    utility = NeuralUtility(checkpoint, backend=backend, native_library=library)
                    reference = NeuralUtility(checkpoint)
                    for fen, moves in (
                        (chess.STARTING_FEN, "e2e4 d7d5 e4e5 f7f5 e5f6"),
                        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1 e8c8"),
                        ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
                        ("k3r3/3p4/8/4P3/8/8/8/4K3 b - - 0 1", "d7d5"),
                        (chess.STARTING_FEN, "0000"),
                    ):
                        board = chess.Board(fen)
                        session = utility.start_search(board)
                        scores = []
                        for uci in moves.split():
                            scores.append(session.predict())
                            session.push(board.parse_uci(uci))
                            self.assertAlmostEqual(session.predict(), reference.predict(board), delta=3e-6)
                        for score in reversed(scores):
                            session.pop()
                            self.assertEqual(session.predict(), score)
                    board = chess.Board()
                    session = utility.start_search(board)
                    initial = session.predict()
                    for _ in range(120):
                        if board.is_game_over():
                            break
                        session.push(rng.choice(list(board.legal_moves)))
                        self.assertAlmostEqual(session.predict(), reference.predict(board), delta=3e-6)
                    while board.move_stack:
                        session.pop()
                    self.assertEqual(session.predict(), initial)
                    events = []
                    agent = capri(utility, 1, telemetry=events.append,
                                  search_config=InferenceConfig(transposition_table=True, quiescence=True))
                    with patch.object(utility, "start_search", return_value=session):
                        with patch("fiveaichess.agents.capri.monotonic", side_effect=count(0.0, 0.0001)):
                            agent.calculate_move(board, {"movetime": 1})
                    self.assertEqual(events[-1]["reason"], "time_limit")
                    self.assertFalse(board.move_stack)
                    self.assertEqual(session.predict(), initial)
