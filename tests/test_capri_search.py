from itertools import count
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess
import chess.engine

from fiveaichess.agents.capri import capri
from fiveaichess.utilities.material_utility import MaterialUtility


class CapriSearchTests(unittest.TestCase):
    def test_depth_and_node_limits_preserve_position(self):
        board = chess.Board()
        events = []
        agent = capri(MaterialUtility(), 5.0, telemetry=events.append)
        expected = capri(MaterialUtility(), 5.0).calculate_move(board, {"depth": 2})
        self.assertEqual(agent.calculate_move(board, {"depth": 2}), expected)
        self.assertEqual([event["depth"] for event in events], [1, 2, 2])
        self.assertEqual(events[-1]["reason"], "depth_limit")
        self.assertEqual(events[-1]["best_move"], expected.uci())
        events.clear()
        actual = agent.calculate_move(board, {"nodes": 22})
        self.assertIn(actual, board.legal_moves)
        self.assertEqual(events[-1]["reason"], "node_limit")
        self.assertEqual(events[-1]["nodes"], 22)
        self.assertEqual(events[-1]["depth"], 1)
        self.assertEqual(board.fen(), chess.STARTING_FEN)

    def test_hard_time_and_adaptive_stopping(self):
        board = chess.Board()
        utility = MaterialUtility()
        events = []
        agent = capri(utility, 1.0, soft_time_fraction=0.001, telemetry=events.append)
        with patch("fiveaichess.agents.capri.monotonic", side_effect=count(0.0, 0.0001)):
            self.assertIn(agent.calculate_move(board), board.legal_moves)
        self.assertEqual(events[-1]["reason"], "adaptive_stability")
        self.assertGreaterEqual(events[-1]["depth"], 3)
        events.clear()
        with patch("fiveaichess.agents.capri.monotonic", side_effect=count(0.0, 0.0001)):
            self.assertIn(agent.calculate_move(board, {"movetime": 1}), board.legal_moves)
        self.assertEqual(events[-1]["reason"], "time_limit")
        self.assertEqual(events[-1]["depth"], 0)
        self.assertEqual(events[-1]["remaining_seconds"], 0)
        self.assertEqual(board.fen(), chess.STARTING_FEN)

    def test_uci_inference_config_and_telemetry_output(self):
        with TemporaryDirectory() as temp:
            config = Path(temp) / "inference.toml"
            unused = Path(temp) / "unused.jsonl"
            telemetry = Path(temp) / "actual.jsonl"
            config.write_text(f'telemetry = "{unused.as_posix()}"\nadaptive_stopping = false\n',
                              encoding="utf-8")
            command = [sys.executable, "-u", "-m", "fiveaichess.engines.capri_engine",
                       "--config", str(config), "--telemetry", str(telemetry)]
            with chess.engine.SimpleEngine.popen_uci(command, timeout=5) as engine:
                self.assertEqual(engine.id["name"], "Capri")
                engine.ping()
                board = chess.Board()
                self.assertIn(engine.play(board, chess.engine.Limit(depth=2)).move, board.legal_moves)
            self.assertFalse(unused.exists())
            event = json.loads(telemetry.read_text(encoding="utf-8").splitlines()[-1])
            self.assertEqual(event["position"]["pieces"]["e1"], "K")
            self.assertEqual(event["reason"], "depth_limit")
