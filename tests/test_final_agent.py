import os
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import chess
import chess.engine

from fiveaichess.config import InferenceConfig, load_config
from fiveaichess.utilities.neural_model import build_model


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / ("capri-uci.bat" if os.name == "nt" else "capri-uci.sh")
WIDTHS = (512, 128, 64)


def launch(*args):
    if os.name == "nt":
        return ["cmd.exe", "/d", "/c", "call", str(LAUNCHER), *args]
    return ["/bin/sh", str(LAUNCHER), *args]


class FinalAgentTests(unittest.TestCase):
    def test_selected_configuration_and_missing_checkpoint_error(self):
        config = load_config(InferenceConfig, ROOT / "configs/capri-final.toml")
        self.assertEqual(config.checkpoint, Path("models/capri-final.pt"))
        self.assertEqual((config.evaluator, config.backend), ("neural", "sparse"))
        self.assertEqual(config.expected_hidden_widths, WIDTHS)
        self.assertEqual((config.encoder, config.device, config.time_budget_seconds), ("bitboards", "cpu", 5))
        self.assertIsNone(config.native_library)
        self.assertTrue(config.transposition_table and config.tt_move_ordering and config.quiescence)
        self.assertEqual(sum(p.numel() for p in build_model(WIDTHS).parameters()), 474_369)
        with TemporaryDirectory() as temp:
            missing = Path(temp) / "missing.pt"
            result = subprocess.run(
                launch("--checkpoint", str(missing)),
                env={**os.environ, "PYTHON": sys.executable}, cwd=temp,
                input="", capture_output=True, text=True, timeout=15,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(f"Checkpoint not found: {missing}", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_final_uci_plays_independently_and_handles_terminal_positions(self):
        import torch

        with TemporaryDirectory() as temp:
            checkpoint = Path(temp) / "synthetic-512.pt"
            torch.manual_seed(42)
            torch.save({
                "checkpoint_version": 1, "encoding_version": 1, "score_perspective": "white",
                "activation": "relu", "target_scale_cp": 100.0,
                "hidden_widths": WIDTHS, "state_dict": build_model(WIDTHS).state_dict(),
            }, checkpoint)
            missing_library = Path(temp) / "missing.so"
            command = launch("--checkpoint", str(checkpoint), "--native-library",
                             str(missing_library), "--time-budget-seconds", "1")
            with chess.engine.SimpleEngine.popen_uci(
                command, cwd=temp, env={**os.environ, "PYTHON": sys.executable}, timeout=15,
            ) as engine:
                self.assertEqual(engine.id["name"], "Capri Neural (synthetic-512)")
                engine.ping()
                board = chess.Board()
                for _ in range(8):
                    move = engine.play(board, chess.engine.Limit(depth=2)).move
                    self.assertIn(move, board.legal_moves)
                    board.push(move)

                rng = random.Random(13)
                for plies, limit in ((6, chess.engine.Limit(nodes=1)),
                                     (9, chess.engine.Limit(time=0.02)),
                                     (12, chess.engine.Limit(depth=2))):
                    board = chess.Board()
                    for _ in range(plies):
                        board.push(rng.choice(list(board.legal_moves)))
                    # Strip the game stack to exercise position fen as well as startpos.
                    position = chess.Board(board.fen())
                    move = engine.play(position, limit).move
                    self.assertIn(move, position.legal_moves)

                for fen in ("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
                            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):
                    terminal = chess.Board(fen)
                    self.assertTrue(terminal.is_game_over())
                    self.assertIn(engine.play(terminal, chess.engine.Limit(depth=1)).move,
                                  (None, chess.Move.null()))

            incompatible = Path(temp) / "legacy-128.pt"
            torch.save(build_model().state_dict(), incompatible)
            failure = subprocess.run(
                launch("--checkpoint", str(incompatible)),
                env={**os.environ, "PYTHON": sys.executable}, cwd=temp,
                input="", capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("expected (512, 128, 64)", failure.stderr)
