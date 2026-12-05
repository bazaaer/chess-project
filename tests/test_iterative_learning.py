from contextlib import closing
import json
from pathlib import Path
import random
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess
import chess.engine
import pyarrow as pa
import pyarrow.parquet as pq

from fiveaichess.neural.dataset import PositionBatches, preprocess, split_for
from fiveaichess.neural.iterative_data import placement_bytes, prepare
from scripts.learn_from_play import annotate_batch, board_record, promotion_decision, run_stage, setup_db


class LearningTests(unittest.TestCase):
    def test_generation_is_balanced_and_resumes_without_duplicates(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            plan = path / "plan.toml"
            openings = path / "positions.fen"
            openings.write_text(chess.STARTING_FEN + "\n", encoding="utf-8")
            plan.write_text(
                f"[games]\nopenings = '{openings.as_posix()}'\ndepth = 1\nmax_plies = 3\n"
                "[first]\nname = 'A'\n[second]\nname = 'B'\n[selection]\nsample_every = 1\n",
                encoding="utf-8",
            )
            output = path / "output"
            first = run_stage("generate", plan, output)
            second = run_stage("generate", plan, output)
            self.assertEqual(second, first)
            self.assertEqual(first["games"], 2)
            with closing(sqlite3.connect(output / "learning.sqlite")) as db:
                games = [json.loads(row[0]) for row in db.execute("SELECT record FROM games ORDER BY id")]
                self.assertEqual([(g["white"], g["black"]) for g in games], [("A", "B"), ("B", "A")])
                self.assertEqual(first["positions"], 3)
                for game in games:
                    board = chess.Board()
                    for move in game["moves"]:
                        board.push_uci(move)
            self.assertTrue((output / "games.pgn").is_file())

    def test_teacher_normalizes_to_white_and_separates_mate(self):
        board = chess.Board()
        board.push_uci("e2e4")
        game = json.dumps({"opening": board_record(board), "moves": ["e7e5"]})
        key = placement_bytes(board)
        with patch("scripts.learn_from_play.chess.engine.SimpleEngine.popen_uci") as launch:
            engine = launch.return_value.__enter__.return_value
            engine.analyse.side_effect = [
                {"score": chess.engine.PovScore(chess.engine.Cp(130), chess.BLACK), "depth": 6,
                 "pv": [chess.Move.from_uci("e7e5")]},
                {"score": chess.engine.PovScore(chess.engine.Mate(3), chess.BLACK), "depth": 7},
            ]
            rows = annotate_batch((Path("stockfish"), 1, 16, chess.engine.Limit(depth=8),
                                   [(key, game, 0), (key, game, 1)]))
        self.assertEqual(rows[0], (key, 6, -130, None, "e7e5"))
        self.assertEqual(rows[1], (key, 7, None, -3, None))

    def test_overlay_excludes_reference_duplicates_and_heldout_partition(self):
        with TemporaryDirectory() as temp, closing(sqlite3.connect(":memory:")) as db:
            path = Path(temp)
            setup_db(db, {}, path)
            rng = random.Random(51)
            board = chess.Board()
            by_split = {}
            seen = set()
            while min((len(by_split.get(split, [])) for split in ("train", "validation", "test"))) < 3:
                if board.is_game_over():
                    board.reset()
                board.push(rng.choice(list(board.legal_moves)))
                if board.board_fen() in seen or board.is_game_over():
                    continue
                seen.add(board.board_fen())
                by_split.setdefault(split_for(board.board_fen(), 42), []).append(board.copy(stack=False))
            unique = [by_split[split][0] for split in ("train", "validation", "test")]
            source = path / "source.parquet"
            pq.write_table(pa.Table.from_pylist([
                {"fen": board.fen(), "depth": 18, "cp": 25, "mate": None} for board in unique
            ]), source)
            base = path / "base"
            preprocess(source, base, format_name="bitboard-parquet", perspective="white", max_positions=3)
            for board in (by_split["train"][0], by_split["validation"][1], by_split["train"][1]):
                key = placement_bytes(board)
                db.execute("INSERT INTO positions VALUES (?, ?, 0, 0, 'A', '0000', 0, '[]')",
                           (key, board.fen()))
                db.execute("INSERT INTO labels VALUES (?, 4, 125, NULL, NULL)", (key,))
            with self.assertRaisesRegex(ValueError, "storage budget"):
                prepare(db, base, path / "small", original_samples=1, batch_size=4, max_bytes=1)
            output = path / "overlay"
            manifest = prepare(db, base, output, original_samples=1, batch_size=4, max_bytes=100_000)
            self.assertEqual(manifest["rows"], {"train": 2, "validation": 1, "test": 1})
            self.assertEqual(manifest["overlay"]["rejected"], {"heldout_partition": 1, "already_in_reference": 1})
            self.assertEqual(len(list(PositionBatches(output, manifest, "train", None, 4))), 2)

    def test_promotion_uses_completed_color_pairs(self):
        criteria = {"minimum_finished": 2, "minimum_score": 0.55}
        white = {"opening": 0, "white": "candidate", "result": "1-0"}
        black = {"opening": 0, "white": "reference", "result": "*"}
        self.assertEqual(promotion_decision([white, black], criteria), (False, 0, None))
        self.assertEqual(promotion_decision([white, dict(black, result="1-0")], criteria), (False, 2, 50))
        self.assertEqual(promotion_decision([white, dict(black, result="0-1")], criteria), (True, 2, 100))
