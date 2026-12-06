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

from fiveaichess.config import InferenceConfig, tomllib
from fiveaichess.neural.dataset import PositionBatches, preprocess, split_for
from fiveaichess.neural.iterative_data import placement_bytes, prepare
from scripts.benchmark_engine import load_openings
from scripts.learn_from_play import (
    annotate_batch, board_record, candidate_paths, evaluate_candidate, generate_game,
    promotion_decision, randomize_opening, run_stage, setup_db,
)
from scripts.train_neural_model import file_hash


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
            engine.configure.assert_called_once_with({
                "Threads": 1, "Hash": 16, "Skill Level": 20, "UCI_LimitStrength": False,
            })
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
            self.assertEqual(manifest["overlay"]["original_per_teacher"], 1.0)
            teacher_only = prepare(db, base, path / "teacher", original_samples=None,
                                   original_per_teacher=0, batch_size=4, max_bytes=100_000)
            self.assertEqual(teacher_only["rows"], {"train": 1, "validation": 1, "test": 1})
            self.assertEqual(teacher_only["overlay"]["original_per_teacher"], 0)

    def test_promotion_uses_completed_color_pairs(self):
        criteria = {"minimum_finished": 2, "minimum_score": 0.55}
        white = {"opening": 0, "white": "candidate", "result": "1-0"}
        black = {"opening": 0, "white": "reference", "result": "*"}
        self.assertEqual(promotion_decision([white, black], criteria), (False, 0, None))
        self.assertEqual(promotion_decision([white, dict(black, result="1-0")], criteria), (False, 2, 50))
        self.assertEqual(promotion_decision([white, dict(black, result="0-1")], criteria), (True, 2, 100))

    def test_feedback_plan_has_50_balanced_distinct_six_ply_openings(self):
        plan = Path("configs/experiments/feedback-stockfish-512.toml")
        with plan.open("rb") as file:
            options = tomllib.load(file)
        settings = options["games"]
        start, = load_openings(Path(settings["openings"]))
        self.assertEqual(start.fen(), chess.STARTING_FEN)
        rng = random.Random(settings["seed"])
        openings = [randomize_opening(start, rng, settings["opening_plies"])
                    for _ in range(settings["repeats"])]
        self.assertEqual(len(openings), 50)
        self.assertEqual(len({board.epd() for board in openings}), 50)
        for board in openings:
            replay = chess.Board()
            self.assertEqual(len(board.move_stack), 6)
            for move in board.move_stack:
                self.assertIn(move, replay.legal_moves)
                replay.push(move)
            self.assertEqual(board.fen(), replay.fen())
        candidate = options["candidate"]
        evaluation = load_openings(Path(candidate["openings"]))
        self.assertEqual(evaluation[0].fen(), chess.STARTING_FEN)
        self.assertTrue({board.epd() for board in openings}.isdisjoint(board.epd() for board in evaluation))
        self.assertNotEqual(candidate["seed"], settings["seed"])

    def test_capri_exploration_preserves_teacher_selected_move(self):
        policy = {"tactical": True, "repetition": True, "endgame_pieces": 10, "sample_every": 1,
                  "swing_cp": 100, "shallow_nodes": 0}
        capri = ("Capri", InferenceConfig(evaluator="neural"))
        stockfish = ("Stockfish", (Path("stockfish"), {}))

        def select(_, board, __, state):
            state["score_cp_white"] = 123
            return chess.Move.from_uci("e2e4" if board.turn else "e7e5"), {}

        with patch("scripts.learn_from_play.initialize_player", return_value=(object(), {})), \
             patch("scripts.learn_from_play.search", side_effect=select):
            for order, observed in (((capri, stockfish), 0), ((stockfish, capri), 1)):
                _, game, features = generate_game(
                    (0, board_record(chess.Board()), order, {"depth": 1}, 2, 3, 1, "capri", policy)
                )
                self.assertNotEqual(game["moves"][observed], game["selected_moves"][observed])
                self.assertEqual(game["moves"][1-observed], game["selected_moves"][1-observed])
                self.assertEqual(game["evaluations_cp_white"], [123, 123])
                self.assertEqual(features[observed][5], game["moves"][observed])

    def test_candidate_cannot_alias_reference(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            reference = path / "reference.pt"
            reference.write_bytes(b"immutable reference")
            (path / "candidate.pt").symlink_to(reference)
            with self.assertRaisesRegex(ValueError, "separate from the reference"):
                candidate_paths({"reference": str(reference)}, path)
            self.assertEqual(reference.read_bytes(), b"immutable reference")

    def test_evaluation_reuses_finished_comparison(self):
        with TemporaryDirectory() as temp, closing(sqlite3.connect(":memory:")) as db:
            path = Path(temp)
            setup_db(db, {}, path)
            reference, candidate = [path / f"{name}.pt" for name in ("reference", "candidate")]
            reference.write_bytes(b"reference")
            candidate.write_bytes(b"candidate")
            (path / "candidate-training.json").write_text(json.dumps({
                "reference_sha256": file_hash(reference), "sha256": file_hash(candidate),
            }))
            options = {"candidate": {"reference": str(reference), "training_config": "training.toml", "seed": 11},
                       "acceptance": {"minimum_finished": 2, "minimum_score": 0.55}}
            games = [{"opening": 0, "white": "candidate", "result": "1-0"},
                     {"opening": 0, "white": "reference", "result": "0-1"}]
            report = {
                "matches": {"time": [{"variants": ["reference", "candidate"], "games": games}]},
                "engines": {name: {"sha256": file_hash(path)} for name, path in
                            (("reference", reference), ("candidate", candidate))},
            }

            def finish(plan, output):
                output.mkdir()
                (output / "experiment.toml").write_bytes(plan.read_bytes())
                (output / "report.json").write_text(json.dumps(report))
                return report

            with patch("scripts.learn_from_play.run", side_effect=finish) as launch:
                first = evaluate_candidate(db, options, path)
                second = evaluate_candidate(db, options, path)
            launch.assert_called_once()
            self.assertEqual(first, second)
            self.assertTrue(second["accepted"])
            self.assertEqual(reference.read_bytes(), b"reference")
            report["engines"]["candidate"]["sha256"] = "stale"
            (path / "comparison/report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "saved comparison"):
                evaluate_candidate(db, options, path)
