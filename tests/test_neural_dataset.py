from collections import Counter
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import chess
import chess.engine
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from fiveaichess.neural.dataset import (
    FORMATS, RECORDS, SPLITS, PositionBatches, decode_fens, load_manifest, preprocess,
    split_for, validate_position, verify_perspective,
)
from fiveaichess.neural.encoding import decode_batch


def make_source(path: Path, games: int = 12, plies: int = 30) -> None:
    rng = random.Random(37)
    rows = []
    for _ in range(games):
        board = chess.Board()
        for _ in range(plies):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
            rows.append(dict(fen=board.fen(), depth=18, cp=rng.randint(-275, 275), mate=None))
    rows.extend((
        dict(fen="invalid", depth=19, cp=12, mate=None),
        dict(fen=chess.STARTING_FEN, depth=20, cp=None, mate=4),
        dict(fen=chess.STARTING_FEN, depth=19, cp=None, mate=None),
        dict(fen=chess.STARTING_FEN, depth=4, cp=12, mate=None),
        dict(fen=chess.STARTING_FEN, depth=19, cp=100_000, mate=None),
    ))
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=50)


def features_and_scores(loader, format_name):
    if format_name == "fen":
        for fens, cp in loader:
            yield decode_fens(fens), cp
    else:
        for boards, metadata, cp in loader:
            yield decode_batch(boards, metadata, format_name == "packed"), cp


class DatasetTests(unittest.TestCase):
    def test_perspective_and_split(self):
        board = chess.Board()
        board.push_uci("e2e4")
        row = dict(fen=board.fen(), depth=19, cp=-114, mate=None)
        self.assertEqual(validate_position(row, "side-to-move", 15, Counter()).cp, 114)
        self.assertEqual(validate_position(row, "white", 15, Counter()).cp, -114)
        self.assertIsNone(validate_position({**row, "cp": math.nan}, "white", 15, Counter()))
        original = split_for(board.board_fen(), 42)
        board.turn = chess.WHITE
        board.castling_rights = 0
        self.assertEqual(split_for(board.board_fen(), 42), original)

    def test_optional_source_perspective_cross_check(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "scores.parquet"
            rows = []
            for move in chess.Board().legal_moves:
                board = chess.Board()
                board.push(move)
                rows.append(dict(fen=board.fen(), depth=20, cp=-300, mate=None))
            pq.write_table(pa.Table.from_pylist(rows), path)
            with patch("chess.engine.SimpleEngine.popen_uci") as launch:
                engine = launch.return_value.__enter__.return_value
                engine.analyse.return_value = {"score": chess.engine.PovScore(
                    chess.engine.Cp(325), chess.WHITE,
                )}
                result = verify_perspective([path], "side-to-move", path, 4, 15, 42)
                self.assertEqual(result["sign_agreements"], 12)
                with self.assertRaisesRegex(ValueError, "0/12 reference signs agreed"):
                    verify_perspective([path], "white", path, 4, 15, 42)

    def test_formats_filters_identical_subsets_and_worker_limits(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.parquet"
            make_source(source)
            expected = {}
            fingerprints = set()
            boards_per_split = {}
            for format_name in FORMATS:
                output = root / format_name
                manifest = preprocess(source, output, format_name=format_name, perspective="white",
                                      max_positions=1000, min_depth=15, source_batch_size=13,
                                      shard_rows=29)
                self.assertEqual(load_manifest(output), manifest)
                self.assertEqual(manifest["rejected"], {
                    "mate": 1, "missing_score": 1, "invalid_or_terminal": 1,
                    "depth": 1, "score_out_of_range": 1,
                })
                fingerprints.add(manifest["content_sha256"])
                for split in SPLITS:
                    if format_name in RECORDS:
                        self.assertEqual(sum(f["bytes"] for f in manifest["shards"][split]),
                                         RECORDS[format_name].itemsize * manifest["rows"][split])
                    batches = PositionBatches(output, manifest, split, None, 9)
                    chunks = list(features_and_scores(batches, format_name))
                    features, scores = map(torch.cat, zip(*chunks))
                    self.assertEqual(len(features), manifest["rows"][split])
                    if format_name == "fen":
                        expected[split] = features, scores
                        boards_per_split[split] = {tuple(row.tolist()) for row in features[:, :768]}
                    else:
                        torch.testing.assert_close(features, expected[split][0], rtol=0, atol=0)
                        torch.testing.assert_close(scores, expected[split][1], rtol=0, atol=0)
                if format_name == "packed":
                    batches = PositionBatches(output, manifest, "train", 47, 7, shuffle_seed=3)
                    loader = DataLoader(batches, batch_size=None, num_workers=2, multiprocessing_context="spawn")
                    actual = torch.cat([cp for _, _, cp in loader]).flatten().sort().values
                    reference = expected["train"][1][:47].flatten().sort().values
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            self.assertEqual(len(fingerprints), 1)
            self.assertFalse(boards_per_split["train"] & boards_per_split["validation"])
            self.assertFalse(boards_per_split["train"] & boards_per_split["test"])
            self.assertFalse(boards_per_split["validation"] & boards_per_split["test"])

    def test_output_budget_leaves_no_partial_dataset(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input.parquet"
            make_source(source)
            with self.assertRaisesRegex(ValueError, "storage budget"):
                preprocess(source, root / "packed", format_name="packed", perspective="white",
                           max_positions=20, shard_rows=10, max_output_bytes=5)
            self.assertEqual(list(root.iterdir()), [source])
