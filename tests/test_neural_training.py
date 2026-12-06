from dataclasses import replace
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import chess
import torch

from fiveaichess.config import TrainingConfig, load_config
from fiveaichess.neural.dataset import preprocess
from fiveaichess.utilities.neural_model import build_model
from fiveaichess.utilities.neural_utility import NeuralUtility
from scripts.train_neural_model import evaluate_test, train
from test_neural_dataset import make_source


class TrainingTests(unittest.TestCase):
    def test_existing_weight_only_checkpoint_and_finite_scores(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.pt"
            model = build_model()
            for parameter in model.parameters():
                parameter.detach().zero_()
            for pawns, cp in ((1.25, 125), (-1.25, -125), (500.0, 20_000),
                              (float("nan"), 0), (float("-inf"), -20_000)):
                model[-1].bias.detach().fill_(pawns)
                torch.save(model.state_dict(), path)
                self.assertEqual(NeuralUtility(path).board_value(chess.Board()), cp)

    def test_parquet_cli_overrides_config_and_writes_reloadable_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "positions.parquet"
            make_source(source)
            prep_toml = root / "prep.toml"
            prep_toml.write_text(
                f'source = "{source.as_posix()}"\noutput = "{(root / "dataset").as_posix()}"\n'
                'score_perspective = "white"\nformat = "fen"\ncompression = "gzip"\n'
                'split_percentages = [80, 10, 10]\nshard_rows = 29\nworkers = 1\n',
                encoding="utf-8",
            )
            preprocessing = subprocess.run(
                [sys.executable, "-m", "scripts.preprocess_dataset", "--config",
                 str(prep_toml), "--format", "bitboard-parquet"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(preprocessing.returncode, 0, preprocessing.stderr)
            train_toml = root / "training.toml"
            train_toml.write_text(
                f'data_dir = "{(root / "dataset").as_posix()}"\nhidden_widths = [16, 8, 4]\n'
                'target_scale_cp = 50.0\nclip_cp = 75.0\nepochs = 9\ntrain_samples = 80\n'
                'validation_samples = 12\nbatch_size = 16\nworkers = 1\n',
                encoding="utf-8",
            )
            result = subprocess.run(
                [sys.executable, "-m", "scripts.train_neural_model", "--config", str(train_toml),
                 "--epochs", "1", "--loss", "mse", "--no-clip"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('"train_positions": 80', result.stdout)
            self.assertIn('"format": "bitboard-parquet"', result.stdout)
            path = root / "dataset" / "capri_mlp.pt"
            checkpoint = torch.load(path, weights_only=True)
            self.assertEqual(checkpoint["hidden_widths"], (16, 8, 4))
            self.assertEqual(checkpoint["training_config"]["epochs"], 1)
            self.assertEqual(checkpoint["training_config"]["loss"], "mse")
            self.assertIsNone(checkpoint["training_config"]["clip_cp"])
            effective = load_config(TrainingConfig, path.with_suffix(".pt.toml"))
            self.assertEqual(effective.target_scale_cp, 50)
            self.assertEqual(effective.output, path)

            utility = NeuralUtility(path, "bitboards")
            board = chess.Board()
            self.assertEqual(utility.target_scale_cp, 50)
            self.assertEqual(utility.model[0].out_features, 16)
            self.assertEqual(utility.board_value(board), NeuralUtility(path).board_value(board))
            metrics = evaluate_test(replace(effective, test_samples=4, workers=0), path)
            self.assertEqual(metrics["positions"], 4)
            self.assertGreaterEqual(metrics["rmse_cp"], metrics["mae_cp"] - 1e-10)
            checkpoint["encoding_version"] = 999
            torch.save(checkpoint, path)
            with self.assertRaisesRegex(ValueError, "encoding_version"):
                NeuralUtility(path)

    def test_cpu_csv_baseline(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = "fen,score_cp_white\n" + chess.STARTING_FEN + ",120\n"
            for filename in ("train.csv", "validation.csv"):
                (root / filename).write_text(data, encoding="utf-8")
            report = train(TrainingConfig(data_dir=root, epochs=1), verbose=False)
            self.assertEqual(report["best_validation"]["positions"], 1)
            self.assertIsInstance(NeuralUtility(root / "capri_mlp.pt").board_value(chess.Board()), int)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_gpu_and_cpu_decoding(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "positions.parquet"
            make_source(source)
            for format_name, decode_device, precision in (
                ("packed", "device", "fp32"),
                ("bitboard-bin", "device", "fp16"),
                ("packed", "cpu", "fp16"),
            ):
                with self.subTest(format_name=format_name, decode_device=decode_device):
                    prepared = root / format_name
                    if not prepared.exists():
                        preprocess(source, prepared, format_name=format_name,
                                   perspective="white", max_positions=300)
                    config = TrainingConfig(
                        data_dir=prepared, output=root / f"{format_name}-{decode_device}-{precision}.pt",
                        device="cuda", decode_device=decode_device,
                        precision=precision, pin_memory=True, non_blocking=True, epochs=1,
                        train_samples=50, validation_samples=10, batch_size=16,
                    )
                    report = train(config, verbose=False)
                    self.assertGreater(report["epochs"][0]["training"]["peak_vram_allocated_bytes"], 0)
